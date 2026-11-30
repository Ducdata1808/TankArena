"""
AI/train_rl.py
Huấn luyện xe tăng Tank Arena bằng Học tăng cường (Reinforcement Learning - PPO)
Giao tiếp thời gian thực với Godot qua TCP Socket cục bộ (127.0.0.1:11000).
Tự động nhận diện GPU/CUDA, tự động thu thập Rollout buffer và cập nhật mạng nơ-ron Actor-Critic.

Cách chạy:
    python train_rl.py --iterations 200 --rollout_steps 1024
"""

import os
import socket
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
from dataset import FEATURE_DIM, extract_features_from_state
from rl_model import ActorCriticTank

HOST = "127.0.0.1"
PORT = 11000

def parse_args():
    parser = argparse.ArgumentParser(description="Huấn luyện Tank Arena AI bằng PPO (Reinforcement Learning)")
    parser.add_argument("--iterations", type=int, default=200, help="Tổng số vòng cập nhật chính sách (iterations)")
    parser.add_argument("--rollout_steps", type=int, default=1024, help="Số bước môi trường thu thập cho mỗi vòng PPO")
    parser.add_argument("--ppo_epochs", type=int, default=4, help="Số lượt tối ưu hóa mini-batch cho mỗi đợt rollout")
    parser.add_argument("--batch_size", type=int, default=64, help="Kích thước mini-batch khi cập nhật PPO")
    parser.add_argument("--lr", type=float, default=3e-4, help="Tốc độ học Learning Rate")
    parser.add_argument("--gamma", type=float, default=0.99, help="Hệ số chiết khấu phần thưởng (Discount Factor)")
    parser.add_argument("--gae_lambda", type=float, default=0.95, help="Hệ số GAE lambda")
    parser.add_argument("--clip_eps", type=float, default=0.2, help="Hệ số cắt PPO Clipping epsilon")
    parser.add_argument("--save_path", type=str, default="checkpoints/best_rl_model.pt", help="File lưu checkpoint")
    parser.add_argument("--export_dir", type=str, default="../Models", help="Nơi lưu model cho Godot")
    return parser.parse_args()

def compute_gae(rewards, values, dones, next_value, gamma, gae_lambda):
    """
    Tính toán Generalized Advantage Estimation (GAE) và Discounted Returns
    """
    advantages = []
    gae = 0.0
    for t in reversed(range(len(rewards))):
        nv = next_value if t == len(rewards) - 1 else values[t + 1]
        mask = 1.0 - float(dones[t])
        delta = rewards[t] + gamma * nv * mask - values[t]
        gae = delta + gamma * gae_lambda * mask * gae
        advantages.insert(0, gae)
    
    returns = [adv + val for adv, val in zip(advantages, values)]
    return advantages, returns

def main():
    args = parse_args()

    print("=" * 68)
    print("      HUẤN LUYỆN TANK ARENA BẰNG HỌC TĂNG CƯỜNG (PPO)        ")
    print("=" * 68)

    # 1. Nhận diện thiết bị
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"[+] Sử dụng GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("[!] Không phát hiện GPU. Huấn luyện trên CPU.")

    # 2. Khởi tạo Model Actor-Critic
    model = ActorCriticTank(state_dim=FEATURE_DIM, hidden_dim=128).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)

    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    os.makedirs(args.export_dir, exist_ok=True)

    # 3. Mở TCP Server đón kết nối từ Godot
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((HOST, PORT))
    server.listen(1)

    print(f"\n[*] Đang lắng nghe tại {HOST}:{PORT}")
    print("[*] Hãy mở Godot (Level.tscn) và đảm bảo Player 2 bật 'Ai Network Mode: ON'...")

    conn, addr = server.accept()
    print(f"[+] Godot đã kết nối thành công từ: {addr}\n")
    reader = conn.makefile("r", encoding="utf-8")

    # Thống kê
    total_env_steps = 0
    total_episodes = 0
    episode_reward = 0.0
    recent_episode_rewards = []
    best_mean_reward = -float("inf")

    # Biến lưu trữ trạng thái bước trước
    prev_state_tensor = None
    prev_action_tensor = None
    prev_log_prob = None
    prev_value = None

    for iteration in range(1, args.iterations + 1):
        # --- ROLLOUT PHASE: Thu thập 1 đợt quỹ đạo từ game ---
        states_buffer = []
        actions_buffer = []
        rewards_buffer = []
        log_probs_buffer = []
        values_buffer = []
        dones_buffer = []

        step_in_rollout = 0
        while step_in_rollout < args.rollout_steps:
            line = reader.readline()
            if not line:
                print("\n[-] Godot đã ngắt kết nối.")
                conn.close()
                server.close()
                return

            line = line.strip()
            if not line:
                continue

            try:
                packet = json.loads(line)
            except json.JSONDecodeError:
                continue

            state_dict = packet.get("state", {})
            reward = float(packet.get("reward", 0.0))
            done = bool(packet.get("done", False))

            current_x = extract_features_from_state(state_dict)
            current_state_tensor = torch.from_numpy(current_x).unsqueeze(0).to(device)

            # Nếu có bước trước đó, lưu cặp chuyển trạng thái vào buffer
            if prev_state_tensor is not None:
                states_buffer.append(prev_state_tensor.squeeze(0))
                actions_buffer.append(prev_action_tensor.squeeze(0))
                rewards_buffer.append(reward)
                log_probs_buffer.append(prev_log_prob.squeeze(0))
                values_buffer.append(prev_value.squeeze(0))
                dones_buffer.append(done)

                episode_reward += reward
                total_env_steps += 1
                step_in_rollout += 1

                if done:
                    total_episodes += 1
                    recent_episode_rewards.append(episode_reward)
                    if len(recent_episode_rewards) > 50:
                        recent_episode_rewards.pop(0)
                    episode_reward = 0.0

            # Model quyết định hành động cho bước hiện tại
            with torch.no_grad():
                combined_action, log_prob, value = model.get_action(current_state_tensor, deterministic=False)

            move_x = float(combined_action[0, 0].cpu().item())
            move_y = float(combined_action[0, 1].cpu().item())
            shoot = bool(combined_action[0, 2].cpu().item() >= 0.5)

            # Gửi hành động phản hồi lại cho Godot
            action_response = {
                "move_x": round(move_x, 2),
                "move_y": round(move_y, 2),
                "shoot": shoot
            }
            conn.sendall((json.dumps(action_response) + "\n").encode("utf-8"))

            if done:
                # Đặt lại trạng thái trước khi kết thúc round
                prev_state_tensor = None
                prev_action_tensor = None
                prev_log_prob = None
                prev_value = None
            else:
                prev_state_tensor = current_state_tensor
                prev_action_tensor = combined_action
                prev_log_prob = log_prob
                prev_value = value

        # Ước lượng giá trị bước cuối cùng
        with torch.no_grad():
            last_x = extract_features_from_state(state_dict)
            last_state_t = torch.from_numpy(last_x).unsqueeze(0).to(device)
            _, _, last_val = model.get_action(last_state_t, deterministic=True)
            next_value = float(last_val.cpu().item())

        # --- TÍNH TOÁN GAE ADVANTAGES ---
        raw_values = [float(v.cpu().item()) for v in values_buffer]
        advantages, returns = compute_gae(
            rewards_buffer, raw_values, dones_buffer, next_value, args.gamma, args.gae_lambda
        )

        b_states = torch.stack(states_buffer).to(device)
        b_actions = torch.stack(actions_buffer).to(device)
        b_old_log_probs = torch.stack(log_probs_buffer).to(device)
        b_returns = torch.tensor(returns, dtype=torch.float32, device=device)
        b_advantages = torch.tensor(advantages, dtype=torch.float32, device=device)

        # Chuẩn hóa Advantages để việc huấn luyện ổn định hơn
        b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)

        # --- PPO UPDATE PHASE ---
        dataset_size = len(states_buffer)
        indices = np.arange(dataset_size)
        total_p_loss = 0.0
        total_v_loss = 0.0

        for _ in range(args.ppo_epochs):
            np.random.shuffle(indices)
            for start in range(0, dataset_size, args.batch_size):
                end = start + args.batch_size
                batch_idx = indices[start:end]

                mb_states = b_states[batch_idx]
                mb_actions = b_actions[batch_idx]
                mb_old_log_probs = b_old_log_probs[batch_idx]
                mb_returns = b_returns[batch_idx]
                mb_advantages = b_advantages[batch_idx]

                new_log_probs, new_values, entropy = model.evaluate_actions(mb_states, mb_actions)

                # Ratio r_t(theta)
                ratios = torch.exp(new_log_probs - mb_old_log_probs)

                # PPO Clipped Surrogate Loss
                surr1 = ratios * mb_advantages
                surr2 = torch.clamp(ratios, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * mb_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value Loss (MSE)
                value_loss = 0.5 * ((new_values - mb_returns) ** 2).mean()

                # Entropy Bonus
                entropy_loss = -0.01 * entropy.mean()

                total_loss = policy_loss + 0.5 * value_loss + entropy_loss

                optimizer.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

                total_p_loss += policy_loss.item()
                total_v_loss += value_loss.item()

        # In nhật ký huấn luyện
        mean_reward_50 = np.mean(recent_episode_rewards) if recent_episode_rewards else 0.0
        status = ""
        if mean_reward_50 > best_mean_reward and len(recent_episode_rewards) >= 5:
            best_mean_reward = mean_reward_50
            torch.save({
                "iteration": iteration,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "mean_reward": best_mean_reward
            }, args.save_path)
            
            torch.save(model.state_dict(), os.path.join(args.export_dir, "tank_rl_model.pt"))
            status = "★ Lưu tốt nhất!"

        print(f"[Iter {iteration:03d}/{args.iterations}] Steps: {total_env_steps:06d} | Ván: {total_episodes:03d} | Điểm TB: {mean_reward_50:+6.2f} | P-Loss: {total_p_loss/args.ppo_epochs:.4f} | V-Loss: {total_v_loss/args.ppo_epochs:.4f} {status}")

    conn.close()
    server.close()
    print("\n[+] Hoàn tất huấn luyện PPO!")
    print(f"[+] Mô hình tốt nhất đã lưu tại: {args.save_path}")

if __name__ == "__main__":
    main()
