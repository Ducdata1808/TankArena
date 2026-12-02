"""
AI/train_rl.py
Huấn luyện xe tăng Tank Arena bằng Học tăng cường (Reinforcement Learning - PPO)
Giao tiếp thời gian thực với Godot qua TCP Socket cục bộ (127.0.0.1:11000).
Hỗ trợ:
- Profile phần cứng: --profile m1 (Air M1) / --profile rtx4060ti (PC CUDA) / --profile auto
- Không gian quan sát: --obs_version v2 (30 chiều World-space, mặc định) hoặc v1 (23 chiều cũ)
- Tối ưu PPO: Orthogonal init, LR & Entropy Annealing, Huber Value Loss (SmoothL1Loss)
- Tự động tăng độ khó đối thủ: --auto_curriculum
"""

import os
import socket
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataset import extract_features, get_feature_dim, FEATURE_DIM_V1, FEATURE_DIM_V2
from rl_model import ActorCriticTank
from device_utils import (
    configure_device_runtime,
    print_runtime_summary,
    resolve_training_profile,
)

HOST = "127.0.0.1"
PORT = 11000


def parse_args():
    parser = argparse.ArgumentParser(description="Huấn luyện Tank Arena AI bằng PPO (Reinforcement Learning)")
    parser.add_argument(
        "--profile",
        type=str,
        default="auto",
        choices=["auto", "m1", "rtx4060ti", "cuda", "cpu"],
        help="Profile phần cứng tối ưu (auto, m1 cho Air M1, rtx4060ti/cuda cho PC RTX 4060 Ti, cpu)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
        help="Ép thiết bị tính toán (mặc định: auto theo profile)",
    )
    parser.add_argument(
        "--obs_version",
        type=str,
        default="v2",
        choices=["v1", "v2"],
        help="Phiên bản vector trạng thái: v2 (30 chiều World-space + LOS + vận tốc đạn, mặc định) hoặc v1 (23 chiều cũ)",
    )
    parser.add_argument("--iterations", type=int, default=200, help="Tổng số vòng cập nhật chính sách (iterations)")
    parser.add_argument("--rollout_steps", type=int, default=None, help="Số bước môi trường thu thập cho mỗi vòng PPO (mặc định theo profile)")
    parser.add_argument("--ppo_epochs", type=int, default=None, help="Số lượt tối ưu hóa mini-batch cho mỗi đợt rollout (mặc định theo profile)")
    parser.add_argument("--batch_size", type=int, default=None, help="Kích thước mini-batch khi cập nhật PPO (mặc định theo profile)")
    parser.add_argument("--lr", type=float, default=None, help="Learning Rate ban đầu (mặc định theo profile)")
    parser.add_argument("--lr_final", type=float, default=5e-5, help="Learning Rate cuối khi bật Annealing")
    parser.add_argument("--entropy_start", type=float, default=0.02, help="Hệ số Entropy ban đầu để khám phá mạnh")
    parser.add_argument("--entropy_end", type=float, default=0.003, help="Hệ số Entropy cuối để hành động ổn định")
    parser.add_argument("--no_anneal", action="store_true", help="Tắt giảm dần Learning Rate & Entropy")
    parser.add_argument("--gamma", type=float, default=0.99, help="Hệ số chiết khấu phần thưởng (Discount Factor)")
    parser.add_argument("--gae_lambda", type=float, default=0.95, help="Hệ số GAE lambda")
    parser.add_argument("--clip_eps", type=float, default=0.2, help="Hệ số cắt PPO Clipping epsilon")
    parser.add_argument("--auto_curriculum", action="store_true", help="Tự động nâng độ khó Player 1 khi điểm trung bình vượt ngưỡng")
    parser.add_argument("--save_path", type=str, default="checkpoints/best_rl_model.pt", help="File lưu checkpoint")
    parser.add_argument("--export_dir", type=str, default="../Models", help="Nơi lưu model cho Godot")
    parser.add_argument("--resume", type=str, default=None, help="Đường dẫn checkpoint để tiếp tục huấn luyện")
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


def compute_linear_schedule(step_idx: int, total_steps: int, start_val: float, end_val: float) -> float:
    if total_steps <= 1:
        return start_val
    frac = min(1.0, max(0.0, float(step_idx) / float(total_steps - 1)))
    return start_val + frac * (end_val - start_val)


def infer_obs_version_from_checkpoint(ckpt) -> str:
    if isinstance(ckpt, dict):
        if "obs_version" in ckpt:
            return str(ckpt["obs_version"])
        state_dict = ckpt.get("model_state_dict", ckpt)
    else:
        state_dict = ckpt

    if isinstance(state_dict, dict) and "shared_net.0.weight" in state_dict:
        in_dim = int(state_dict["shared_net.0.weight"].shape[1])
        if in_dim == FEATURE_DIM_V2:
            return "v2"
        if in_dim == FEATURE_DIM_V1:
            return "v1"
    return "v1"


def next_curriculum_stage(current_stage: int, mean_reward: float, num_episodes: int, iters_in_stage: int) -> int:
    """
    Tự động tăng giai đoạn huấn luyện (chỉ tăng dần một chiều sau tối thiểu 10 vòng ở mỗi giai đoạn):
    - Stage 0 -> 1 (P1 chạy không bắn): mean_reward >= 12.0
    - Stage 1 -> 2 (P1 chạy + bắn 1.0s): mean_reward >= 15.0
    - Stage 2 -> 3 (P1 chạy + bắn 0.7s): mean_reward >= 18.0
    """
    if num_episodes < 15 or iters_in_stage < 10:
        return current_stage
    if current_stage == 0 and mean_reward >= 12.0:
        return 1
    if current_stage == 1 and mean_reward >= 15.0:
        return 2
    if current_stage == 2 and mean_reward >= 18.0:
        return 3
    return current_stage


def main():
    args = parse_args()

    print("=" * 72)
    print("      HUẤN LUYỆN TANK ARENA BẰNG HỌC TĂNG CƯỜNG (PPO)        ")
    print("=" * 72)

    # 1. Nhận diện thiết bị & cấu hình profile phần cứng
    profile = resolve_training_profile(args.profile, args.device)
    configure_device_runtime(profile)
    device = profile.device

    rollout_steps = args.rollout_steps if args.rollout_steps is not None else profile.rl_rollout_steps
    ppo_epochs = args.ppo_epochs if args.ppo_epochs is not None else profile.rl_ppo_epochs
    batch_size = args.batch_size if args.batch_size is not None else profile.rl_batch_size
    lr_start = args.lr if args.lr is not None else profile.rl_lr

    # Nếu resume từ checkpoint cũ, tự đồng bộ obs_version để tránh mismatch kích thước đầu vào
    obs_version = args.obs_version
    loaded_ckpt = None
    if args.resume:
        if os.path.exists(args.resume):
            print(f"[*] Đang đọc checkpoint resume từ: {args.resume}")
            loaded_ckpt = torch.load(args.resume, map_location=device)
            ckpt_obs = infer_obs_version_from_checkpoint(loaded_ckpt)
            if ckpt_obs != obs_version:
                print(
                    f"[!] Phát hiện checkpoint dùng obs_version='{ckpt_obs}' (khác '--obs_version {obs_version}'). "
                    f"Tự động chuyển sang '{ckpt_obs}' để tương thích ngược."
                )
                obs_version = ckpt_obs
        else:
            print(f"[!] Cảnh báo: Không tìm thấy file resume '{args.resume}', bắt đầu train mới.")

    state_dim = get_feature_dim(obs_version)

    print_runtime_summary(profile, mode="rl")
    print(
        f"[+] Obs: {obs_version} ({state_dim} chiều) | iterations={args.iterations} | "
        f"rollout_steps={rollout_steps} | ppo_epochs={ppo_epochs} | batch_size={batch_size}"
    )
    print(
        f"[+] PPO Schedule: lr={lr_start}->{args.lr_final if not args.no_anneal else lr_start} | "
        f"entropy={args.entropy_start}->{args.entropy_end if not args.no_anneal else args.entropy_start} | "
        f"auto_curriculum={args.auto_curriculum}"
    )

    # 2. Khởi tạo Model Actor-Critic
    model = ActorCriticTank(state_dim=state_dim, hidden_dim=128).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr_start, eps=1e-5)

    start_iteration = 1
    best_mean_reward = -float("inf")
    curriculum_stage = 0
    iters_in_stage = 0

    if loaded_ckpt is not None:
        if isinstance(loaded_ckpt, dict) and "model_state_dict" in loaded_ckpt:
            model.load_state_dict(loaded_ckpt["model_state_dict"])
            if "optimizer_state_dict" in loaded_ckpt:
                optimizer.load_state_dict(loaded_ckpt["optimizer_state_dict"])
            start_iteration = int(loaded_ckpt.get("iteration", 0)) + 1
            best_mean_reward = float(loaded_ckpt.get("mean_reward", -float("inf")))
            curriculum_stage = int(loaded_ckpt.get("curriculum_stage", 0))
            print(
                f"[+] Đã nạp checkpoint: bắt đầu từ iteration {start_iteration}, "
                f"best_mean_reward={best_mean_reward:+.2f}, stage={curriculum_stage}"
            )
        else:
            model.load_state_dict(loaded_ckpt)
            print("[+] Đã nạp trọng số model (không có optimizer state).")

    save_dir = os.path.dirname(args.save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    if args.export_dir:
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

    # Biến lưu trữ trạng thái bước trước
    prev_state_tensor = None
    prev_action_tensor = None
    prev_log_prob = None
    prev_value = None

    end_iteration = start_iteration + args.iterations - 1
    for run_idx, iteration in enumerate(range(start_iteration, end_iteration + 1)):
        # Cập nhật Learning Rate & Entropy Coefficient theo lịch trình Annealing
        if args.no_anneal:
            current_lr = lr_start
            current_entropy_coef = args.entropy_start
        else:
            current_lr = compute_linear_schedule(run_idx, args.iterations, lr_start, args.lr_final)
            current_entropy_coef = compute_linear_schedule(
                run_idx, args.iterations, args.entropy_start, args.entropy_end
            )
        for param_group in optimizer.param_groups:
            param_group["lr"] = current_lr

        # --- ROLLOUT PHASE: Thu thập 1 đợt quỹ đạo từ game ---
        model.eval()
        states_buffer = []
        actions_buffer = []
        rewards_buffer = []
        log_probs_buffer = []
        values_buffer = []
        dones_buffer = []

        step_in_rollout = 0
        state_dict = {}
        while step_in_rollout < rollout_steps:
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

            current_x = extract_features(state_dict, obs_version=obs_version)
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

            # Model quyết định hành động cho bước hiện tại (raw action cho PPO, clamp khi gửi sang Godot)
            with torch.no_grad():
                combined_action, log_prob, value = model.get_action(current_state_tensor, deterministic=False)

            move_x = float(np.clip(combined_action[0, 0].cpu().item(), -1.0, 1.0))
            move_y = float(np.clip(combined_action[0, 1].cpu().item(), -1.0, 1.0))
            shoot = bool(combined_action[0, 2].cpu().item() >= 0.5)

            # Gửi hành động phản hồi lại cho Godot
            action_response = {
                "move_x": round(move_x, 2),
                "move_y": round(move_y, 2),
                "shoot": shoot,
            }
            if args.auto_curriculum:
                action_response["curriculum_stage"] = curriculum_stage
            conn.sendall((json.dumps(action_response) + "\n").encode("utf-8"))

            if done:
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
            last_x = extract_features(state_dict, obs_version=obs_version)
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

        if b_advantages.numel() > 1:
            b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std(unbiased=False) + 1e-8)

        # --- PPO UPDATE PHASE ---
        model.train()
        dataset_size = len(states_buffer)
        total_p_loss = 0.0
        total_v_loss = 0.0
        num_updates = 0

        for _ in range(ppo_epochs):
            perm = torch.randperm(dataset_size, device=device)
            for start in range(0, dataset_size, batch_size):
                batch_idx = perm[start : start + batch_size]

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

                # Huber Value Loss (SmoothL1Loss) giúp Critic không bị giật mạnh khi thưởng thay đổi đột ngột
                value_loss = F.smooth_l1_loss(new_values, mb_returns)

                # Entropy Bonus theo lịch trình Annealing
                entropy_loss = -current_entropy_coef * entropy.mean()

                total_loss = policy_loss + 0.5 * value_loss + entropy_loss

                optimizer.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

                total_p_loss += policy_loss.item()
                total_v_loss += value_loss.item()
                num_updates += 1

        avg_p_loss = total_p_loss / max(1, num_updates)
        avg_v_loss = total_v_loss / max(1, num_updates)

        # Kiểm tra nâng giai đoạn Curriculum nếu bật --auto_curriculum
        mean_reward_50 = float(np.mean(recent_episode_rewards)) if recent_episode_rewards else 0.0
        iters_in_stage += 1
        stage_note = ""
        if args.auto_curriculum:
            new_stage = next_curriculum_stage(
                curriculum_stage, mean_reward_50, len(recent_episode_rewards), iters_in_stage
            )
            if new_stage != curriculum_stage:
                curriculum_stage = new_stage
                iters_in_stage = 0
                stage_note = f" [↑ Stage {curriculum_stage}]"

        # Lưu checkpoint tốt nhất
        status = ""
        if mean_reward_50 > best_mean_reward and len(recent_episode_rewards) >= 5:
            best_mean_reward = mean_reward_50
            torch.save(
                {
                    "iteration": iteration,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "mean_reward": best_mean_reward,
                    "profile": profile.name,
                    "device": device.type,
                    "obs_version": obs_version,
                    "state_dim": state_dim,
                    "hidden_dim": model.hidden_dim,
                    "curriculum_stage": curriculum_stage,
                },
                args.save_path,
            )

            torch.save(model.state_dict(), os.path.join(args.export_dir, "tank_rl_model.pt"))
            status = "★ Lưu tốt nhất!"

        print(
            f"[Iter {iteration:03d}/{end_iteration}] Steps: {total_env_steps:06d} | "
            f"Ván: {total_episodes:03d} | Điểm TB: {mean_reward_50:+6.2f} | "
            f"P-Loss: {avg_p_loss:.4f} | V-Loss: {avg_v_loss:.4f} | "
            f"LR: {current_lr:.1e} {status}{stage_note}"
        )

    conn.close()
    server.close()
    print("\n[+] Hoàn tất huấn luyện PPO!")
    print(f"[+] Mô hình tốt nhất đã lưu tại: {args.save_path}")


if __name__ == "__main__":
    main()
