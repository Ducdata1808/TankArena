"""
AI/play_vs_rl.py
Chạy server suy luận trực tiếp với mô hình PPO Reinforcement Learning đã huấn luyện
để người chơi thi đấu trực tiếp với AI trong game Godot.
Tự động nhận diện kích thước đầu vào v1 (23 chiều) hoặc v2 (30 chiều) từ file checkpoint.

Cách chạy:
    python play_vs_rl.py
    python play_vs_rl.py --weights checkpoints/best_rl_v5.pt
"""

import os
import argparse
import socket
import json
import numpy as np
import torch
from dataset import FEATURE_DIM_V1, FEATURE_DIM_V2, extract_features
from rl_model import ActorCriticTank

HOST = "127.0.0.1"
PORT = 11000


def parse_args():
    parser = argparse.ArgumentParser(description="Chạy server đấu trực tiếp với Tank Arena RL AI")
    parser.add_argument(
        "--weights",
        type=str,
        default="checkpoints/best_rl_model.pt",
        help="Đường dẫn file checkpoint hoặc state_dict (.pt)",
    )
    return parser.parse_args()


def load_trained_rl_model(weights_path: str = "checkpoints/best_rl_model.pt"):
    if not os.path.exists(weights_path):
        alt = os.path.join("../Models", "tank_rl_model.pt")
        if os.path.exists(alt):
            weights_path = alt
        else:
            print(f"[!] Cảnh báo: Không tìm thấy {weights_path}. Khởi tạo model v2 (30 chiều) ngẫu nhiên để test.")
            model = ActorCriticTank(state_dim=FEATURE_DIM_V2, hidden_dim=128)
            model.eval()
            return model, "v2"

    print(f"[*] Nạp trọng số mô hình RL từ: {weights_path}")
    ckpt = torch.load(weights_path, map_location="cpu")
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
        hidden_dim = int(ckpt.get("hidden_dim", 128))
    else:
        state_dict = ckpt
        hidden_dim = 128

    # Tự nhận diện state_dim từ lớp Linear đầu tiên của shared_net
    if "shared_net.0.weight" in state_dict:
        state_dim = int(state_dict["shared_net.0.weight"].shape[1])
        hidden_dim = int(state_dict["shared_net.0.weight"].shape[0])
    else:
        state_dim = FEATURE_DIM_V1

    obs_version = "v2" if state_dim == FEATURE_DIM_V2 else "v1"
    print(f"[+] Tự nhận diện kiến trúc: obs_version={obs_version} (state_dim={state_dim}, hidden_dim={hidden_dim})")

    model = ActorCriticTank(state_dim=state_dim, hidden_dim=hidden_dim)
    model.load_state_dict(state_dict)
    model.eval()
    return model, obs_version


def main():
    args = parse_args()

    print("=" * 65)
    print("      THI ĐẤU TRỰC TIẾP VỚI REINFORCEMENT LEARNING AI      ")
    print("=" * 65)

    model, obs_version = load_trained_rl_model(args.weights)

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((HOST, PORT))
    server.listen(1)

    print(f"[*] Server AI đang lắng nghe tại {HOST}:{PORT}")
    print("[*] Hãy mở Godot (Level.tscn) và đảm bảo Player 2 bật 'Ai Network Mode: ON'...")

    while True:
        conn = None
        try:
            conn, addr = server.accept()
            print(f"\n[+] Godot đã kết nối thành công từ: {addr}")
            reader = conn.makefile("r", encoding="utf-8")

            step = 0
            while True:
                line = reader.readline()
                if not line:
                    print("[-] Godot đã ngắt kết nối.")
                    break

                line = line.strip()
                if not line:
                    continue

                step += 1
                try:
                    packet = json.loads(line)
                except json.JSONDecodeError:
                    continue

                state_dict = packet.get("state", {})
                x_np = extract_features(state_dict, obs_version=obs_version)
                x_t = torch.from_numpy(x_np).unsqueeze(0)

                # Dùng chính sách tất định (deterministic=True) khi thi đấu thật
                with torch.no_grad():
                    action_t, _, _ = model.get_action(x_t, deterministic=True)

                move_x = float(np.clip(action_t[0, 0].item(), -1.0, 1.0))
                move_y = float(np.clip(action_t[0, 1].item(), -1.0, 1.0))
                shoot = bool(action_t[0, 2].item() >= 0.5)

                if step % 30 == 1:
                    print(f"[Step {step:04d}] RL Bot Action ({obs_version}) -> Move: ({move_x:+.2f}, {move_y:+.2f}) | Shoot: {shoot}")

                resp = {"move_x": round(move_x, 2), "move_y": round(move_y, 2), "shoot": shoot}
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))

        except KeyboardInterrupt:
            print("\n[*] Đang tắt Server...")
            break
        except Exception as e:
            print(f"[!] Lỗi: {e}")
        finally:
            if conn is not None:
                conn.close()

    server.close()
    print("[*] Server đã dừng.")


if __name__ == "__main__":
    main()
