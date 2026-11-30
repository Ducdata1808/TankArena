"""
AI/play_vs_rl.py
Chạy server suy luận trực tiếp với mô hình PPO Reinforcement Learning đã huấn luyện
để người chơi thi đấu trực tiếp với AI trong game Godot.

Cách chạy:
    python play_vs_rl.py
"""

import os
import socket
import json
import torch
from dataset import FEATURE_DIM, extract_features_from_state
from rl_model import ActorCriticTank

HOST = "127.0.0.1"
PORT = 11000

def load_trained_rl_model(weights_path: str = "checkpoints/best_rl_model.pt") -> ActorCriticTank:
    if not os.path.exists(weights_path):
        alt = os.path.join("../Models", "tank_rl_model.pt")
        if os.path.exists(alt):
            weights_path = alt
        else:
            print(f"[!] Cảnh báo: Không tìm thấy {weights_path}. Khởi tạo model ngẫu nhiên để test.")
            return ActorCriticTank(state_dim=FEATURE_DIM, hidden_dim=128)
            
    print(f"[*] Nạp trọng số mô hình RL từ: {weights_path}")
    model = ActorCriticTank(state_dim=FEATURE_DIM, hidden_dim=128)
    ckpt = torch.load(weights_path, map_location="cpu")
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)
    model.eval()
    return model

def main():
    print("=" * 65)
    print("      THI ĐẤU TRỰC TIẾP VỚI REINFORCEMENT LEARNING AI      ")
    print("=" * 65)

    model = load_trained_rl_model()
    
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((HOST, PORT))
    server.listen(1)

    print(f"[*] Server AI đang lắng nghe tại {HOST}:{PORT}")
    print("[*] Hãy mở Godot (Level.tscn) và đảm bảo Player 2 bật 'Ai Network Mode: ON'...")

    while True:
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
                x_np = extract_features_from_state(state_dict)
                x_t = torch.from_numpy(x_np).unsqueeze(0)

                # Dùng chính sách tất định (deterministic=True) khi thi đấu thật
                with torch.no_grad():
                    action_t, _, _ = model.get_action(x_t, deterministic=True)

                move_x = float(action_t[0, 0].item())
                move_y = float(action_t[0, 1].item())
                shoot = bool(action_t[0, 2].item() >= 0.5)

                if step % 30 == 1:
                    print(f"[Step {step:04d}] RL Bot Action -> Move: ({move_x:+.2f}, {move_y:+.2f}) | Shoot: {shoot}")

                resp = {"move_x": round(move_x, 2), "move_y": round(move_y, 2), "shoot": shoot}
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))

        except KeyboardInterrupt:
            print("\n[*] Đang tắt Server...")
            break
        except Exception as e:
            print(f"[!] Lỗi: {e}")
        finally:
            conn.close()

    server.close()
    print("[*] Server đã dừng.")

if __name__ == "__main__":
    main()
