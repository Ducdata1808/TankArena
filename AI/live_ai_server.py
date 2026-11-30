"""
AI/live_ai_server.py
Khởi chạy TCP Socket Server nạp mô hình đã train để trực tiếp điều khiển Player 2 trong game Godot theo thời gian thực.

Cách chạy:
    python live_ai_server.py
"""

import os
import socket
import json
import torch
from model import TankPolicyNet, FEATURE_DIM

HOST = "127.0.0.1"
PORT = 11000

def load_trained_model(weights_path: str = "checkpoints/best_model.pt") -> TankPolicyNet:
    if not os.path.exists(weights_path):
        alt = os.path.join("../Models", "tank_p2_model.pt")
        if os.path.exists(alt):
            weights_path = alt
        else:
            print(f"[!] Cảnh báo: Không tìm thấy {weights_path}. Khởi tạo model ngẫu nhiên để test socket.")
            return TankPolicyNet(input_dim=FEATURE_DIM, hidden_dim=128)
            
    print(f"[*] Nạp trọng số mô hình từ: {weights_path}")
    model = TankPolicyNet(input_dim=FEATURE_DIM, hidden_dim=128)
    ckpt = torch.load(weights_path, map_location="cpu")
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)
    model.eval()
    return model

def main():
    print("=" * 60)
    print("      TANK ARENA - LIVE AI SOCKET SERVER (INFERENCE)      ")
    print("=" * 60)

    model = load_trained_model()
    
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((HOST, PORT))
    server.listen(1)

    print(f"[*] Socket Server đang lắng nghe tại {HOST}:{PORT}")
    print("[*] Hãy mở Godot (Level.tscn) và đảm bảo Player 2 bật 'Ai Network Mode'...")

    while True:
        try:
            conn, addr = server.accept()
            print(f"\n[+] Godot đã kết nối từ: {addr}")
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
                    state_dict = json.loads(line)
                except json.JSONDecodeError:
                    continue

                # Cho mô hình AI dự đoán hành động
                action = model.predict(state_dict, shoot_threshold=0.55)
                
                if step % 30 == 1:
                    print(f"[Step {step:04d}] AI Action -> Move: ({action['move_x']:+.2f}, {action['move_y']:+.2f}) | Shoot: {action['shoot']} (Conf: {action['shoot_confidence']:.2f})")

                # Gửi phản hồi lại cho Godot
                response_str = json.dumps(action) + "\n"
                conn.sendall(response_str.encode("utf-8"))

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
