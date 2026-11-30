"""
AI/socket_test_server.py
Script Python đóng vai trò TCP Server để kiểm tra kết nối hai chiều với Godot.
Không yêu cầu thư viện bên ngoài (dùng thư viện socket và json tích hợp sẵn của Python).

Cách chạy:
    python socket_test_server.py
"""

import socket
import json
import time

HOST = "127.0.0.1"
PORT = 11000

def main():
    print("=" * 60)
    print(f"[*] Khởi động Socket Server tại {HOST}:{PORT}")
    print("[*] Đang chờ Godot kết nối...")
    print("=" * 60)

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((HOST, PORT))
    server.listen(1)

    while True:
        try:
            conn, addr = server.accept()
            print(f"\n[+] Godot đã kết nối thành công từ: {addr}")
            
            # Sử dụng makefile để đọc từng dòng (\n) dễ dàng
            reader = conn.makefile("r", encoding="utf-8")
            
            step = 0
            while True:
                # 1. Đọc dữ liệu gửi từ Godot (kết thúc bằng ký tự \n)
                line = reader.readline()
                if not line:
                    print("[-] Godot đã ngắt kết nối.")
                    break
                    
                line = line.strip()
                if not line:
                    continue
                    
                step += 1
                try:
                    state_data = json.loads(line)
                except json.JSONDecodeError as e:
                    print(f"[!] Lỗi giải mã JSON: {e}")
                    continue

                # 2. In ra thông tin nhận được từ Godot để kiểm tra
                pos = state_data.get("position", [0, 0])
                hp = state_data.get("health", 0)
                ammo = state_data.get("ammo", 0)
                nearest_enemy = state_data.get("radar", {}).get("nearest_enemy", {})
                
                # In tóm tắt mỗi 20 bước để không làm ngập màn hình
                if step % 20 == 1:
                    print(f"[Step {step:04d}] Nhận từ Godot -> Vị trí: ({pos[0]:.1f}, {pos[1]:.1f}) | Máu: {hp} | Đạn: {ammo} | Kẻ địch: {nearest_enemy}")

                # 3. Tạo hành động mẫu phản hồi lại cho Godot điều khiển xe tăng
                # Ví dụ: Tự động di chuyển lượn vòng và thi thoảng bắn thử
                import math
                t = step * 0.05
                move_x = math.cos(t)
                move_y = math.sin(t)
                shoot = (step % 40 == 0) # Cứ 40 nhịp (khoảng 2 giây) bắn 1 phát

                action_response = {
                    "move_x": round(move_x, 2),
                    "move_y": round(move_y, 2),
                    "shoot": shoot
                }

                # 4. Gửi ngược lại cho Godot (phải kết thúc bằng \n)
                msg = json.dumps(action_response) + "\n"
                conn.sendall(msg.encode("utf-8"))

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
