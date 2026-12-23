r"""
AI/play_vs_killfield.py
Chạy TCP Socket Server nạp model Killfield (final.pt) để đấu trực tiếp
với người chơi (Human vs Killfield AI) trong Godot.

Cách chạy:
    cd AI
    .\.venv\Scripts\Activate.ps1
    python play_vs_killfield.py
"""

import json
import socket
import torch

from killfield_adapter import (
    BULLET_OFFSET,
    BULLET_SLOTS,
    godot_state_to_killfield_obs,
    killfield_action_to_godot,
    load_killfield_model,
)

HOST = "127.0.0.1"
PORT = 11000


def main():
    print("=" * 65)
    print("   TANK ARENA - HUMAN vs KILLFIELD AI (SOCKET SERVER)")
    print("=" * 65)

    model = load_killfield_model()
    print("[+] Đã nạp thành công model Killfield (final.pt)!")

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((HOST, PORT))
    server.listen(1)

    print(f"[*] Server đang lắng nghe tại {HOST}:{PORT}")
    print("[*] Hãy mở Godot (Scenes/level.tscn), đảm bảo Player 2 bật 'Ai Network Mode: ON' và bấm F5!")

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
                    packet = json.loads(line)
                except json.JSONDecodeError:
                    continue

                state_dict = packet.get("state", {})
                player_rot = float(state_dict.get("rotation", 0.0))

                obs_np = godot_state_to_killfield_obs(state_dict)
                obs_t = torch.from_numpy(obs_np).unsqueeze(0)

                bullet_mask = torch.zeros((1, BULLET_SLOTS), dtype=torch.bool)
                if obs_np[BULLET_OFFSET] > 0.5:
                    bullet_mask[0, 0] = True

                with torch.no_grad():
                    logits, _, _ = model.step(obs_t, bullet_mask)
                    move_logits, fire_logits = logits
                    move_idx = int(torch.argmax(move_logits, dim=-1).item())
                    fire_idx = int(torch.argmax(fire_logits, dim=-1).item())

                resp = killfield_action_to_godot(
                    move_idx=move_idx,
                    fire_idx=fire_idx,
                    player_rot=player_rot,
                    tank_controls=True,
                )

                if step % 30 == 1:
                    print(f"[Step {step:04d}] Killfield -> move_idx={move_idx}, fire={fire_idx} | Godot -> {resp}")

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
