"""
AI/sim_100_matches.py
Mô phỏng 100 trận đấu tốc độ tối đa giữa 2 model độ khó Hard:
- Player 1: Chỉ di chuyển (ép shoot = False)
- Player 2: Vừa di chuyển vừa bắn (model Hard đầy đủ)

Cách chạy:
    1. Mở Terminal trong thư mục AI (đã kích hoạt .venv):
       python sim_100_matches.py --matches 100
    2. Chạy Godot với cờ self-play và tăng tốc tối đa (16x):
       <đường_dẫn_godot.exe> --path .. --headless -- --self-play --time-scale=16.0
       (Hoặc bỏ --headless nếu muốn xem trực tiếp trên màn hình)
"""

import os
import json
import time
import socket
import argparse
import threading
import numpy as np
import torch

from dataset import FEATURE_DIM_V2, FrameStacker, extract_features
from rl_model import decode_discrete_move
from play_vs_rl import load_trained_rl_model


def load_difficulty_preset(difficulty: str, manifest_path: str = "../Models/ai_difficulties.json"):
    if not os.path.exists(manifest_path):
        return None
    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get(difficulty.lower())

HOST = "127.0.0.1"
PORT = 11000


def parse_args():
    parser = argparse.ArgumentParser(description="Mô phỏng 100 trận đấu RL AI qua TCP Socket")
    parser.add_argument("--matches", type=int, default=100, help="Số trận cần mô phỏng (mặc định: 100)")
    parser.add_argument("--difficulty", type=str, default="hard", help="Độ khó trong ai_difficulties.json")
    parser.add_argument("--weights", type=str, default=None, help="Đường dẫn file checkpoint .pt trực tiếp (ưu tiên hơn --difficulty)")
    parser.add_argument("--move_only_id", type=int, default=1, choices=[1, 2], help="Player ID chỉ di chuyển (1 hoặc 2)")
    parser.add_argument("--both_shoot", action="store_true", help="Cho phép cả 2 xe đều bắn (đấu tay đôi đầy đủ)")
    parser.add_argument("--port", type=int, default=PORT, help="Cổng TCP lắng nghe (mặc định: 11000)")
    return parser.parse_args()


def main():
    args = parse_args()

    preset = load_difficulty_preset(args.difficulty) if args.weights is None else None
    if args.weights:
        weights_path = args.weights
        deterministic = True
        temperature = 1.0
        mask_shoot_without_los = False
    elif preset:
        weights_path = preset["weights"]
        deterministic = bool(preset.get("deterministic", True))
        temperature = float(preset.get("temperature", 1.0))
        mask_shoot_without_los = bool(preset.get("mask_shoot_without_los", False))
    else:
        weights_path = "../Models/ai_hard.pt"
        deterministic = True
        temperature = 1.0
        mask_shoot_without_los = False

    model, obs_version, action_mode, frame_stack = load_trained_rl_model(weights_path)
    base_dim = FEATURE_DIM_V2

    print("=" * 68)
    print(f"  MÔ PHỎNG {args.matches} TRẬN ĐẤU - WEIGHTS: {weights_path}")
    if args.both_shoot:
        print("  - Player 1 & Player 2: ĐỀU DI CHUYỂN + BẮN")
    else:
        print(f"  - Player {args.move_only_id}: CHỈ DI CHUYỂN (Không bắn)")
        print(f"  - Player {3 - args.move_only_id}: VỪA DI CHUYỂN VỪA BẮN")
    print("=" * 68)

    stats_lock = threading.Lock()
    stats = {
        "matches_done": 0,
        "p1_wins": 0,
        "p2_wins": 0,
        "draws": 0,
        "start_time": time.time(),
        "stop_flag": False,
    }

    # Dùng để đồng bộ kết thúc ván giữa 2 thread (tránh đếm trùng 1 ván 2 lần)
    round_lock = threading.Lock()
    round_outcomes = {}
    connected_players = set()

    def handle_client(conn: socket.socket, addr):
        reader = conn.makefile("r", encoding="utf-8")
        stacker = FrameStacker(frame_stack=frame_stack, base_dim=base_dim) if obs_version == "v3" else None
        player_id = None

        try:
            while not stats["stop_flag"]:
                line = reader.readline()
                if not line:
                    break
                line = line.strip()
                if not line:
                    continue

                try:
                    packet = json.loads(line)
                except json.JSONDecodeError:
                    continue

                state_dict = packet.get("state", {})
                if player_id is None:
                    player_id = int(state_dict.get("player_id", 1))
                    with round_lock:
                        connected_players.add(player_id)
                    role_str = "CHỈ DI CHUYỂN" if player_id == args.move_only_id else "DI CHUYỂN + BẮN"
                    print(f"[+] Player {player_id} đã kết nối ({role_str})")

                done = bool(packet.get("done", False))
                outcome = str(packet.get("round_result", packet.get("outcome", "none")))

                if done:
                    with round_lock:
                        round_outcomes[player_id] = outcome
                        # Nếu cả 2 player đều đã kết nối hoặc chỉ có 1 player kết nối (chơi từ Editor)
                        expected_players = 2 if len(connected_players) >= 2 else 1
                        if len(round_outcomes) >= expected_players:
                            o1 = round_outcomes.get(1, "none")
                            o2 = round_outcomes.get(2, "none")
                            round_outcomes.clear()

                            with stats_lock:
                                if stats["matches_done"] < args.matches:
                                    stats["matches_done"] += 1
                                    if o1 == "win" or o2 == "loss":
                                        stats["p1_wins"] += 1
                                    elif o2 == "win" or o1 == "loss":
                                        stats["p2_wins"] += 1
                                    else:
                                        stats["draws"] += 1

                                    m = stats["matches_done"]
                                    elapsed = time.time() - stats["start_time"]
                                    print(
                                        f"[Trận {m:03d}/{args.matches}] "
                                        f"P1 Thắng: {stats['p1_wins']} | "
                                        f"P2 Thắng: {stats['p2_wins']} | "
                                        f"Hòa/Timeout: {stats['draws']} | "
                                        f"({elapsed:.1f}s)"
                                    )
                                    if m >= args.matches:
                                        stats["stop_flag"] = True

                    if stacker is not None:
                        stacker.reset()
                    # Vẫn gửi phản hồi rỗng để Godot không bị nghẽn
                    conn.sendall((json.dumps({"move_x": 0.0, "move_y": 0.0, "shoot": False}) + "\n").encode("utf-8"))
                    continue

                # Trích xuất đặc trưng & dự đoán
                base_x = extract_features(state_dict, obs_version=obs_version)
                x_np = stacker.push(base_x) if stacker is not None else base_x
                x_t = torch.from_numpy(x_np).unsqueeze(0)

                has_los = bool(state_dict.get("radar", {}).get("nearest_enemy", {}).get("has_los", True))

                with torch.no_grad():
                    action_t, _, _ = model.get_action(
                        x_t, deterministic=deterministic, temperature=temperature
                    )

                if action_mode in ("discrete", "discrete_sep"):
                    move_x, move_y = decode_discrete_move(int(round(action_t[0, 0].item())))
                    shoot = bool(action_t[0, 1].item() >= 0.5)
                else:
                    move_x = float(np.clip(action_t[0, 0].item(), -1.0, 1.0))
                    move_y = float(np.clip(action_t[0, 1].item(), -1.0, 1.0))
                    shoot = bool(action_t[0, 2].item() >= 0.5)

                if mask_shoot_without_los and not has_los:
                    shoot = False

                # Ép bên "chỉ di chuyển" không bao giờ bắn (trừ khi bật --both_shoot)
                if not args.both_shoot and player_id == args.move_only_id:
                    shoot = False

                resp = {"move_x": round(move_x, 2), "move_y": round(move_y, 2), "shoot": shoot}
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))

        except Exception as e:
            if not stats["stop_flag"]:
                print(f"[!] Lỗi kết nối Player {player_id}: {e}")
        finally:
            conn.close()

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.settimeout(1.0)
    server.bind((HOST, args.port))
    server.listen(4)

    print(f"[*] Server đang lắng nghe tại {HOST}:{args.port}...")
    print("[*] Hãy chạy Godot với cờ: -- --self-play --time-scale=16.0\n")

    threads = []
    try:
        while not stats["stop_flag"]:
            try:
                conn, addr = server.accept()
                t = threading.Thread(target=handle_client, args=(conn, addr), daemon=True)
                t.start()
                threads.append(t)
            except socket.timeout:
                continue
    except KeyboardInterrupt:
        print("\n[*] Đã dừng mô phỏng theo yêu cầu người dùng.")
        stats["stop_flag"] = True
    finally:
        server.close()

    # In báo cáo tổng kết
    total = stats["matches_done"]
    if total > 0:
        move_only_wins = stats["p1_wins"] if args.move_only_id == 1 else stats["p2_wins"]
        shooter_wins = stats["p2_wins"] if args.move_only_id == 1 else stats["p1_wins"]
        elapsed = time.time() - stats["start_time"]

        print("\n" + "=" * 68)
        print(f"  KẾT QUẢ THỐNG KÊ SAU {total} TRẬN ĐẤU (Thời gian: {elapsed:.1f}s)")
        print("=" * 68)
        print(f"  - Bên CHỈ DI CHUYỂN (Player {args.move_only_id}):       {move_only_wins:3d} trận ({move_only_wins / total * 100:.1f}%)")
        print(f"  - Bên DI CHUYỂN + BẮN (Player {3 - args.move_only_id}):   {shooter_wins:3d} trận ({shooter_wins / total * 100:.1f}%)")
        print(f"  - Hòa / Hết giờ (Timeout):         {stats['draws']:3d} trận ({stats['draws'] / total * 100:.1f}%)")
        print("=" * 68)


if __name__ == "__main__":
    main()
