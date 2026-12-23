"""
AI/play_vs_rl.py
Chạy server suy luận trực tiếp với mô hình PPO Reinforcement Learning đã huấn luyện
để người chơi thi đấu trực tiếp với AI trong game Godot.
Hỗ trợ đầy đủ:
- Tự động nhận diện kích thước đầu vào (v1=23 / v2=30 / v3=90 Frame Stacking) và kiến trúc (discrete_sep / discrete / continuous)
- Nấc 4: Chế độ chọn độ khó trực tiếp (--difficulty easy|medium|hard) từ Models/ai_difficulties.json

Cách chạy:
    python3 play_vs_rl.py --difficulty easy
    python3 play_vs_rl.py --difficulty medium
    python3 play_vs_rl.py --difficulty hard
    python3 play_vs_rl.py --weights checkpoints/best_rl_stage1.pt
"""

import os
import argparse
import socket
import json
import threading
from typing import Optional
import numpy as np
import torch
from dataset import (
    DEFAULT_FRAME_STACK,
    FEATURE_DIM_V1,
    FEATURE_DIM_V2,
    FrameStacker,
    extract_features,
    get_feature_dim,
)
from rl_model import (
    ActorCriticTank,
    DiscreteActorCriticTank,
    SeparateDiscreteActorCriticTank,
    decode_discrete_move,
)

HOST = "127.0.0.1"
PORT = 11000
V2_HAS_LOS_INDEX = 25
DEFAULT_DIFFICULTY_MANIFEST = "../Models/ai_difficulties.json"

DEFAULT_DIFFICULTY_PRESETS = {
    "easy": {
        "weights": "checkpoints/best_rl_sep.pt",
        "deterministic": False,
        "temperature": 1.3,
        "mask_shoot_without_los": True,
        "description": "Nấc 0 (stochastic temperature=1.3)",
    },
    "medium": {
        "weights": "checkpoints/best_rl_stage1.pt",
        "deterministic": False,
        "temperature": 0.7,
        "mask_shoot_without_los": False,
        "description": "Nấc 1 (biết vượt tường, bắn nảy tường & né đạn cơ bản)",
    },
    "hard": {
        "weights": "checkpoints/best_rl_stage3.pt",
        "deterministic": True,
        "temperature": 1.0,
        "mask_shoot_without_los": False,
        "description": "Nấc 2/3 (Self-Play + Frame Stacking, deterministic)",
    },
}


def resolve_difficulty_settings(
    difficulty: str,
    manifest_path: str = DEFAULT_DIFFICULTY_MANIFEST,
) -> dict:
    level = (difficulty or "hard").strip().lower()
    if level not in DEFAULT_DIFFICULTY_PRESETS:
        raise ValueError(f"Độ khó không hợp lệ: '{difficulty}'. Chỉ hỗ trợ: easy, medium, hard.")

    cfg = dict(DEFAULT_DIFFICULTY_PRESETS[level])
    if manifest_path and os.path.isfile(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and level in data and isinstance(data[level], dict):
                cfg.update(data[level])
        except Exception as e:
            print(f"[!] Không đọc được manifest độ khó {manifest_path}: {e}")

    # Fallback chuỗi checkpoint nếu file chính chưa tồn tại
    if not os.path.exists(cfg["weights"]):
        fallbacks = {
            "hard": [
                "checkpoints/best_rl_stage3.pt",
                "checkpoints/best_rl_stage2.pt",
                "checkpoints/best_rl_stage1.pt",
                "checkpoints/best_rl_sep.pt",
            ],
            "medium": [
                "checkpoints/best_rl_stage1.pt",
                "checkpoints/best_rl_sep.pt",
            ],
            "easy": [
                "checkpoints/best_rl_sep.pt",
                "checkpoints/best_rl_discrete.pt",
            ],
        }[level]
        for cand in fallbacks:
            if os.path.exists(cand):
                cfg["weights"] = cand
                break
    return cfg


def parse_args(argv: Optional[list] = None):
    parser = argparse.ArgumentParser(description="Chạy server đấu trực tiếp với Tank Arena RL AI")
    parser.add_argument(
        "--difficulty",
        type=str,
        default=None,
        choices=["easy", "medium", "hard"],
        help="Chọn nhanh mức độ khó đóng gói (Nấc 4): easy / medium / hard",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default=DEFAULT_DIFFICULTY_MANIFEST,
        help="Đường dẫn file manifest độ khó JSON (mặc định: ../Models/ai_difficulties.json)",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Đường dẫn file checkpoint hoặc state_dict (.pt) (ưu tiên hơn --difficulty nếu truyền rõ)",
    )
    parser.add_argument(
        "--mask_shoot_without_los",
        action="store_true",
        help="Khóa bắn khi khuất tường (áp dụng với model obs_version=v2/v3)",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Chạy chế độ lấy mẫu ngẫu nhiên thay vì deterministic",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Nhiệt độ lấy mẫu khi chạy stochastic (vd: 1.3 cho Easy, 0.7 cho Medium)",
    )
    parser.add_argument("--port", type=int, default=PORT, help="Cổng TCP lắng nghe Godot (mặc định: 11000)")
    return parser.parse_args(argv)


def load_trained_rl_model(weights_path: str = "checkpoints/best_rl_model.pt"):
    if not os.path.exists(weights_path):
        alt = os.path.join("../Models", "tank_rl_model.pt")
        if os.path.exists(alt):
            weights_path = alt
        else:
            print(f"[!] Cảnh báo: Không tìm thấy {weights_path}. Khởi tạo model discrete v2 ngẫu nhiên để test.")
            model = DiscreteActorCriticTank(state_dim=FEATURE_DIM_V2, hidden_dim=128)
            model.eval()
            return model, "v2", "discrete", 1

    print(f"[*] Nạp trọng số mô hình RL từ: {weights_path}")
    ckpt = torch.load(weights_path, map_location="cpu")
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
        hidden_dim = int(ckpt.get("hidden_dim", 128))
        explicit_obs = ckpt.get("obs_version", None)
        explicit_stack = ckpt.get("frame_stack", None)
    else:
        state_dict = ckpt
        hidden_dim = 128
        explicit_obs = None
        explicit_stack = None

    if "actor_backbone.0.weight" in state_dict:
        state_dim = int(state_dict["actor_backbone.0.weight"].shape[1])
        hidden_dim = int(state_dict["actor_backbone.0.weight"].shape[0])
        action_mode = "discrete_sep"
    elif "shared_net.0.weight" in state_dict:
        state_dim = int(state_dict["shared_net.0.weight"].shape[1])
        hidden_dim = int(state_dict["shared_net.0.weight"].shape[0])
        action_mode = "discrete" if "actor_move_logits.0.weight" in state_dict else "continuous"
    else:
        state_dim = FEATURE_DIM_V1
        action_mode = "continuous"

    if explicit_obs:
        obs_version = str(explicit_obs)
    elif state_dim > FEATURE_DIM_V2 and state_dim % FEATURE_DIM_V2 == 0:
        obs_version = "v3"
    elif state_dim == FEATURE_DIM_V2:
        obs_version = "v2"
    else:
        obs_version = "v1"

    if obs_version == "v3":
        frame_stack = int(explicit_stack) if explicit_stack else max(1, state_dim // FEATURE_DIM_V2)
        state_dim = get_feature_dim("v3", frame_stack=frame_stack)
    else:
        frame_stack = 1

    print(
        f"[+] Tự nhận diện kiến trúc: action_mode={action_mode} | "
        f"obs_version={obs_version} (state_dim={state_dim}, stack={frame_stack}, hidden_dim={hidden_dim})"
    )

    if action_mode == "discrete_sep":
        model = SeparateDiscreteActorCriticTank(state_dim=state_dim, hidden_dim=hidden_dim)
    elif action_mode == "discrete":
        model = DiscreteActorCriticTank(state_dim=state_dim, hidden_dim=hidden_dim)
    else:
        model = ActorCriticTank(state_dim=state_dim, hidden_dim=hidden_dim)

    model.load_state_dict(state_dict)
    model.eval()
    return model, obs_version, action_mode, frame_stack


def main(argv: Optional[list] = None):
    args = parse_args(argv)

    deterministic = not args.stochastic
    temperature = 1.0 if args.temperature is None else float(args.temperature)
    mask_shoot = bool(args.mask_shoot_without_los)
    weights_path = args.weights or "checkpoints/best_rl_model.pt"

    if args.difficulty:
        diff_cfg = resolve_difficulty_settings(args.difficulty, manifest_path=args.manifest)
        if args.weights is None:
            weights_path = diff_cfg["weights"]
        if not args.stochastic:
            deterministic = bool(diff_cfg.get("deterministic", True))
        if args.temperature is None:
            temperature = float(diff_cfg.get("temperature", 1.0))
        if not args.mask_shoot_without_los:
            mask_shoot = bool(diff_cfg.get("mask_shoot_without_los", False))
        print(
            f"[+] Chế độ độ khó: {args.difficulty.upper()} ({diff_cfg.get('description', '')}) | "
            f"deterministic={deterministic} | temperature={temperature} | mask_no_los={mask_shoot}"
        )

    print("=" * 68)
    print("      THI ĐẤU TRỰC TIẾP VỚI REINFORCEMENT LEARNING AI      ")
    print("=" * 68)

    model, obs_version, action_mode, frame_stack = load_trained_rl_model(weights_path)

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.settimeout(1.0)
    server.bind((HOST, args.port))
    server.listen(4)

    print(f"[*] Server AI đang lắng nghe tại {HOST}:{args.port} (hỗ trợ 1 xe P2 hoặc cả 2 xe AI tự đấu)")
    print("[*] Hãy mở Godot (Scenes/level.tscn) và bấm Play (F5)...")

    infer_lock = threading.Lock()
    stop_event = threading.Event()

    def serve_client(conn: socket.socket, addr):
        try:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            print(f"\n[+] Godot đã kết nối thành công từ: {addr}")
            reader = conn.makefile("r", encoding="utf-8")
            stacker = FrameStacker(frame_stack=frame_stack, base_dim=FEATURE_DIM_V2) if obs_version == "v3" else None

            step = 0
            player_label = "AI"
            while not stop_event.is_set():
                line = reader.readline()
                if not line:
                    print(f"[-] {player_label} ({addr}) đã ngắt kết nối.")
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
                if "player_id" in state_dict:
                    player_label = f"P{int(state_dict['player_id'])}"
                done = bool(packet.get("done", False))
                x_np = extract_features(state_dict, obs_version=obs_version)
                if stacker is not None:
                    x_np = stacker.push(x_np)
                x_t = torch.from_numpy(x_np).unsqueeze(0)

                shoot_mask = None
                if mask_shoot and obs_version in ("v2", "v3"):
                    los_idx = x_t.shape[1] - FEATURE_DIM_V2 + V2_HAS_LOS_INDEX
                    shoot_mask = (x_t[:, los_idx] >= 0.5).float()

                with infer_lock:
                    with torch.no_grad():
                        action_t, _, _ = model.get_action(
                            x_t,
                            deterministic=deterministic,
                            shoot_mask=shoot_mask,
                            temperature=temperature,
                        )

                if action_mode in ("discrete", "discrete_sep"):
                    move_x, move_y = decode_discrete_move(int(round(action_t[0, 0].item())))
                    shoot = bool(action_t[0, 1].item() >= 0.5)
                else:
                    move_x = float(np.clip(action_t[0, 0].item(), -1.0, 1.0))
                    move_y = float(np.clip(action_t[0, 1].item(), -1.0, 1.0))
                    shoot = bool(action_t[0, 2].item() >= 0.5)

                if done:
                    if stacker is not None:
                        stacker.reset()
                    resp = {"move_x": 0.0, "move_y": 0.0, "shoot": False}
                else:
                    if step % 60 == 1:
                        print(
                            f"[{player_label} Step {step:04d}] RL Bot ({action_mode}/{obs_version}) -> "
                            f"Move: ({move_x:+.2f}, {move_y:+.2f}) | Shoot: {shoot}"
                        )
                    resp = {"move_x": round(move_x, 2), "move_y": round(move_y, 2), "shoot": shoot}
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
        except Exception as e:
            if not stop_event.is_set():
                print(f"[!] Lỗi ({addr}): {e}")
        finally:
            try:
                conn.close()
            except Exception:
                pass

    try:
        while True:
            try:
                conn, addr = server.accept()
                t = threading.Thread(target=serve_client, args=(conn, addr), daemon=True)
                t.start()
            except socket.timeout:
                continue
    except KeyboardInterrupt:
        print("\n[*] Đang tắt Server...")
        stop_event.set()
    finally:
        server.close()
        print("[*] Server đã dừng.")


if __name__ == "__main__":
    main()
