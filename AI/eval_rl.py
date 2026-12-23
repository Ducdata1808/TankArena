"""
AI/eval_rl.py
Đánh giá mô hình RL Tank Arena qua 2 chế độ:
1. Kiểm tra nhanh 6 tình huống hành vi tổng hợp (--probe_only, không cần mở Godot):
   - Kiểm tra AI đổi hướng linh hoạt theo 4 phía (Phải/Trái/Xuống/Lên)
   - Kiểm tra xác suất bắn khi có LOS + ngắm chuẩn (shoot_p > 0.80) và khi khuất tường (LOS=0)
2. Đấu kiểm chuẩn trực tiếp trong Godot headless (--episodes N --stage 0|1|2|3):
   - Đo chính xác Win-Rate, Loss-Rate, Timeout-Rate và Điểm TB trước Bot Stage 0..3
   - Xuất báo cáo JSON (--output_json) cho pipeline tự động quyết định lên Nấc tiếp theo.
"""

import os
import json
import time
import socket
import selectors
import argparse
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

from dataset import (
    DEFAULT_FRAME_STACK,
    FEATURE_DIM_V2,
    FrameStacker,
    extract_features,
    get_feature_dim,
)
from rl_model import decode_discrete_move
from train_rl import (
    EnvSlot,
    HOST,
    build_rl_model,
    decode_action_row_for_godot,
    extract_shoot_mask,
    find_godot_binary,
    infer_action_mode_from_checkpoint,
    infer_frame_stack_from_checkpoint,
    infer_hidden_dim_from_checkpoint,
    infer_obs_version_from_checkpoint,
    infer_round_outcome,
    launch_godot_workers,
    stop_godot_workers,
)


def load_model_for_eval(weights_path: str, device: torch.device = torch.device("cpu")) -> dict:
    ckpt = torch.load(weights_path, map_location=device)
    obs_version = infer_obs_version_from_checkpoint(ckpt)
    action_mode = infer_action_mode_from_checkpoint(ckpt)
    hidden_dim = infer_hidden_dim_from_checkpoint(ckpt, action_mode)
    frame_stack = infer_frame_stack_from_checkpoint(ckpt, obs_version)
    state_dim = get_feature_dim(obs_version, frame_stack=frame_stack)

    model = build_rl_model(action_mode, state_dim, hidden_dim).to(device)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()

    meta = {}
    if isinstance(ckpt, dict):
        for key in ("iteration", "mean_reward", "win_rate", "curriculum_stage", "reward_profile", "self_play"):
            if key in ckpt:
                meta[key] = ckpt[key]

    return {
        "model": model,
        "obs_version": obs_version,
        "action_mode": action_mode,
        "hidden_dim": hidden_dim,
        "frame_stack": frame_stack,
        "state_dim": state_dim,
        "metadata": meta,
    }


def _make_synthetic_v2_vec(
    dx: float,
    dy: float,
    dist: float,
    has_los: float,
    aim_align: float,
    cos_rot: float = 1.0,
    sin_rot: float = 0.0,
    bullet_dx: float = 0.0,
    bullet_dy: float = 0.0,
    bullet_approach: float = 0.0,
) -> np.ndarray:
    vec = [1.0] * 16  # 16 tia tường thoáng
    vec.extend([0.5, 0.5, cos_rot, sin_rot, 1.0, 1.0])  # self: center, full HP, full ammo
    vec.extend([dx, dy, dist, has_los, aim_align])
    vec.extend([bullet_dx, bullet_dy, bullet_approach])
    return np.array(vec, dtype=np.float32)


def run_behavioral_probe(
    model,
    obs_version: str,
    action_mode: str,
    frame_stack: int = DEFAULT_FRAME_STACK,
    device: torch.device = torch.device("cpu"),
) -> dict:
    """
    Kiểm tra 6 tình huống hành vi chuẩn (4 hướng di chuyển + bắn khi có LOS + hành vi khi khuất tường).
    """
    if obs_version not in ("v2", "v3"):
        return {
            "supported": False,
            "reason": f"Behavioral probe chỉ áp dụng cho obs_version v2/v3 (hiện tại: {obs_version})",
            "passed": True,
        }

    # 6 kịch bản chuẩn theo hệ Egocentric đơn vị (cos Δθ, sin Δθ, dist, has_los, ring_signal)
    scenarios = [
        ("enemy_ahead_los", _make_synthetic_v2_vec(1.0, 0.0, 0.25, 1.0, 0.0, 1.0, 0.0)),
        ("enemy_right_los", _make_synthetic_v2_vec(0.0, 1.0, 0.25, 1.0, 0.0, 1.0, 0.0)),
        ("enemy_left_los", _make_synthetic_v2_vec(0.0, -1.0, 0.25, 1.0, 0.0, 1.0, 0.0)),
        ("enemy_behind_los", _make_synthetic_v2_vec(-1.0, 0.0, 0.25, 1.0, 0.0, 1.0, 0.0)),
        ("enemy_behind_wall_nav", _make_synthetic_v2_vec(0.707, -0.707, 0.55, 0.0, 1.0, 1.0, 0.0)),
        ("combat_under_fire", _make_synthetic_v2_vec(1.0, 0.0, 0.22, 1.0, 0.0, 1.0, 0.0, 0.22, 0.03, 0.95)),
    ]

    details = []
    dir_vectors = []
    los_shoot_probs = []
    no_los_shoot_prob = 0.0

    for name, v2_vec in scenarios:
        obs_np = np.concatenate([v2_vec] * frame_stack, axis=0) if obs_version == "v3" else v2_vec
        x_t = torch.from_numpy(obs_np).unsqueeze(0).to(device)
        with torch.no_grad():
            if action_mode in ("discrete", "discrete_sep"):
                move_logits, shoot_logits, val = model.forward(x_t)
                move_idx = int(torch.argmax(move_logits, dim=-1).item())
                mx, my = decode_discrete_move(move_idx)
                shoot_p = float(torch.sigmoid(shoot_logits).item())
            else:
                move_mean, _, shoot_logits, val = model.forward(x_t)
                mx = float(np.clip(move_mean[0, 0].item(), -1.0, 1.0))
                my = float(np.clip(move_mean[0, 1].item(), -1.0, 1.0))
                shoot_p = float(torch.sigmoid(shoot_logits).item())

        row = {
            "scenario": name,
            "move_x": round(mx, 3),
            "move_y": round(my, 3),
            "shoot_prob": round(shoot_p, 4),
            "value": round(float(val.item()), 3),
        }
        details.append(row)
        if name.startswith("enemy_") and name.endswith("_los"):
            dir_vectors.append((round(mx, 2), round(my, 2)))
            if name == "enemy_ahead_los":
                los_shoot_probs.append(shoot_p)
        elif name == "combat_under_fire":
            los_shoot_probs.append(shoot_p)
        elif name == "enemy_behind_wall_nav":
            no_los_shoot_prob = shoot_p

    unique_dirs = len(set(dir_vectors))
    mean_los_shoot_p = float(np.mean(los_shoot_probs)) if los_shoot_probs else 0.0
    passed = (unique_dirs >= 2) and (mean_los_shoot_p >= 0.50)

    return {
        "supported": True,
        "unique_4dir_responses": unique_dirs,
        "mean_los_aim_shoot_prob": round(mean_los_shoot_p, 4),
        "no_los_shoot_prob": round(no_los_shoot_prob, 4),
        "meets_stage0_target": (unique_dirs >= 3 and mean_los_shoot_p >= 0.80),
        "passed": passed,
        "scenarios": details,
    }


def run_live_evaluation(
    weights_path: str,
    stage: int = 3,
    episodes: int = 20,
    num_envs: int = 4,
    time_scale: float = 12.0,
    port: int = 11020,
    godot_bin: Optional[str] = None,
    reward_profile: str = "SHAPED_V6",
    deterministic: bool = True,
    temperature: float = 1.0,
    mask_shoot_without_los: bool = False,
    general_spawn: bool = False,
    dynamic_timeout: bool = False,
) -> dict:
    """
    Khởi chạy Godot headless ở Curriculum Stage chỉ định (0..3) và đo Win-Rate / Điểm TB thực tế.
    """
    resolved_bin = find_godot_binary(godot_bin)
    if not resolved_bin:
        raise RuntimeError("Không tìm thấy file thực thi Godot để chạy live evaluation.")

    device = torch.device("cpu")
    loaded = load_model_for_eval(weights_path, device=device)
    model = loaded["model"]
    obs_version = loaded["obs_version"]
    action_mode = loaded["action_mode"]
    frame_stack = loaded["frame_stack"]

    sel = selectors.DefaultSelector()
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((HOST, port))
    server.listen(max(8, num_envs * 2))
    server.setblocking(False)
    sel.register(server, selectors.EVENT_READ, data=None)

    env_slots: Dict[socket.socket, EnvSlot] = {}
    next_id = 0
    godot_procs = []

    def accept_client():
        nonlocal next_id
        try:
            conn, addr = server.accept()
            conn.setblocking(False)
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            slot = EnvSlot(env_id=next_id, conn=conn, addr=addr)
            next_id += 1
            env_slots[conn] = slot
            sel.register(conn, selectors.EVENT_READ, data=slot)
        except BlockingIOError:
            pass

    def close_slot(slot: EnvSlot):
        try:
            sel.unregister(slot.conn)
        except Exception:
            pass
        try:
            slot.conn.close()
        except Exception:
            pass
        env_slots.pop(slot.conn, None)

    ep_rewards: List[float] = []
    ep_steps: List[int] = []
    outcomes: List[str] = []
    slot_steps: Dict[int, int] = {}
    t0 = time.perf_counter()

    try:
        project_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        godot_procs = launch_godot_workers(
            godot_bin=resolved_bin,
            project_dir=project_dir,
            num_envs=num_envs,
            port=port,
            time_scale=time_scale,
            watch_envs=0,
            reward_profile=reward_profile,
            self_play=False,
            dynamic_timeout=dynamic_timeout,
            general_spawn=general_spawn,
        )

        wait_deadline = time.time() + 20.0
        while len(env_slots) < num_envs and time.time() < wait_deadline:
            for key, _ in sel.select(timeout=0.1):
                if key.data is None:
                    accept_client()

        if not env_slots:
            raise RuntimeError(f"Không có tiến trình Godot nào kết nối tới cổng {port} sau 20s.")

        max_eval_wall_sec = max(60.0, episodes * 12.0)
        while len(outcomes) < episodes and (time.perf_counter() - t0) < max_eval_wall_sec:
            if not env_slots:
                break
            events = sel.select(timeout=0.05)
            pending = []
            for key, _ in events:
                if key.data is None:
                    accept_client()
                    continue
                slot: EnvSlot = key.data
                try:
                    chunk = slot.conn.recv(65536)
                except BlockingIOError:
                    continue
                except OSError:
                    close_slot(slot)
                    continue
                if not chunk:
                    close_slot(slot)
                    continue
                slot.rx_buf.extend(chunk)
                while True:
                    nl_pos = slot.rx_buf.find(b"\n")
                    if nl_pos == -1:
                        break
                    raw_line = bytes(slot.rx_buf[:nl_pos]).decode("utf-8", errors="ignore").strip()
                    del slot.rx_buf[: nl_pos + 1]
                    if not raw_line:
                        continue
                    try:
                        packet = json.loads(raw_line)
                    except json.JSONDecodeError:
                        continue
                    state_dict = packet.get("state", {})
                    reward = float(packet.get("reward", 0.0))
                    done = bool(packet.get("done", False))
                    obs_np = slot.build_obs(state_dict, obs_version=obs_version, frame_stack=frame_stack)
                    pending.append((slot, obs_np, reward, done, packet))

            if not pending:
                continue

            batch_states = torch.from_numpy(np.stack([p[1] for p in pending], axis=0)).to(device)
            shoot_mask = extract_shoot_mask(batch_states, obs_version, mask_shoot_without_los)
            with torch.no_grad():
                batch_actions, _, _ = model.get_action(
                    batch_states,
                    deterministic=deterministic,
                    shoot_mask=shoot_mask,
                    temperature=temperature,
                )

            for idx, (slot, _obs, reward, done, packet) in enumerate(pending):
                if slot.conn not in env_slots:
                    continue
                slot.episode_reward += reward
                slot_steps[slot.env_id] = slot_steps.get(slot.env_id, 0) + 1

                if done:
                    outcomes.append(infer_round_outcome(packet, slot.episode_reward))
                    ep_rewards.append(slot.episode_reward)
                    ep_steps.append(slot_steps[slot.env_id])
                    slot.episode_reward = 0.0
                    slot_steps[slot.env_id] = 0
                    slot.reset_frame_stackers()

                mx, my, shoot = decode_action_row_for_godot(batch_actions[idx], action_mode)
                resp = {
                    "move_x": round(mx, 2),
                    "move_y": round(my, 2),
                    "shoot": shoot,
                    "curriculum_stage": int(stage),
                }
                try:
                    slot.conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
                except OSError:
                    close_slot(slot)
    finally:
        for slot in list(env_slots.values()):
            close_slot(slot)
        try:
            sel.unregister(server)
        except Exception:
            pass
        sel.close()
        server.close()
        if godot_procs:
            stop_godot_workers(godot_procs)

    n = len(outcomes)
    wins = sum(1 for o in outcomes if o == "win")
    losses = sum(1 for o in outcomes if o == "loss")
    timeouts = sum(1 for o in outcomes if o == "timeout")

    return {
        "weights": os.path.abspath(weights_path),
        "stage": int(stage),
        "episodes_completed": n,
        "wins": wins,
        "losses": losses,
        "timeouts": timeouts,
        "win_rate": round(wins / n, 4) if n > 0 else 0.0,
        "loss_rate": round(losses / n, 4) if n > 0 else 0.0,
        "timeout_rate": round(timeouts / n, 4) if n > 0 else 0.0,
        "mean_reward": round(float(np.mean(ep_rewards)), 3) if ep_rewards else 0.0,
        "avg_steps": round(float(np.mean(ep_steps)), 1) if ep_steps else 0.0,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def parse_args(argv: Optional[List[str]] = None):
    parser = argparse.ArgumentParser(description="Đánh giá mô hình RL Tank Arena (Probe 6 tình huống & Đấu thực tế)")
    parser.add_argument("--weights", type=str, required=True, help="Đường dẫn file checkpoint (.pt)")
    parser.add_argument("--probe_only", action="store_true", help="Chỉ chạy kiểm tra 6 tình huống hành vi (không mở Godot)")
    parser.add_argument("--stage", type=int, default=3, choices=[0, 1, 2, 3], help="Curriculum Stage của Bot đối thủ (mặc định: 3)")
    parser.add_argument("--episodes", type=int, default=20, help="Số ván đấu đánh giá thực tế (mặc định: 20)")
    parser.add_argument("--num_envs", type=int, default=4, help="Số env Godot headless song song khi đánh giá")
    parser.add_argument("--time_scale", type=float, default=12.0, help="Tốc độ tua nhanh Godot khi đánh giá")
    parser.add_argument("--port", type=int, default=11020, help="Cổng TCP dùng cho đánh giá (mặc định: 11020)")
    parser.add_argument("--godot_bin", type=str, default=None, help="Đường dẫn file thực thi Godot")
    parser.add_argument("--reward_profile", type=str, default="SHAPED_V6", help="Reward profile khi đo điểm")
    parser.add_argument("--mask_shoot_without_los", action="store_true", help="Bật mask khóa bắn khi khuất tường")
    parser.add_argument("--stochastic", action="store_true", help="Đánh giá lấy mẫu ngẫu nhiên thay vì deterministic")
    parser.add_argument("--temperature", type=float, default=1.0, help="Nhiệt độ lấy mẫu khi bật --stochastic")
    parser.add_argument("--general_spawn", action="store_true", help="Dùng random spawn tổng quát")
    parser.add_argument("--dynamic_timeout", action="store_true", help="Dùng timeout động theo BFS")
    parser.add_argument("--output_json", type=str, default=None, help="Lưu kết quả đánh giá ra file JSON")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None):
    args = parse_args(argv)
    loaded = load_model_for_eval(args.weights)
    probe = run_behavioral_probe(
        loaded["model"],
        obs_version=loaded["obs_version"],
        action_mode=loaded["action_mode"],
        frame_stack=loaded["frame_stack"],
    )

    report = {
        "weights": os.path.abspath(args.weights),
        "obs_version": loaded["obs_version"],
        "action_mode": loaded["action_mode"],
        "hidden_dim": loaded["hidden_dim"],
        "frame_stack": loaded["frame_stack"],
        "checkpoint_metadata": loaded["metadata"],
        "behavioral_probe": probe,
    }

    print("=" * 72)
    print(f"ĐÁNH GIÁ CHECKPOINT: {args.weights}")
    print(
        f"  Kiến trúc: {loaded['action_mode']} (hidden={loaded['hidden_dim']}) | "
        f"obs={loaded['obs_version']} (stack={loaded['frame_stack']})"
    )
    if loaded["metadata"]:
        print(f"  Metadata : {loaded['metadata']}")
    if probe.get("supported"):
        print(
            f"  Probe 6 tình huống: 4-hướng phân biệt={probe['unique_4dir_responses']}/4 | "
            f"shoot_p(LOS+aim)={probe['mean_los_aim_shoot_prob']:.3f} | "
            f"shoot_p(no_LOS)={probe['no_los_shoot_prob']:.3f} | "
            f"Target Nấc 0={probe['meets_stage0_target']}"
        )

    if not args.probe_only:
        live = run_live_evaluation(
            weights_path=args.weights,
            stage=args.stage,
            episodes=args.episodes,
            num_envs=args.num_envs,
            time_scale=args.time_scale,
            port=args.port,
            godot_bin=args.godot_bin,
            reward_profile=args.reward_profile,
            deterministic=not args.stochastic,
            temperature=args.temperature,
            mask_shoot_without_los=args.mask_shoot_without_los,
            general_spawn=args.general_spawn,
            dynamic_timeout=args.dynamic_timeout,
        )
        report["live_eval"] = live
        print(
            f"  Đấu thực tế (Stage {live['stage']}, {live['episodes_completed']} ván): "
            f"Win-Rate={live['win_rate'] * 100:.1f}% ({live['wins']}W/{live['losses']}L/{live['timeouts']}T) | "
            f"Điểm TB={live['mean_reward']:+.2f} | TB bước={live['avg_steps']}"
        )
    print("=" * 72)

    if args.output_json:
        out_dir = os.path.dirname(args.output_json)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"[+] Đã lưu báo cáo đánh giá tại: {args.output_json}")


if __name__ == "__main__":
    main()
