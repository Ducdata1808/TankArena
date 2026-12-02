"""
AI/run_training_pipeline.py
Bộ điều phối tự động huấn luyện nối tiếp sau khi xong Nấc 0 (300 vòng):
    [Chờ Nấc 0 xong (nếu đang chạy)]
        -> 0_verify: Hậu kiểm best_rl_sep.pt (Probe 6 tình huống + Eval)
        -> 1 (Nấc 1): SHAPED_V7, bỏ mask, --start_stage 1, 300 vòng -> Eval Stage 3 Bot (cổng >= 65% WR, tự retry 1 lần nếu thiếu)
        -> 2 (Nấc 2): SHAPED_V8 Self-Play + Opponent Pool (600 vòng, chia chặng kiểm chuẩn Stage 3 Bot)
        -> 3 (Nấc 3): Warm-Start v2->v3 Frame Stacking (90 chiều) + Random Spawn & Timeout động (300 vòng)
        -> 4 (Nấc 4): Đóng gói 3 độ khó Easy / Medium / Hard ra Models/ai_difficulties.json

Hỗ trợ:
- --wait_for_port 11000: Chạy ngay bây giờ trong lúc Nấc 0 đang train, tự động bắt đầu ngay khi Nấc 0 kết thúc!
- Lưu trạng thái tại checkpoints/pipeline_state.json để tự resume nếu máy ngủ / Ctrl+C.
- --dry_run: In toàn bộ chiến lược & câu lệnh chi tiết mà không chạy train.
"""

import os
import sys
import json
import time
import shutil
import socket
import argparse
import subprocess
from datetime import datetime
from typing import Dict, List, Optional

AI_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.abspath(os.path.join(AI_DIR, "..", "Models"))


def is_tcp_port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, int(port))) == 0


def wait_for_port_free(
    port: int,
    poll_interval_sec: float = 15.0,
    confirm_checks: int = 2,
    watch_checkpoint: Optional[str] = None,
) -> None:
    if not is_tcp_port_in_use(port):
        print(f"[+] Cổng {port} đang rảnh — bắt đầu pipeline ngay lập tức.")
        return

    print(
        f"[*] Phát hiện tiến trình đang dùng cổng {port} (Nấc 0 đang chạy). "
        f"Sẽ kiểm tra mỗi {poll_interval_sec:.0f}s và tự động nối tiếp ngay khi hoàn tất..."
    )
    free_streak = 0
    while free_streak < confirm_checks:
        busy = is_tcp_port_in_use(port)
        now = datetime.now().strftime("%H:%M:%S")
        if busy:
            free_streak = 0
            ckpt_note = ""
            if watch_checkpoint and os.path.isfile(watch_checkpoint):
                mtime = datetime.fromtimestamp(os.path.getmtime(watch_checkpoint)).strftime("%H:%M:%S")
                size_kb = os.path.getsize(watch_checkpoint) / 1024.0
                ckpt_note = f" | {os.path.basename(watch_checkpoint)}: {size_kb:.0f}KB (cập nhật {mtime})"
            print(f"  [{now}] Nấc 0 vẫn đang chạy trên cổng {port}{ckpt_note}...")
        else:
            free_streak += 1
            print(f"  [{now}] Cổng {port} đã trống ({free_streak}/{confirm_checks} lần xác nhận)...")
        if free_streak < confirm_checks:
            time.sleep(poll_interval_sec)
    print(f"[+] Nấc 0 đã hoàn tất và giải phóng cổng {port}! Khởi động chuỗi Nấc tiếp theo...\n")


def load_pipeline_state(state_path: str) -> dict:
    if os.path.isfile(state_path):
        try:
            with open(state_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "completed_stages": [],
        "stage_results": {},
    }


def save_pipeline_state(state_path: str, state: dict) -> None:
    state["updated_at"] = datetime.now().isoformat(timespec="seconds")
    parent = os.path.dirname(state_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(state_path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)


def build_stage_commands(args) -> Dict[str, dict]:
    """
    Sinh bảng cấu hình & câu lệnh chuẩn cho từng Nấc (hàm thuần túy, dễ kiểm thử bằng unit test).
    """
    py = sys.executable or "python3"
    train_script = os.path.join(AI_DIR, "train_rl.py")
    eval_script = os.path.join(AI_DIR, "eval_rl.py")

    def common_train_flags(port: int, time_scale: float) -> List[str]:
        cmd = [
            py,
            train_script,
            "--profile", args.profile,
            "--launch_godot",
            "--num_envs", str(args.num_envs),
            "--time_scale", f"{time_scale:.1f}",
            "--port", str(port),
        ]
        if args.device != "auto":
            cmd.extend(["--device", args.device])
        if args.godot_bin:
            cmd.extend(["--godot_bin", args.godot_bin])
        if args.watch_envs > 0:
            cmd.extend(["--watch_envs", str(args.watch_envs)])
        return cmd

    def build_eval_cmd(weights: str, stage: int, out_json: str, probe_only: bool = False, extra_flags: Optional[List[str]] = None) -> List[str]:
        cmd = [py, eval_script, "--weights", weights, "--output_json", out_json]
        if probe_only:
            cmd.append("--probe_only")
        else:
            cmd.extend([
                "--stage", str(stage),
                "--episodes", str(args.eval_episodes),
                "--num_envs", str(args.num_envs),
                "--time_scale", f"{args.time_scale:.1f}",
                "--port", str(args.eval_port),
            ])
            if args.godot_bin:
                cmd.extend(["--godot_bin", args.godot_bin])
        if extra_flags:
            cmd.extend(extra_flags)
        return cmd

    ckpt_dir = args.checkpoints_dir
    n0_ckpt = args.stage0_ckpt
    n1_ckpt = os.path.join(ckpt_dir, "best_rl_stage1.pt")
    n2_ckpt = os.path.join(ckpt_dir, "best_rl_stage2.pt")
    n3_ckpt = os.path.join(ckpt_dir, "best_rl_stage3.pt")
    pool_dir = os.path.join(ckpt_dir, "pool")

    stage1_cmd = common_train_flags(args.port, args.time_scale) + [
        "--reward_profile", "SHAPED_V7",
        "--auto_curriculum",
        "--start_stage", str(args.stage1_start_stage),
        "--curriculum_thresholds", args.stage1_thresholds,
        "--iterations", str(args.stage1_iters),
        "--lr", "2.5e-4",
        "--lr_final", "5e-5",
        "--entropy_start", "0.020",
        "--entropy_end", "0.004",
        "--reset_optimizer",
        "--resume", n0_ckpt,
        "--save_path", n1_ckpt,
        "--metrics_path", os.path.join(ckpt_dir, "metrics_stage1.json"),
    ]

    stage1_retry_cmd = common_train_flags(args.port, args.time_scale) + [
        "--reward_profile", "SHAPED_V7",
        "--auto_curriculum",
        "--start_stage", "2",
        "--curriculum_thresholds", "4.0,7.0,10.0",
        "--iterations", str(args.stage1_retry_iters),
        "--lr", "1.5e-4",
        "--lr_final", "4e-5",
        "--entropy_start", "0.015",
        "--entropy_end", "0.003",
        "--resume", n1_ckpt,
        "--save_path", n1_ckpt,
        "--metrics_path", os.path.join(ckpt_dir, "metrics_stage1_retry.json"),
    ]

    # Nấc 2 chia thành các chặng (block) để kiểm chuẩn khách quan với Stage 3 Bot ở giữa chặng
    stage2_blocks = []
    remaining = int(args.stage2_iters)
    block_size = max(50, int(args.stage2_eval_block))
    block_idx = 0
    while remaining > 0:
        cur_iters = min(block_size, remaining)
        block_idx += 1
        resume_src = n1_ckpt if block_idx == 1 else os.path.join(ckpt_dir, "best_rl_stage2_latest.pt")
        cmd = common_train_flags(args.port, args.stage2_time_scale) + [
            "--reward_profile", "SHAPED_V8",
            "--self_play",
            "--pool_dir", pool_dir,
            "--pool_save_interval", str(args.pool_save_interval),
            "--self_play_recent_prob", "0.8",
            "--iterations", str(cur_iters),
            "--lr", "2.0e-4" if block_idx == 1 else "1.5e-4",
            "--lr_final", "5e-5",
            "--entropy_start", "0.018" if block_idx == 1 else "0.012",
            "--entropy_end", "0.004",
            "--resume", resume_src,
            "--save_path", n2_ckpt,
            "--metrics_path", os.path.join(ckpt_dir, f"metrics_stage2_block{block_idx}.json"),
        ]
        if block_idx == 1:
            cmd.append("--reset_optimizer")
        stage2_blocks.append({
            "block": block_idx,
            "iterations": cur_iters,
            "train_cmd": cmd,
            "eval_json": os.path.join(ckpt_dir, f"eval_stage2_block{block_idx}.json"),
        })
        remaining -= cur_iters

    stage3_cmd = common_train_flags(args.port, args.stage2_time_scale) + [
        "--obs_version", "v3",
        "--frame_stack", str(args.frame_stack),
        "--reward_profile", "SHAPED_V8",
        "--self_play",
        "--pool_dir", pool_dir,
        "--pool_save_interval", str(args.pool_save_interval),
        "--self_play_recent_prob", "0.8",
        "--dynamic_timeout",
        "--general_spawn",
        "--iterations", str(args.stage3_iters),
        "--lr", "1.5e-4",
        "--lr_final", "3e-5",
        "--entropy_start", "0.012",
        "--entropy_end", "0.003",
        "--reset_optimizer",
        "--resume", n2_ckpt,
        "--save_path", n3_ckpt,
        "--metrics_path", os.path.join(ckpt_dir, "metrics_stage3.json"),
    ]

    return {
        "paths": {
            "stage0": n0_ckpt,
            "stage1": n1_ckpt,
            "stage2": n2_ckpt,
            "stage3": n3_ckpt,
            "pool_dir": pool_dir,
            "models_dir": args.models_dir,
            "manifest": os.path.join(args.models_dir, "ai_difficulties.json"),
        },
        "0_verify": {
            "probe_cmd": build_eval_cmd(n0_ckpt, stage=1, out_json=os.path.join(ckpt_dir, "eval_stage0_probe.json"), probe_only=True),
            "live_cmd": build_eval_cmd(n0_ckpt, stage=1, out_json=os.path.join(ckpt_dir, "eval_stage0_live.json"), probe_only=False, extra_flags=["--mask_shoot_without_los"]),
        },
        "1": {
            "train_cmd": stage1_cmd,
            "retry_cmd": stage1_retry_cmd,
            "eval_cmd": build_eval_cmd(n1_ckpt, stage=3, out_json=os.path.join(ckpt_dir, "eval_stage1_s3.json")),
            "eval_json": os.path.join(ckpt_dir, "eval_stage1_s3.json"),
        },
        "2": {
            "blocks": stage2_blocks,
            "eval_cmd_template": lambda weights, out_json: build_eval_cmd(weights, stage=3, out_json=out_json),
        },
        "3": {
            "train_cmd": stage3_cmd,
            "eval_cmd": build_eval_cmd(
                n3_ckpt,
                stage=3,
                out_json=os.path.join(ckpt_dir, "eval_stage3_s3.json"),
                extra_flags=["--general_spawn", "--dynamic_timeout"],
            ),
            "eval_json": os.path.join(ckpt_dir, "eval_stage3_s3.json"),
        },
    }


def package_difficulties(
    stage0_ckpt: str,
    stage1_ckpt: str,
    stage2_ckpt: str,
    stage3_ckpt: str,
    models_dir: str,
    stage_results: Optional[dict] = None,
) -> dict:
    """
    Nấc 4: Đóng gói 3 mức độ khó (Easy / Medium / Hard) ra thư mục Models/ và file ai_difficulties.json.
    Tự động chọn model mạnh nhất giữa Nấc 3 và Nấc 2 (dựa trên Win-Rate vs Stage 3 Bot) làm Hard.
    """
    os.makedirs(models_dir, exist_ok=True)
    stage_results = stage_results or {}

    def pick_existing(*candidates: str) -> Optional[str]:
        for c in candidates:
            if c and os.path.isfile(c):
                return c
        return None

    easy_src = pick_existing(stage0_ckpt, stage1_ckpt)
    medium_src = pick_existing(stage1_ckpt, stage0_ckpt)

    # Chọn Hard tốt nhất giữa Nấc 3 và Nấc 2 dựa trên kết quả eval Stage 3 Bot
    s2_wr = float(stage_results.get("2", {}).get("best_stage3_bot_win_rate", -1.0))
    s3_wr = float(stage_results.get("3", {}).get("stage3_bot_win_rate", -1.0))
    if os.path.isfile(stage3_ckpt) and os.path.isfile(stage2_ckpt):
        hard_src = stage3_ckpt if s3_wr >= s2_wr - 0.03 else stage2_ckpt
    else:
        hard_src = pick_existing(stage3_ckpt, stage2_ckpt, stage1_ckpt, stage0_ckpt)

    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }

    presets = [
        ("easy", easy_src, "ai_easy.pt", False, 1.3, True, "Nấc 0 (stochastic temperature=1.3, mask bắn khuất tường)"),
        ("medium", medium_src, "ai_medium.pt", False, 0.7, False, "Nấc 1 (biết vượt tường, bắn nảy tường & né đạn cơ bản)"),
        ("hard", hard_src, "ai_hard.pt", True, 1.0, False, "Nấc 2/3 (Self-Play + Frame Stacking, deterministic)"),
    ]

    for key, src, dst_name, det, temp, mask_los, desc in presets:
        dst_abs = os.path.join(models_dir, dst_name)
        if src and os.path.isfile(src):
            shutil.copy2(src, dst_abs)
            # Lưu đường dẫn tương đối từ AI/ để play_vs_rl.py dùng thuận tiện trên mọi máy
            rel_from_ai = os.path.relpath(dst_abs, AI_DIR)
        else:
            rel_from_ai = src or ""

        manifest[key] = {
            "weights": rel_from_ai,
            "source_checkpoint": os.path.relpath(src, AI_DIR) if (src and os.path.isfile(src)) else "",
            "deterministic": det,
            "temperature": temp,
            "mask_shoot_without_los": mask_los,
            "description": desc,
        }

    manifest_path = os.path.join(models_dir, "ai_difficulties.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return manifest


def run_subprocess(cmd: List[str], dry_run: bool = False) -> int:
    pretty = " ".join(cmd)
    print(f"\n>>> {pretty}")
    if dry_run:
        return 0
    proc = subprocess.run(cmd, cwd=AI_DIR)
    return proc.returncode


def read_json_safe(path: str) -> dict:
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def parse_args(argv: Optional[List[str]] = None):
    parser = argparse.ArgumentParser(description="Chiến lược tự động chạy Nấc 1 -> Nấc 4 sau khi xong Nấc 0 (300 vòng)")
    parser.add_argument("--profile", type=str, default="m1", choices=["auto", "m1", "rtx4060ti", "cuda", "cpu"], help="Profile phần cứng")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"], help="Thiết bị tính toán")
    parser.add_argument("--num_envs", type=int, default=4, help="Số môi trường Godot song song (Air M1: 4, RTX 4060 Ti: 8-12)")
    parser.add_argument("--time_scale", type=float, default=12.0, help="Tốc độ tua nhanh cho Nấc 1 & Eval (mặc định: 12.0x)")
    parser.add_argument("--stage2_time_scale", type=float, default=10.0, help="Tốc độ tua nhanh cho Nấc 2/3 Self-Play (mặc định: 10.0x vì 2 socket/env)")
    parser.add_argument("--watch_envs", type=int, default=0, help="Số cửa sổ Godot hiển thị trực tiếp")
    parser.add_argument("--godot_bin", type=str, default=None, help="Đường dẫn binary Godot")
    parser.add_argument("--port", type=int, default=11000, help="Cổng TCP train chính (mặc định: 11000)")
    parser.add_argument("--eval_port", type=int, default=11020, help="Cổng TCP chạy đánh giá kiểm chuẩn (mặc định: 11020)")
    parser.add_argument("--wait_for_port", type=int, default=11000, help="Chờ cổng này trống (Nấc 0 chạy xong) trước khi bắt đầu; đặt 0 để bỏ qua")
    parser.add_argument("--poll_interval", type=float, default=15.0, help="Chu kỳ kiểm tra cổng trống (giây)")
    parser.add_argument("--stages", type=str, default="0_verify,1,2,3,4", help="Danh sách các bước chạy (mặc định: 0_verify,1,2,3,4)")
    parser.add_argument("--checkpoints_dir", type=str, default=os.path.join(AI_DIR, "checkpoints"), help="Thư mục checkpoints")
    parser.add_argument("--models_dir", type=str, default=MODELS_DIR, help="Thư mục Models đóng gói Nấc 4")
    parser.add_argument("--stage0_ckpt", type=str, default=os.path.join(AI_DIR, "checkpoints", "best_rl_sep.pt"), help="Checkpoint tốt nghiệp Nấc 0")
    # Tham số từng Nấc
    parser.add_argument("--stage1_iters", type=int, default=300, help="Số vòng Nấc 1 (mặc định: 300)")
    parser.add_argument("--stage1_retry_iters", type=int, default=150, help="Số vòng bổ sung nếu Nấc 1 chưa đạt ngưỡng Win-Rate (0 để tắt)")
    parser.add_argument("--stage1_min_win_rate", type=float, default=0.65, help="Ngưỡng Win-Rate trước Stage 3 Bot để tốt nghiệp Nấc 1 (mặc định: 0.65)")
    parser.add_argument("--stage1_start_stage", type=int, default=1, choices=[0, 1, 2, 3], help="Curriculum stage khởi đầu cho Nấc 1 (mặc định: 1)")
    parser.add_argument("--stage1_thresholds", type=str, default="6.0,10.0,14.0", help="Ngưỡng điểm TB lên Stage 1,2,3 ở Nấc 1")
    parser.add_argument("--stage2_iters", type=int, default=600, help="Tổng số vòng Nấc 2 Self-Play (mặc định: 600)")
    parser.add_argument("--stage2_eval_block", type=int, default=300, help="Cứ sau bao nhiêu vòng Nấc 2 sẽ kiểm chuẩn với Stage 3 Bot (mặc định: 300)")
    parser.add_argument("--pool_save_interval", type=int, default=50, help="Lưu snapshot vào pool mỗi N vòng (mặc định: 50)")
    parser.add_argument("--stage3_iters", type=int, default=300, help="Số vòng Nấc 3 Frame Stacking v3 (mặc định: 300)")
    parser.add_argument("--frame_stack", type=int, default=3, help="Số khung xếp chồng Nấc 3 (mặc định: 3 -> 90 chiều)")
    parser.add_argument("--eval_episodes", type=int, default=30, help="Số ván kiểm chuẩn đối đầu Stage 3 Bot (mặc định: 30)")
    parser.add_argument("--skip_live_eval", action="store_true", help="Bỏ qua đấu kiểm chuẩn Godot giữa các nấc (chỉ chạy probe nhanh)")
    parser.add_argument("--force_rerun", action="store_true", help="Chạy lại cả các bước đã đánh dấu hoàn thành trong pipeline_state.json")
    parser.add_argument("--dry_run", action="store_true", help="Chỉ in kế hoạch & câu lệnh chi tiết mà không thực thi")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None):
    args = parse_args(argv)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    plan = build_stage_commands(args)
    paths = plan["paths"]
    state_path = os.path.join(args.checkpoints_dir, "pipeline_state.json")
    state = load_pipeline_state(state_path)

    print("=" * 78)
    print("  CHIẾN LƯỢC TỰ ĐỘNG HUẤN LUYỆN SAU NẤC 0 (300 -> 600 -> 1200 -> 1500)")
    print("=" * 78)
    print(f"[+] Profile: {args.profile} | Envs: {args.num_envs} | Stages: {stages} | Dry-Run: {args.dry_run}")
    print(f"[+] Checkpoint Nấc 0: {paths['stage0']}")
    print(f"[+] File trạng thái : {state_path}")

    if not args.dry_run and args.wait_for_port > 0:
        wait_for_port_free(
            port=args.wait_for_port,
            poll_interval_sec=args.poll_interval,
            watch_checkpoint=paths["stage0"],
        )

    def should_skip(stage_key: str) -> bool:
        if args.force_rerun or args.dry_run:
            return False
        return stage_key in state.get("completed_stages", [])

    def mark_done(stage_key: str, result: dict) -> None:
        if args.dry_run:
            return
        if stage_key not in state["completed_stages"]:
            state["completed_stages"].append(stage_key)
        state["stage_results"][stage_key] = result
        save_pipeline_state(state_path, state)

    # --- PHASE 0_VERIFY: Hậu kiểm Nấc 0 ---
    if "0_verify" in stages:
        if should_skip("0_verify"):
            print("\n[SKIP] 0_verify đã hoàn thành trước đó.")
        else:
            print("\n" + "-" * 78)
            print("[GIAI ĐOẠN 0_VERIFY] Kiểm tra hành vi 6 tình huống & sao lưu bản Easy từ Nấc 0")
            print("-" * 78)
            if not args.dry_run and not os.path.isfile(paths["stage0"]):
                print(f"[!] Lỗi: Không tìm thấy checkpoint Nấc 0 tại {paths['stage0']}. Dừng pipeline.")
                sys.exit(1)

            rc = run_subprocess(plan["0_verify"]["probe_cmd"], dry_run=args.dry_run)
            if rc != 0:
                print(f"[!] Probe Nấc 0 thất bại (exit={rc}).")
                sys.exit(rc)

            live_res = {}
            if not args.skip_live_eval:
                rc_live = run_subprocess(plan["0_verify"]["live_cmd"], dry_run=args.dry_run)
                if rc_live == 0 and not args.dry_run:
                    live_res = read_json_safe(os.path.join(args.checkpoints_dir, "eval_stage0_live.json")).get("live_eval", {})

            # Sao lưu an toàn bản Nấc 0 trước khi chuyển sang Nấc 1
            if not args.dry_run:
                backup_dir = os.path.join(args.checkpoints_dir, "difficulties")
                os.makedirs(backup_dir, exist_ok=True)
                shutil.copy2(paths["stage0"], os.path.join(backup_dir, "easy_n0.pt"))
                probe_data = read_json_safe(os.path.join(args.checkpoints_dir, "eval_stage0_probe.json"))
                mark_done("0_verify", {"probe": probe_data.get("behavioral_probe", {}), "live_stage1_eval": live_res})

    # --- PHASE 1: NẤC 1 (SHAPED_V7, bỏ mask, 300 -> 600) ---
    if "1" in stages:
        if should_skip("1"):
            print("\n[SKIP] Nấc 1 đã hoàn thành trước đó.")
        else:
            print("\n" + "-" * 78)
            print("[NẤC 1] SHAPED_V7 (Đạn nảy tường +5.5) | Bỏ Mask bắn | Auto-Curriculum")
            print("-" * 78)
            rc = run_subprocess(plan["1"]["train_cmd"], dry_run=args.dry_run)
            if rc != 0:
                print(f"[!] Nấc 1 gặp lỗi (exit={rc}). Dừng pipeline.")
                sys.exit(rc)

            eval_wr = 1.0
            eval_data = {}
            if not args.skip_live_eval:
                rc_ev = run_subprocess(plan["1"]["eval_cmd"], dry_run=args.dry_run)
                if rc_ev == 0 and not args.dry_run:
                    eval_data = read_json_safe(plan["1"]["eval_json"])
                    eval_wr = float(eval_data.get("live_eval", {}).get("win_rate", 0.0))
                    print(f"[i] Kết quả tốt nghiệp Nấc 1 (Stage 3 Bot): Win-Rate = {eval_wr * 100:.1f}% (Mục tiêu >= {args.stage1_min_win_rate * 100:.0f}%)")

                    if eval_wr < args.stage1_min_win_rate and args.stage1_retry_iters > 0:
                        print(f"[*] Chưa đạt ngưỡng {args.stage1_min_win_rate * 100:.0f}% -> Tự động chạy thêm {args.stage1_retry_iters} vòng luyện chuyên sâu Nấc 1...")
                        rc_retry = run_subprocess(plan["1"]["retry_cmd"], dry_run=args.dry_run)
                        if rc_retry == 0:
                            run_subprocess(plan["1"]["eval_cmd"], dry_run=args.dry_run)
                            eval_data = read_json_safe(plan["1"]["eval_json"])
                            eval_wr = float(eval_data.get("live_eval", {}).get("win_rate", eval_wr))
                            print(f"[i] Sau luyện bổ sung Nấc 1: Win-Rate = {eval_wr * 100:.1f}%")

            if not args.dry_run:
                backup_dir = os.path.join(args.checkpoints_dir, "difficulties")
                os.makedirs(backup_dir, exist_ok=True)
                if os.path.isfile(paths["stage1"]):
                    shutil.copy2(paths["stage1"], os.path.join(backup_dir, "medium_n1.pt"))
                mark_done("1", {
                    "checkpoint": paths["stage1"],
                    "stage3_bot_win_rate": eval_wr,
                    "passed_gate": eval_wr >= args.stage1_min_win_rate,
                    "train_metrics": read_json_safe(os.path.join(args.checkpoints_dir, "metrics_stage1.json")),
                })

    # --- PHASE 2: NẤC 2 (Self-Play + Opponent Pool + SHAPED_V8) ---
    if "2" in stages:
        if should_skip("2"):
            print("\n[SKIP] Nấc 2 đã hoàn thành trước đó.")
        else:
            print("\n" + "-" * 78)
            print("[NẤC 2] Self-Play + Opponent Pool (checkpoints/pool/) + SHAPED_V8")
            print("-" * 78)
            if not args.dry_run:
                os.makedirs(paths["pool_dir"], exist_ok=True)
                if os.path.isfile(paths["stage0"]):
                    shutil.copy2(paths["stage0"], os.path.join(paths["pool_dir"], "pool_seed_0000_n0.pt"))
                if os.path.isfile(paths["stage1"]):
                    shutil.copy2(paths["stage1"], os.path.join(paths["pool_dir"], "pool_seed_0300_n1.pt"))
                print(f"[+] Đã nạp seed Nấc 0 & Nấc 1 vào Opponent Pool: {paths['pool_dir']}")

            best_s2_wr = -1.0
            best_s2_eval_ckpt = os.path.join(args.checkpoints_dir, "best_rl_stage2_eval_best.pt")
            block_summaries = []

            for blk in plan["2"]["blocks"]:
                print(f"\n[*] Nấc 2 — Chặng {blk['block']} ({blk['iterations']} vòng Self-Play)...")
                rc = run_subprocess(blk["train_cmd"], dry_run=args.dry_run)
                if rc != 0:
                    print(f"[!] Nấc 2 chặng {blk['block']} gặp lỗi (exit={rc}). Dừng pipeline.")
                    sys.exit(rc)

                candidate_ckpt = os.path.join(args.checkpoints_dir, "best_rl_stage2_latest.pt")
                if not args.dry_run and not os.path.isfile(candidate_ckpt):
                    candidate_ckpt = paths["stage2"]

                blk_wr = -1.0
                if not args.skip_live_eval:
                    ev_cmd = plan["2"]["eval_cmd_template"](candidate_ckpt, blk["eval_json"])
                    rc_ev = run_subprocess(ev_cmd, dry_run=args.dry_run)
                    if rc_ev == 0 and not args.dry_run:
                        ev_data = read_json_safe(blk["eval_json"])
                        blk_wr = float(ev_data.get("live_eval", {}).get("win_rate", 0.0))
                        print(f"[i] Kiểm chuẩn Chặng {blk['block']} vs Stage 3 Bot: Win-Rate = {blk_wr * 100:.1f}%")
                        if blk_wr >= best_s2_wr and os.path.isfile(candidate_ckpt):
                            best_s2_wr = blk_wr
                            shutil.copy2(candidate_ckpt, best_s2_eval_ckpt)
                block_summaries.append({"block": blk["block"], "stage3_bot_win_rate": blk_wr})

            if not args.dry_run:
                if os.path.isfile(best_s2_eval_ckpt):
                    shutil.copy2(best_s2_eval_ckpt, paths["stage2"])
                mark_done("2", {
                    "checkpoint": paths["stage2"],
                    "best_stage3_bot_win_rate": best_s2_wr,
                    "blocks": block_summaries,
                })

    # --- PHASE 3: NẤC 3 (Warm-Start v2 -> v3 Frame Stacking 90 chiều + Đa bản đồ) ---
    if "3" in stages:
        if should_skip("3"):
            print("\n[SKIP] Nấc 3 đã hoàn thành trước đó.")
        else:
            print("\n" + "-" * 78)
            print("[NẤC 3] Warm-Start v2 -> v3 Frame Stacking (90 chiều) + Random Spawn & Timeout động")
            print("-" * 78)
            rc = run_subprocess(plan["3"]["train_cmd"], dry_run=args.dry_run)
            if rc != 0:
                print(f"[!] Nấc 3 gặp lỗi (exit={rc}). Dừng pipeline.")
                sys.exit(rc)

            s3_wr = -1.0
            if not args.skip_live_eval:
                rc_ev = run_subprocess(plan["3"]["eval_cmd"], dry_run=args.dry_run)
                if rc_ev == 0 and not args.dry_run:
                    ev_data = read_json_safe(plan["3"]["eval_json"])
                    s3_wr = float(ev_data.get("live_eval", {}).get("win_rate", 0.0))
                    print(f"[i] Kiểm chuẩn Nấc 3 (v3 90-dim) vs Stage 3 Bot: Win-Rate = {s3_wr * 100:.1f}%")

            if not args.dry_run:
                mark_done("3", {
                    "checkpoint": paths["stage3"],
                    "stage3_bot_win_rate": s3_wr,
                    "train_metrics": read_json_safe(os.path.join(args.checkpoints_dir, "metrics_stage3.json")),
                })

    # --- PHASE 4: NẤC 4 (Đóng gói 3 độ khó Easy / Medium / Hard) ---
    if "4" in stages:
        if should_skip("4"):
            print("\n[SKIP] Nấc 4 đã hoàn thành trước đó.")
        else:
            print("\n" + "-" * 78)
            print("[NẤC 4] Đóng gói 3 độ khó Easy / Medium / Hard -> Models/ai_difficulties.json")
            print("-" * 78)
            if args.dry_run:
                print(f"[DRY-RUN] Sẽ đóng gói ai_easy.pt, ai_medium.pt, ai_hard.pt và {paths['manifest']}")
            else:
                manifest = package_difficulties(
                    stage0_ckpt=paths["stage0"],
                    stage1_ckpt=paths["stage1"],
                    stage2_ckpt=paths["stage2"],
                    stage3_ckpt=paths["stage3"],
                    models_dir=paths["models_dir"],
                    stage_results=state.get("stage_results", {}),
                )
                print(f"[+] Đã tạo manifest độ khó tại: {paths['manifest']}")
                for lvl in ("easy", "medium", "hard"):
                    entry = manifest.get(lvl, {})
                    print(f"    - {lvl.upper():6s}: {entry.get('weights')} (det={entry.get('deterministic')}, temp={entry.get('temperature')})")
                mark_done("4", {"manifest_path": paths["manifest"], "manifest": manifest})

    print("\n" + "=" * 78)
    print("[+] HOÀN TẤT TOÀN BỘ CHIẾN LƯỢC HUẤN LUYỆN TỰ ĐỘNG!")
    print("    Đấu thử ngay với: python3 play_vs_rl.py --difficulty easy|medium|hard")
    print("=" * 78)


if __name__ == "__main__":
    main()
