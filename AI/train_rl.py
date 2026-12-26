"""
AI/train_rl.py
Huấn luyện xe tăng Tank Arena bằng Học tăng cường (Reinforcement Learning - PPO)
Hỗ trợ đầy đủ Nấc 0 -> Nấc 3:
- Multi-Env (nhiều môi trường Godot --headless chạy song song) với Batched Inference & Per-Env GAE
- Nấc 0: SHAPED_V6 + discrete_sep (256x256 + LayerNorm) + v2 (30 chiều) + --mask_shoot_without_los + --auto_curriculum
- Nấc 1: SHAPED_V7 (thưởng đạn nảy tường +5.5) + --reward_profile + --start_stage + --curriculum_thresholds
- Nấc 2: Self-Play (--self_play) + Opponent Pool (checkpoints/pool/) + SHAPED_V8 + theo dõi Win-Rate
- Nấc 3: Frame Stacking (--obs_version v3 --frame_stack 3, 90 chiều) + Warm-Start v2->v3 + --dynamic_timeout + --general_spawn
"""

import os
import re
import sys
import time
import glob
import random
import shutil
import socket
import selectors
import subprocess
import json
import argparse
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataset import (
    DEFAULT_FRAME_STACK,
    FEATURE_DIM_V1,
    FEATURE_DIM_V2,
    FEATURE_DIM_V3,
    FrameStacker,
    extract_features,
    get_feature_dim,
)
from rl_model import (
    ActorCriticTank,
    DiscreteActorCriticTank,
    SeparateDiscreteActorCriticTank,
    decode_discrete_move,
    expand_v2_state_dict_to_v3,
)
from device_utils import (
    configure_device_runtime,
    print_runtime_summary,
    resolve_training_profile,
)

HOST = "127.0.0.1"
PORT = 11000
V2_HAS_LOS_INDEX = 25  # 16 wall rays + 6 self + [dx, dy, dist, has_los (25), aim_alignment]


@dataclass
class EnvSlot:
    env_id: int
    conn: socket.socket
    addr: tuple
    player_id: int = 2
    godot_env_id: int = -1
    rx_buf: bytearray = field(default_factory=bytearray)
    prev_state_tensor: Optional[torch.Tensor] = None
    prev_action_tensor: Optional[torch.Tensor] = None
    prev_log_prob: Optional[torch.Tensor] = None
    prev_value: Optional[torch.Tensor] = None
    episode_reward: float = 0.0
    last_state_dict: dict = field(default_factory=dict)
    last_obs_np: Optional[np.ndarray] = None
    frame_stacker: Optional[FrameStacker] = None
    opponent_path: Optional[str] = None
    opponent_episodes: int = 0
    opponent_frame_stackers: Dict[int, FrameStacker] = field(default_factory=dict)
    last_ammo: Optional[int] = None
    states: List[torch.Tensor] = field(default_factory=list)
    actions: List[torch.Tensor] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    log_probs: List[torch.Tensor] = field(default_factory=list)
    values: List[torch.Tensor] = field(default_factory=list)
    dones: List[bool] = field(default_factory=list)

    def clear_rollout(self) -> None:
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.log_probs.clear()
        self.values.clear()
        self.dones.clear()

    def build_obs(self, state_dict: dict, obs_version: str, frame_stack: int = DEFAULT_FRAME_STACK) -> np.ndarray:
        base_x = extract_features(state_dict, obs_version=obs_version)
        if obs_version == "v3":
            if self.frame_stacker is None or self.frame_stacker.frame_stack != frame_stack:
                self.frame_stacker = FrameStacker(frame_stack=frame_stack, base_dim=FEATURE_DIM_V2)
            return self.frame_stacker.push(base_x)
        return base_x

    def build_opponent_obs(self, state_dict: dict, opp_obs_version: str, opp_frame_stack: int) -> np.ndarray:
        base_x = extract_features(state_dict, obs_version=opp_obs_version)
        if opp_obs_version == "v3":
            stacker = self.opponent_frame_stackers.get(opp_frame_stack)
            if stacker is None:
                stacker = FrameStacker(frame_stack=opp_frame_stack, base_dim=FEATURE_DIM_V2)
                self.opponent_frame_stackers[opp_frame_stack] = stacker
            return stacker.push(base_x)
        return base_x

    def reset_frame_stackers(self) -> None:
        if self.frame_stacker is not None:
            self.frame_stacker.reset()
        for stacker in self.opponent_frame_stackers.values():
            stacker.reset()


@dataclass
class OpponentModelEntry:
    path: str
    model: nn.Module
    obs_version: str
    action_mode: str
    frame_stack: int


class OpponentPoolManager:
    """
    Quản lý thư mục checkpoints/pool/ cho Nấc 2 & Nấc 3 (Self-Play):
    - Lưu snapshot định kỳ (pool_iter_XXXX.pt)
    - Chọn đối thủ 80% bản gần nhất / 20% bản cũ hơn (chống quên bài)
    - Hỗ trợ đối thủ đa thế hệ (v1/v2/v3) trong cùng 1 pool với LRU cache nhẹ.
    """

    def __init__(self, pool_dir: str, device: torch.device, max_cache: int = 8):
        self.pool_dir = pool_dir
        self.device = device
        self.max_cache = max(1, int(max_cache))
        self._cache: OrderedDict[str, OpponentModelEntry] = OrderedDict()
        os.makedirs(self.pool_dir, exist_ok=True)

    @staticmethod
    def _checkpoint_sort_key(path: str):
        name = os.path.basename(path)
        mtime = os.path.getmtime(path) if os.path.exists(path) else 0.0
        seed_match = re.match(r"^pool_seed_(\d+)", name)
        if seed_match:
            return (0, int(seed_match.group(1)), mtime, name)
        iter_match = re.match(r"^pool_iter_(\d+)", name)
        if iter_match:
            return (1, int(iter_match.group(1)), mtime, name)
        return (2, mtime, 0.0, name)

    def list_checkpoints(self) -> List[str]:
        if not os.path.isdir(self.pool_dir):
            return []
        paths = glob.glob(os.path.join(self.pool_dir, "*.pt"))
        paths.sort(key=self._checkpoint_sort_key)
        return paths

    def sample_checkpoint_path(self, recent_prob: float = 0.8, rng: Optional[random.Random] = None) -> Optional[str]:
        paths = self.list_checkpoints()
        if not paths:
            return None
        if len(paths) == 1:
            return paths[0]

        picker = rng if rng is not None else random
        recent_count = max(1, min(3, (len(paths) + 2) // 3))
        recent_pool = paths[-recent_count:]
        older_pool = paths[:-recent_count]

        if older_pool and picker.random() >= recent_prob:
            return picker.choice(older_pool)
        return picker.choice(recent_pool)

    def save_snapshot(self, checkpoint_payload: dict, iteration: int, tag: Optional[str] = None) -> str:
        os.makedirs(self.pool_dir, exist_ok=True)
        fname = f"pool_{tag}.pt" if tag else f"pool_iter_{iteration:04d}.pt"
        out_path = os.path.join(self.pool_dir, fname)
        torch.save(checkpoint_payload, out_path)
        # Xóa cache nếu ghi đè cùng tên file
        self._cache.pop(out_path, None)
        return out_path

    def get_model_entry(self, ckpt_path: str) -> OpponentModelEntry:
        if ckpt_path in self._cache:
            self._cache.move_to_end(ckpt_path)
            return self._cache[ckpt_path]

        ckpt = torch.load(ckpt_path, map_location=self.device)
        obs_ver = infer_obs_version_from_checkpoint(ckpt)
        act_mode = infer_action_mode_from_checkpoint(ckpt)
        h_dim = infer_hidden_dim_from_checkpoint(ckpt, act_mode)
        f_stack = infer_frame_stack_from_checkpoint(ckpt, obs_ver)
        s_dim = get_feature_dim(obs_ver, frame_stack=f_stack)

        model = build_rl_model(act_mode, s_dim, h_dim).to(self.device)
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict)
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)

        entry = OpponentModelEntry(
            path=ckpt_path,
            model=model,
            obs_version=obs_ver,
            action_mode=act_mode,
            frame_stack=f_stack,
        )
        self._cache[ckpt_path] = entry
        while len(self._cache) > self.max_cache:
            self._cache.popitem(last=False)
        return entry


class TrainingHeatmapTracker:
    """
    Thu thập trực tiếp vị trí di chuyển & phát bắn thực tế (khi ammo giảm) ngay trong vòng rollout train_rl.py
    (0 tốn thêm tiến trình Godot, 0 làm chậm tốc độ train) và tự xuất báo cáo HTML5 Canvas định kỳ / cuối phiên.
    Hỗ trợ tách dữ liệu riêng theo từng bản đồ khi train đa bản đồ (--scenes all), vẽ đúng tường thật của từng map,
    xuất Dashboard tổng hợp + file từng map + lịch sử chỉ số JSON (summary_history.json) để phân tích sau khi train.
    """

    def __init__(
        self,
        out_dir: str,
        max_positions: int = 8000,
        max_bullets: int = 800,
        scenes: Optional[List[str]] = None,
        project_dir: Optional[str] = None,
    ):
        self.out_dir = out_dir
        self.max_positions = max(100, int(max_positions))
        self.max_bullets = max(50, int(max_bullets))
        self.project_dir = project_dir or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        self.scenes: List[str] = list(scenes) if scenes else ["Scenes/level.tscn"]
        self.multi_map: bool = len(self.scenes) > 1

        self.matches: int = 0
        self.p1_positions: deque = deque(maxlen=self.max_positions)
        self.p2_positions: deque = deque(maxlen=self.max_positions)
        self.p1_bullet_paths: deque = deque(maxlen=self.max_bullets)
        self.p2_bullet_paths: deque = deque(maxlen=self.max_bullets)

        from heatmap_viz import parse_walls_from_tscn
        self._map_order: List[str] = []
        self._map_walls: Dict[str, List[dict]] = {}
        self._map_buckets: Dict[str, dict] = {}
        per_map_pos = max(1000, self.max_positions // max(1, len(self.scenes))) if self.multi_map else self.max_positions
        per_map_bul = max(150, self.max_bullets // max(1, len(self.scenes))) if self.multi_map else self.max_bullets
        self._per_map_pos = per_map_pos
        self._per_map_bul = per_map_bul

        for sc in self.scenes:
            mname = os.path.splitext(os.path.basename(sc))[0]
            if mname in self._map_buckets:
                continue
            self._map_order.append(mname)
            sc_abs = sc if os.path.isabs(sc) else os.path.join(self.project_dir, sc)
            self._map_walls[mname] = parse_walls_from_tscn(sc_abs)
            self._map_buckets[mname] = {
                "scene": sc,
                "matches": 0,
                "p1_positions": deque(maxlen=per_map_pos),
                "p2_positions": deque(maxlen=per_map_pos),
                "p1_bullet_paths": deque(maxlen=per_map_bul),
                "p2_bullet_paths": deque(maxlen=per_map_bul),
            }
        self._history: List[dict] = []

    def _map_name_for_slot(self, slot: EnvSlot) -> str:
        if not self._map_order:
            return "level"
        env_idx = slot.godot_env_id if slot.godot_env_id >= 0 else max(0, slot.env_id)
        sc = self.scenes[env_idx % len(self.scenes)]
        return os.path.splitext(os.path.basename(sc))[0]

    def reset_window(self) -> None:
        self.matches = 0
        self.p1_positions.clear()
        self.p2_positions.clear()
        self.p1_bullet_paths.clear()
        self.p2_bullet_paths.clear()
        for b in self._map_buckets.values():
            b["matches"] = 0
            b["p1_positions"].clear()
            b["p2_positions"].clear()
            b["p1_bullet_paths"].clear()
            b["p2_bullet_paths"].clear()

    def record_step(self, slot: EnvSlot, state_dict: dict, done: bool) -> None:
        mname = self._map_name_for_slot(slot)
        bucket = self._map_buckets.get(mname)

        if done:
            slot.last_ammo = None
            if slot.player_id == 2:
                self.matches += 1
                if bucket is not None:
                    bucket["matches"] += 1
            return

        pos = state_dict.get("position")
        if not (isinstance(pos, (list, tuple)) and len(pos) >= 2):
            return
        px, py = float(pos[0]), float(pos[1])
        rot = float(state_dict.get("rotation", 0.0))
        pt = [round(px, 1), round(py, 1)]

        if slot.player_id == 1:
            self.p1_positions.append(pt)
            if bucket is not None:
                bucket["p1_positions"].append(pt)
        else:
            self.p2_positions.append(pt)
            if bucket is not None:
                bucket["p2_positions"].append(pt)

        ammo_raw = state_dict.get("ammo")
        if ammo_raw is not None:
            ammo = int(ammo_raw)
            if slot.last_ammo is not None and ammo < slot.last_ammo:
                from heatmap_viz import trace_bullet_path
                walls = self._map_walls.get(mname)
                path = trace_bullet_path(px, py, rot, max_bounces=2, walls=walls)
                if slot.player_id == 1:
                    self.p1_bullet_paths.append(path)
                    if bucket is not None:
                        bucket["p1_bullet_paths"].append(path)
                else:
                    self.p2_bullet_paths.append(path)
                    if bucket is not None:
                        bucket["p2_bullet_paths"].append(path)
            slot.last_ammo = ammo

    def has_data(self) -> bool:
        return bool(self.p1_positions or self.p2_positions)

    def _compute_bucket_stats(self, mname: str, b: dict) -> dict:
        pts = list(b["p2_positions"]) or list(b["p1_positions"])
        n = len(pts)
        if n > 0:
            center = round(sum(1 for x, y in pts if 360 <= x <= 920 and 160 <= y <= 560) / n * 100.0, 1)
            border = round(sum(1 for x, y in pts if x < 60 or x > 1220 or y < 60 or y > 660) / n * 100.0, 1)
            corner = round(sum(1 for x, y in pts if (x < 140 or x > 1140) and (y < 140 or y > 580)) / n * 100.0, 1)
        else:
            center = border = corner = 0.0
        return {
            "map": mname,
            "matches": b["matches"],
            "p1_samples": len(b["p1_positions"]),
            "p2_samples": len(b["p2_positions"]),
            "p1_shots": len(b["p1_bullet_paths"]),
            "p2_shots": len(b["p2_bullet_paths"]),
            "center_pct": center,
            "border_pct": border,
            "corner_pct": corner,
        }

    def export(
        self,
        iteration: int,
        source_label: str = "",
        reset_after: bool = True,
        write_snapshot: bool = True,
    ) -> Optional[str]:
        if not self.has_data():
            return None
        from heatmap_viz import generate_html_report, generate_multi_map_dashboard

        os.makedirs(self.out_dir, exist_ok=True)
        label = source_label or f"Train Iter {iteration:04d} ({self.matches} matches)"
        latest_path = os.path.join(self.out_dir, "heatmap_latest.html")

        if self.multi_map:
            reports: List[dict] = []
            per_map_stats: List[dict] = []
            for mname in self._map_order:
                b = self._map_buckets[mname]
                rep = {
                    "source": f"{mname} | {label}",
                    "map_name": mname,
                    "scene": b["scene"],
                    "walls": self._map_walls.get(mname, []),
                    "matches": b["matches"],
                    "p1_positions": list(b["p1_positions"]),
                    "p2_positions": list(b["p2_positions"]),
                    "p1_bullet_paths": list(b["p1_bullet_paths"]),
                    "p2_bullet_paths": list(b["p2_bullet_paths"]),
                }
                reports.append(rep)
                per_map_stats.append(self._compute_bucket_stats(mname, b))

            generate_multi_map_dashboard(reports, latest_path, quiet=True)
            out_path = latest_path
            if write_snapshot:
                iter_path = os.path.join(self.out_dir, f"heatmap_iter_{iteration:04d}.html")
                generate_multi_map_dashboard(reports, iter_path, quiet=False)
                out_path = iter_path
                # Xuất kèm file riêng từng map mới nhất trong <out_dir>/maps/
                maps_out = os.path.join(self.out_dir, "maps")
                os.makedirs(maps_out, exist_ok=True)
                for rep in reports:
                    if rep["p1_positions"] or rep["p2_positions"]:
                        generate_html_report(
                            rep,
                            os.path.join(maps_out, f"heatmap_{rep['map_name']}.html"),
                            quiet=True,
                        )
                self._history.append({
                    "iteration": iteration,
                    "label": label,
                    "total_matches": self.matches,
                    "maps": per_map_stats,
                })
                hist_path = os.path.join(self.out_dir, "summary_history.json")
                tmp_hist = f"{hist_path}.tmp.{os.getpid()}"
                with open(tmp_hist, "w", encoding="utf-8") as f:
                    json.dump(self._history, f, ensure_ascii=False, indent=2)
                os.replace(tmp_hist, hist_path)
        else:
            only_map = self._map_order[0] if self._map_order else "level"
            data = {
                "source": label,
                "map_name": only_map,
                "walls": self._map_walls.get(only_map, []),
                "matches": self.matches,
                "p1_positions": list(self.p1_positions),
                "p2_positions": list(self.p2_positions),
                "p1_bullet_paths": list(self.p1_bullet_paths),
                "p2_bullet_paths": list(self.p2_bullet_paths),
            }
            generate_html_report(data, latest_path, quiet=True)
            out_path = latest_path
            if write_snapshot:
                iter_path = os.path.join(self.out_dir, f"heatmap_iter_{iteration:04d}.html")
                generate_html_report(data, iter_path, quiet=False)
                out_path = iter_path

        if reset_after:
            self.reset_window()
        return out_path


def build_rl_model(action_mode: str, state_dim: int, hidden_dim: int) -> nn.Module:
    if action_mode == "discrete_sep":
        return SeparateDiscreteActorCriticTank(state_dim=state_dim, hidden_dim=hidden_dim)
    if action_mode == "discrete":
        return DiscreteActorCriticTank(state_dim=state_dim, hidden_dim=hidden_dim)
    return ActorCriticTank(state_dim=state_dim, hidden_dim=hidden_dim)


def parse_curriculum_thresholds(raw: str) -> Tuple[float, float, float]:
    parts = [p.strip() for p in (raw or "").split(",") if p.strip()]
    if len(parts) != 3:
        raise ValueError(
            f"--curriculum_thresholds phải gồm đúng 3 số cách nhau bằng dấu phẩy (vd: '12.0,15.0,18.0'), nhận được: '{raw}'"
        )
    return (float(parts[0]), float(parts[1]), float(parts[2]))


def parse_args(argv: Optional[List[str]] = None):
    parser = argparse.ArgumentParser(description="Huấn luyện Tank Arena AI bằng Multi-Env PPO (Nấc 0 -> Nấc 3)")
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
        "--action_mode",
        type=str,
        default="discrete_sep",
        choices=["discrete_sep", "discrete", "continuous"],
        help="Chế độ hành động: discrete_sep (tách riêng Actor/Critic 256x256 - khuyên dùng), discrete (shared 128), continuous (Gaussian cũ)",
    )
    parser.add_argument("--hidden_dim", type=int, default=None, help="Số neuron lớp ẩn (mặc định: 256 cho discrete_sep, 128 cho mode cũ)")
    parser.add_argument(
        "--obs_version",
        type=str,
        default=None,
        choices=["v1", "v2", "v3"],
        help="Phiên bản vector trạng thái: v2 (30 chiều, mặc định), v3 (Frame Stacking 30*K chiều - Nấc 3), v1 (23 chiều cũ)",
    )
    parser.add_argument(
        "--frame_stack",
        type=int,
        default=DEFAULT_FRAME_STACK,
        help="Số khung quan sát xếp chồng khi dùng --obs_version v3 (mặc định: 3 -> 90 chiều)",
    )
    parser.add_argument(
        "--mask_shoot_without_los",
        action="store_true",
        help="Khóa hành động bắn chuẩn PPO khi khuất tường (has_los == 0, áp dụng cho v2/v3)",
    )
    parser.add_argument(
        "--reward_profile",
        type=str,
        default=None,
        choices=["LEGACY_V1", "SHAPED_V2", "SHAPED_V3", "SHAPED_V4", "SHAPED_V5", "SHAPED_V6", "SHAPED_V7", "SHAPED_V8", "SHAPED_V9", "SHAPED_V10", "SHAPED_V11", "SHAPED_V12", "SHAPED_V13", "SHAPED_V14", "SHAPED_V15"],
        help="Chọn Reward Profile truyền sang Godot (Nấc 0: SHAPED_V6, Nấc 1: SHAPED_V7, Self-Play: SHAPED_V8/V9/V10, 3-Ring: SHAPED_V11..V15)",
    )
    parser.add_argument("--num_envs", type=int, default=None, help="Số môi trường Godot song song (mặc định: theo profile khi bật --launch_godot, hoặc 1 nếu mở tay)")
    parser.add_argument("--launch_godot", action="store_true", help="Tự động khởi chạy N tiến trình Godot --headless song song để tối đa tốc độ train")
    parser.add_argument("--watch_one", action="store_true", help="Khi dùng --launch_godot: mở 1 cửa sổ hiển thị để xem trực tiếp + (N-1) tiến trình chạy ngầm")
    parser.add_argument("--watch_envs", type=int, default=0, help="Số cửa sổ Godot hiển thị trực tiếp cạnh nhau khi dùng --launch_godot (ví dụ: --watch_envs 2)")
    parser.add_argument("--godot_bin", type=str, default=None, help="Đường dẫn file thực thi Godot (mặc định tự tìm trên macOS/Windows/Linux)")
    parser.add_argument("--time_scale", type=float, default=None, help="Hệ số tua nhanh gửi cho các tiến trình Godot tự khởi chạy (mặc định theo profile)")
    parser.add_argument("--max_round_time", type=float, default=None, help="Giới hạn thời gian tối đa 1 ván (giây) gửi cho Godot")
    parser.add_argument("--dynamic_timeout", action="store_true", help="Bật timeout động theo khoảng cách BFS lúc spawn (Nấc 3 / đa bản đồ)")
    parser.add_argument("--general_spawn", action="store_true", help="Bật random spawn tổng quát từ _walkable_cells của PathDistanceGrid (Nấc 3)")
    parser.add_argument(
        "--scenes",
        type=str,
        default=None,
        help="Danh sách scene bản đồ để train song song: 'all' (level.tscn + mọi Scenes/Maps/*.tscn) hoặc danh sách cách nhau bằng dấu phẩy (vd: 'level,map_cross,map_pillars')",
    )
    parser.add_argument("--port", type=int, default=PORT, help="Cổng TCP lắng nghe Godot (mặc định: 11000)")
    parser.add_argument("--iterations", type=int, default=200, help="Tổng số vòng cập nhật chính sách (iterations)")
    parser.add_argument("--rollout_steps", type=int, default=None, help="Tổng số bước thu thập cho mỗi vòng PPO (mặc định theo profile)")
    parser.add_argument("--ppo_epochs", type=int, default=None, help="Số lượt tối ưu hóa mini-batch cho mỗi đợt rollout (mặc định theo profile)")
    parser.add_argument("--batch_size", type=int, default=None, help="Kích thước mini-batch khi cập nhật PPO (mặc định theo profile)")
    parser.add_argument("--lr", type=float, default=None, help="Learning Rate ban đầu (mặc định theo profile)")
    parser.add_argument("--lr_final", type=float, default=5e-5, help="Learning Rate cuối khi bật Annealing")
    parser.add_argument("--entropy_start", type=float, default=None, help="Hệ số Entropy ban đầu (mặc định: 0.025 khi train mới, 0.008 khi --resume)")
    parser.add_argument("--entropy_end", type=float, default=0.004, help="Hệ số Entropy cuối để hành động dứt khoát")
    parser.add_argument("--target_kl", type=float, default=0.02, help="Ngưỡng KL Early Stopping (0 để tắt)")
    parser.add_argument("--no_anneal", action="store_true", help="Tắt giảm dần Learning Rate & Entropy")
    parser.add_argument("--gamma", type=float, default=0.993, help="Hệ số chiết khấu phần thưởng (Discount Factor, mặc định: 0.993)")
    parser.add_argument("--gae_lambda", type=float, default=0.95, help="Hệ số GAE lambda")
    parser.add_argument("--clip_eps", type=float, default=0.2, help="Hệ số cắt PPO Clipping epsilon")
    # Curriculum (Nấc 0 & Nấc 1)
    parser.add_argument("--auto_curriculum", action="store_true", help="Tự động nâng độ khó Player 1 khi điểm trung bình vượt ngưỡng")
    parser.add_argument("--start_stage", type=int, default=None, choices=[0, 1, 2, 3], help="Ép bắt đầu từ Curriculum Stage cụ thể (0..3)")
    parser.add_argument("--curriculum_thresholds", type=str, default="12.0,15.0,18.0", help="Ngưỡng điểm TB lên Stage 1,2,3 (mặc định: 12.0,15.0,18.0; gợi ý Nấc 1: 6.0,10.0,14.0)")
    parser.add_argument("--curriculum_min_wr", type=float, default=0.60, help="Tỷ lệ thắng tối thiểu (0..1) để được lên Stage tiếp theo trong Auto-Curriculum (mặc định: 0.60)")
    # Self-Play & Opponent Pool (Nấc 2 & Nấc 3)
    parser.add_argument("--self_play", action="store_true", help="Bật chế độ Self-Play: cả Player 1 (từ pool) và Player 2 (learner) chạy qua TCP")
    parser.add_argument("--pool_dir", type=str, default="checkpoints/pool", help="Thư mục lưu & nạp checkpoint đối thủ cho Self-Play")
    parser.add_argument("--pool_save_interval", type=int, default=50, help="Lưu 1 snapshot vào pool mỗi N vòng (mặc định: 50)")
    parser.add_argument("--pool_max_timeout", type=float, default=0.15, help="Ngưỡng tỉ lệ hết giờ tối đa (0..1) để cho phép lưu snapshot vào Pool (mặc định: 0.15)")
    parser.add_argument("--pool_min_wr", type=float, default=0.35, help="Ngưỡng Win-Rate tối thiểu (0..1) để cho phép lưu snapshot vào Pool (mặc định: 0.35)")
    parser.add_argument("--self_play_recent_prob", type=float, default=0.8, help="Xác suất chọn đối thủ gần nhất trong pool (mặc định: 0.8)")
    parser.add_argument("--self_play_swap_episodes", type=int, default=1, help="Đổi đối thủ cho mỗi env sau bao nhiêu ván (mặc định: 1)")
    # Checkpoint & Metrics
    parser.add_argument("--save_path", type=str, default="checkpoints/best_rl_model.pt", help="File lưu checkpoint tốt nhất")
    parser.add_argument("--save_latest_interval", type=int, default=25, help="Lưu bản *_latest.pt định kỳ mỗi N vòng (mặc định: 25)")
    parser.add_argument("--export_dir", type=str, default="../Models", help="Nơi lưu model cho Godot")
    parser.add_argument("--resume", type=str, default=None, help="Đường dẫn checkpoint để tiếp tục huấn luyện")
    parser.add_argument("--reset_optimizer", action="store_true", help="Đặt lại Adam optimizer khi chuyển sang Nấc / Reward Profile mới")
    parser.add_argument("--metrics_path", type=str, default=None, help="File JSON lưu báo cáo chỉ số cuối phiên train")
    # Auto Heatmap Export
    parser.add_argument("--heatmap_dir", type=str, default="heatmaps", help="Thư mục tự động xuất heatmap HTML trong/sau khi train (để rỗng '' để tắt)")
    parser.add_argument("--heatmap_interval", type=int, default=50, help="Tự xuất heatmap_iter_XXXX.html mỗi N vòng (0 = chỉ xuất cuối phiên, -1 = tắt)")
    parser.add_argument("--heatmap_live_interval", type=int, default=5, help="Cập nhật heatmap_latest.html mỗi N vòng để bấm Refresh trình duyệt xem ngay (mặc định: 5)")
    return parser.parse_args(argv)


def find_godot_binary(explicit_path: Optional[str] = None) -> Optional[str]:
    candidates = []
    if explicit_path:
        candidates.append(explicit_path)
    env_bin = os.environ.get("GODOT_BIN")
    if env_bin:
        candidates.append(env_bin)

    for cmd in ("godot", "godot4", "godot-mono"):
        found = shutil.which(cmd)
        if found:
            candidates.append(found)

    candidates.extend([
        "/Applications/Godot.app/Contents/MacOS/Godot",
        "/Applications/Godot_mono.app/Contents/MacOS/Godot",
        os.path.expanduser("~/Applications/Godot.app/Contents/MacOS/Godot"),
    ])

    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


def resolve_training_scenes(scenes_arg: Optional[str], project_dir: str) -> List[str]:
    """
    Phân giải danh sách file scene bản đồ cho Multi-Env Godot:
    - None / '' / 'default': ['Scenes/level.tscn']
    - 'all': ['Scenes/level.tscn'] + toàn bộ 'Scenes/Maps/*.tscn' sắp xếp theo tên
    - Danh sách cách nhau bằng dấu phẩy: hỗ trợ đường dẫn đầy đủ hoặc tên ngắn (vd: 'map_cross').
    """
    raw = (scenes_arg or "").strip()
    if not raw or raw.lower() == "default":
        return ["Scenes/level.tscn"]

    if raw.lower() == "all":
        result = ["Scenes/level.tscn"]
        maps_dir = os.path.join(project_dir, "Scenes", "Maps")
        if os.path.isdir(maps_dir):
            for fname in sorted(os.listdir(maps_dir)):
                if fname.endswith(".tscn"):
                    result.append(f"Scenes/Maps/{fname}")
        return result

    resolved: List[str] = []
    for token in raw.split(","):
        item = token.strip()
        if not item:
            continue
        candidates = [item]
        if not item.endswith(".tscn"):
            candidates.extend([
                f"{item}.tscn",
                f"Scenes/{item}.tscn",
                f"Scenes/Maps/{item}.tscn",
            ])
        else:
            if "/" not in item:
                candidates.extend([f"Scenes/{item}", f"Scenes/Maps/{item}"])
        matched = None
        for cand in candidates:
            full = os.path.join(project_dir, cand)
            if os.path.isfile(full):
                matched = cand.replace("\\", "/")
                break
        if matched is None:
            raise FileNotFoundError(
                f"Không tìm thấy scene bản đồ '{item}' trong dự án '{project_dir}'."
            )
        if matched not in resolved:
            resolved.append(matched)

    return resolved or ["Scenes/level.tscn"]


def launch_godot_workers(
    godot_bin: str,
    project_dir: str,
    num_envs: int,
    port: int,
    time_scale: float,
    watch_envs: int = 0,
    reward_profile: Optional[str] = None,
    self_play: bool = False,
    max_round_time: Optional[float] = None,
    dynamic_timeout: bool = False,
    general_spawn: bool = False,
    scenes: Optional[List[str]] = None,
) -> List[subprocess.Popen]:
    procs: List[subprocess.Popen] = []
    scene_list = list(scenes) if scenes else ["Scenes/level.tscn"]
    base_seed = int(time.time()) % 100000
    for idx in range(num_envs):
        scene_path = scene_list[idx % len(scene_list)]
        cmd = [godot_bin]
        is_visible = idx < watch_envs
        if not is_visible:
            cmd.append("--headless")
        elif watch_envs >= 2:
            col = idx % 2
            row = idx // 2
            pos_x = 40 + col * 660
            pos_y = 80 + row * 400
            cmd.extend(["--resolution", "640x360", "--position", f"{pos_x},{pos_y}"])
        cmd.extend([
            "--path",
            project_dir,
            scene_path,
            "--",
            f"--port={port}",
            f"--env-id={idx}",
            f"--time-scale={time_scale:.1f}",
            f"--seed={base_seed + idx * 997}",
        ])
        if reward_profile:
            cmd.append(f"--reward-profile={reward_profile}")
        if self_play:
            cmd.append("--self-play")
        if max_round_time is not None:
            cmd.append(f"--max-round-time={max_round_time:.1f}")
        if dynamic_timeout:
            cmd.append("--dynamic-timeout")
        if general_spawn:
            cmd.append("--general-spawn")
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        procs.append(proc)
    return procs


def stop_godot_workers(procs: List[subprocess.Popen]) -> None:
    for proc in procs:
        if proc.poll() is None:
            proc.terminate()
    deadline = time.time() + 3.0
    for proc in procs:
        if proc.poll() is None:
            remaining = max(0.0, deadline - time.time())
            try:
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                proc.kill()


def compute_gae(rewards, values, dones, next_value, gamma, gae_lambda):
    """
    Tính toán Generalized Advantage Estimation (GAE) và Discounted Returns cho 1 quỹ đạo môi trường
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


def compute_multi_env_gae(
    slots: List[EnvSlot],
    model: nn.Module,
    device: torch.device,
    obs_version: str,
    gamma: float,
    gae_lambda: float,
    frame_stack: int = DEFAULT_FRAME_STACK,
):
    """
    Tính GAE độc lập cho từng môi trường song song (tránh rò rỉ value giữa các env khác nhau),
    rồi gộp lại thành 1 batch thống nhất cho pha cập nhật PPO.
    """
    all_states: List[torch.Tensor] = []
    all_actions: List[torch.Tensor] = []
    all_old_log_probs: List[torch.Tensor] = []
    all_returns: List[float] = []
    all_advantages: List[float] = []

    active_slots = [s for s in slots if len(s.states) > 0]
    if not active_slots:
        return None

    last_feats = []
    for s in active_slots:
        if s.last_obs_np is not None:
            last_feats.append(s.last_obs_np)
        elif obs_version == "v3":
            base = extract_features(s.last_state_dict, obs_version="v3")
            if s.frame_stacker is not None:
                last_feats.append(s.frame_stacker.peek(base))
            else:
                last_feats.append(np.concatenate([base] * frame_stack, axis=0).astype(np.float32))
        else:
            last_feats.append(extract_features(s.last_state_dict, obs_version=obs_version))

    last_batch = torch.from_numpy(np.stack(last_feats, axis=0)).to(device)
    with torch.no_grad():
        _, _, last_vals = model.get_action(last_batch, deterministic=True)
    last_vals_list = last_vals.cpu().tolist()

    for slot, next_val in zip(active_slots, last_vals_list):
        raw_values = [float(v.cpu().item()) for v in slot.values]
        advs, rets = compute_gae(
            slot.rewards, raw_values, slot.dones, float(next_val), gamma, gae_lambda
        )
        all_states.extend(slot.states)
        all_actions.extend(slot.actions)
        all_old_log_probs.extend(slot.log_probs)
        all_returns.extend(rets)
        all_advantages.extend(advs)

    b_states = torch.stack(all_states).to(device)
    b_actions = torch.stack(all_actions).to(device)
    b_old_log_probs = torch.stack(all_old_log_probs).to(device)
    b_returns = torch.tensor(all_returns, dtype=torch.float32, device=device)
    b_advantages = torch.tensor(all_advantages, dtype=torch.float32, device=device)
    if b_advantages.numel() > 1:
        b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std(unbiased=False) + 1e-8)

    return b_states, b_actions, b_old_log_probs, b_returns, b_advantages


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

    if isinstance(state_dict, dict):
        for key in ("actor_backbone.0.weight", "shared_net.0.weight"):
            if key in state_dict:
                in_dim = int(state_dict[key].shape[1])
                if in_dim > FEATURE_DIM_V2 and in_dim % FEATURE_DIM_V2 == 0:
                    return "v3"
                if in_dim == FEATURE_DIM_V2:
                    return "v2"
                if in_dim == FEATURE_DIM_V1:
                    return "v1"
    return "v1"


def infer_frame_stack_from_checkpoint(ckpt, obs_version: Optional[str] = None) -> int:
    ver = obs_version or infer_obs_version_from_checkpoint(ckpt)
    if ver != "v3":
        return 1
    if isinstance(ckpt, dict):
        if "frame_stack" in ckpt:
            return max(1, int(ckpt["frame_stack"]))
        state_dict = ckpt.get("model_state_dict", ckpt)
    else:
        state_dict = ckpt

    if isinstance(state_dict, dict):
        for key in ("actor_backbone.0.weight", "shared_net.0.weight"):
            if key in state_dict:
                in_dim = int(state_dict[key].shape[1])
                if in_dim >= FEATURE_DIM_V2 and in_dim % FEATURE_DIM_V2 == 0:
                    return in_dim // FEATURE_DIM_V2
    return DEFAULT_FRAME_STACK


def infer_action_mode_from_checkpoint(ckpt) -> str:
    if isinstance(ckpt, dict):
        if "action_mode" in ckpt:
            return str(ckpt["action_mode"])
        state_dict = ckpt.get("model_state_dict", ckpt)
    else:
        state_dict = ckpt

    if isinstance(state_dict, dict):
        if "actor_backbone.0.weight" in state_dict:
            return "discrete_sep"
        if "actor_move_logits.0.weight" in state_dict:
            return "discrete"
    return "continuous"


def infer_hidden_dim_from_checkpoint(ckpt, action_mode: str) -> int:
    if isinstance(ckpt, dict):
        if "hidden_dim" in ckpt:
            return int(ckpt["hidden_dim"])
        state_dict = ckpt.get("model_state_dict", ckpt)
    else:
        state_dict = ckpt

    if isinstance(state_dict, dict):
        for key in ("actor_backbone.0.weight", "shared_net.0.weight"):
            if key in state_dict:
                return int(state_dict[key].shape[0])
    return 256 if action_mode == "discrete_sep" else 128


def extract_shoot_mask(states: torch.Tensor, obs_version: str, enabled: bool) -> Optional[torch.Tensor]:
    if not enabled or obs_version not in ("v2", "v3"):
        return None
    if states.shape[1] < FEATURE_DIM_V2:
        return None
    los_idx = states.shape[1] - FEATURE_DIM_V2 + V2_HAS_LOS_INDEX
    return (states[:, los_idx] >= 0.5).float()


def decode_action_row_for_godot(action_row: torch.Tensor, action_mode: str) -> tuple[float, float, bool]:
    if action_mode in ("discrete", "discrete_sep"):
        move_idx = int(round(action_row[0].cpu().item()))
        move_x, move_y = decode_discrete_move(move_idx)
        shoot = bool(action_row[1].cpu().item() >= 0.5)
        return move_x, move_y, shoot

    move_x = float(np.clip(action_row[0].cpu().item(), -1.0, 1.0))
    move_y = float(np.clip(action_row[1].cpu().item(), -1.0, 1.0))
    shoot = bool(action_row[2].cpu().item() >= 0.5)
    return move_x, move_y, shoot


def decode_action_for_godot(combined_action: torch.Tensor, action_mode: str) -> tuple[float, float, bool]:
    row = combined_action[0] if combined_action.ndim == 2 else combined_action
    return decode_action_row_for_godot(row, action_mode)


def next_curriculum_stage(
    current_stage: int,
    mean_reward: float,
    num_episodes: int,
    iters_in_stage: int,
    thresholds: Tuple[float, float, float] = (12.0, 15.0, 18.0),
    win_rate: Optional[float] = None,
    min_win_rate: float = 0.60,
    min_episodes: int = 15,
) -> int:
    if num_episodes < min_episodes or iters_in_stage < 10:
        return current_stage
    if win_rate is not None and win_rate < min_win_rate:
        return current_stage
    t1, t2, t3 = thresholds
    if current_stage == 0 and mean_reward >= t1:
        return 1
    if current_stage == 1 and mean_reward >= t2:
        return 2
    if current_stage == 2 and mean_reward >= t3:
        return 3
    return current_stage


def should_save_pool_snapshot(
    timeout_rate: float,
    win_rate: float,
    num_episodes: int,
    max_timeout_rate: float = 0.15,
    min_win_rate: float = 0.35,
    min_episodes: int = 10,
) -> bool:
    """
    Cổng kiểm duyệt chất lượng Opponent Pool (chống lây nhiễm bot trốn góc / câu giờ):
    Chỉ cho phép lưu snapshot vào pool khi đủ mẫu ván, tỉ lệ Timeout <= max_timeout_rate
    và Win-Rate >= min_win_rate.
    """
    if num_episodes < min_episodes:
        return False
    if timeout_rate > max_timeout_rate:
        return False
    if win_rate < min_win_rate:
        return False
    return True


def infer_round_outcome(packet: dict, episode_reward: float) -> str:
    explicit = str(packet.get("round_result", "")).strip().lower()
    if explicit in ("win", "loss", "timeout"):
        return explicit
    state_dict = packet.get("state", {})
    hp = state_dict.get("health", None)
    if hp is not None and int(hp) <= 0:
        return "loss"
    if episode_reward >= 8.0:
        return "win"
    return "timeout"


def derive_latest_checkpoint_path(save_path: str) -> str:
    root, ext = os.path.splitext(save_path)
    return f"{root}_latest{ext or '.pt'}"


def build_checkpoint_payload(
    iteration: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    mean_reward: float,
    win_rate: float,
    profile_name: str,
    device_type: str,
    obs_version: str,
    frame_stack: int,
    action_mode: str,
    state_dim: int,
    curriculum_stage: int,
    reward_profile: Optional[str],
    self_play: bool,
) -> dict:
    return {
        "iteration": iteration,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "mean_reward": mean_reward,
        "win_rate": win_rate,
        "profile": profile_name,
        "device": device_type,
        "obs_version": obs_version,
        "frame_stack": frame_stack if obs_version == "v3" else 1,
        "action_mode": action_mode,
        "state_dim": state_dim,
        "hidden_dim": model.hidden_dim,
        "curriculum_stage": curriculum_stage,
        "reward_profile": reward_profile or "SHAPED_V6",
        "self_play": self_play,
    }


def write_metrics_report(metrics_path: Optional[str], payload: dict) -> None:
    if not metrics_path:
        return
    parent = os.path.dirname(metrics_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def main(argv: Optional[List[str]] = None):
    args = parse_args(argv)
    curriculum_thresholds = parse_curriculum_thresholds(args.curriculum_thresholds)

    print("=" * 78)
    print("      HUẤN LUYỆN TANK ARENA BẰNG MULTI-ENV PPO (NẤC 0 -> NẤC 3)      ")
    print("=" * 78)

    # 1. Nhận diện thiết bị & cấu hình profile phần cứng
    profile = resolve_training_profile(args.profile, args.device)
    configure_device_runtime(profile)
    device = profile.device

    rollout_steps = args.rollout_steps if args.rollout_steps is not None else profile.rl_rollout_steps
    ppo_epochs = args.ppo_epochs if args.ppo_epochs is not None else profile.rl_ppo_epochs
    batch_size = args.batch_size if args.batch_size is not None else profile.rl_batch_size
    lr_start = args.lr if args.lr is not None else profile.rl_lr
    time_scale = args.time_scale if args.time_scale is not None else profile.godot_time_scale
    if args.num_envs is not None:
        target_num_envs = max(1, int(args.num_envs))
    else:
        target_num_envs = profile.rl_num_envs if args.launch_godot else 1

    explicit_obs_version = args.obs_version
    obs_version = explicit_obs_version or "v2"
    frame_stack = max(1, int(args.frame_stack)) if obs_version == "v3" else 1
    action_mode = args.action_mode
    loaded_ckpt = None
    warm_start_v2_to_v3 = False

    if args.resume:
        if os.path.exists(args.resume):
            print(f"[*] Đang đọc checkpoint resume từ: {args.resume}")
            loaded_ckpt = torch.load(args.resume, map_location=device)
            ckpt_obs = infer_obs_version_from_checkpoint(loaded_ckpt)
            ckpt_mode = infer_action_mode_from_checkpoint(loaded_ckpt)
            ckpt_stack = infer_frame_stack_from_checkpoint(loaded_ckpt, ckpt_obs)

            if explicit_obs_version == "v3" and ckpt_obs == "v2":
                warm_start_v2_to_v3 = True
                obs_version = "v3"
                frame_stack = max(2, int(args.frame_stack))
                print(
                    f"[+] Warm-Start Nấc 3: Sẽ mở rộng trọng số từ v2 (30 chiều) -> "
                    f"v3 ({FEATURE_DIM_V2 * frame_stack} chiều, frame_stack={frame_stack}) bảo toàn hành vi!"
                )
            elif ckpt_obs != obs_version:
                print(
                    f"[!] Checkpoint dùng obs_version='{ckpt_obs}' (khác '{obs_version}'). "
                    f"Tự động chuyển sang '{ckpt_obs}' để tương thích."
                )
                obs_version = ckpt_obs
                frame_stack = ckpt_stack

            if ckpt_mode != action_mode:
                print(
                    f"[!] Checkpoint dùng action_mode='{ckpt_mode}' (khác '{action_mode}'). "
                    f"Tự động chuyển sang '{ckpt_mode}' để tương thích."
                )
                action_mode = ckpt_mode
        else:
            print(f"[!] Cảnh báo: Không tìm thấy file resume '{args.resume}', bắt đầu train mới.")

    if args.mask_shoot_without_los and obs_version not in ("v2", "v3"):
        print("[!] Cảnh báo: '--mask_shoot_without_los' yêu cầu obs_version=v2/v3 (có has_los). Tạm bỏ qua mask.")

    state_dim = get_feature_dim(obs_version, frame_stack=frame_stack)
    if loaded_ckpt is not None:
        hidden_dim = infer_hidden_dim_from_checkpoint(loaded_ckpt, action_mode)
    elif args.hidden_dim is not None:
        hidden_dim = int(args.hidden_dim)
    else:
        hidden_dim = 256 if action_mode == "discrete_sep" else 128

    print_runtime_summary(profile, mode="rl")
    print(
        f"[+] Kiến trúc: action_mode={action_mode} (hidden={hidden_dim}) | "
        f"obs={obs_version} ({state_dim} chiều, stack={frame_stack}) | "
        f"mask_shoot_no_los={args.mask_shoot_without_los and obs_version in ('v2', 'v3')} | "
        f"reward_profile={args.reward_profile or 'Default(SHAPED_V6)'}"
    )
    watch_envs = max(int(args.watch_envs), 1 if args.watch_one else 0)
    watch_envs = min(watch_envs, target_num_envs)
    expected_sockets = target_num_envs * 2 if args.self_play else target_num_envs
    print(
        f"[+] Multi-Env: target_envs={target_num_envs} (sockets={expected_sockets}) | "
        f"launch_godot={args.launch_godot} (time_scale={time_scale:.1f}x, watch_envs={watch_envs}) | "
        f"self_play={args.self_play} | dynamic_timeout={args.dynamic_timeout} | general_spawn={args.general_spawn}"
    )
    entropy_start = (
        float(args.entropy_start)
        if args.entropy_start is not None
        else (0.008 if loaded_ckpt is not None else 0.025)
    )
    print(
        f"[+] PPO: iterations={args.iterations} | rollout_steps={rollout_steps} | "
        f"ppo_epochs={ppo_epochs} | batch_size={batch_size} | target_kl={args.target_kl} | "
        f"lr={lr_start}->{args.lr_final if not args.no_anneal else lr_start} | "
        f"entropy={entropy_start}->{args.entropy_end if not args.no_anneal else entropy_start}"
    )
    if args.auto_curriculum and not args.self_play:
        print(
            f"[+] Auto-Curriculum: ON | start_stage={args.start_stage} | "
            f"thresholds={curriculum_thresholds}"
        )

    # 2. Khởi tạo Model Actor-Critic
    model = build_rl_model(action_mode, state_dim, hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr_start, eps=1e-5)

    start_iteration = 1
    best_mean_reward = -float("inf")
    best_win_rate = -1.0
    curriculum_stage = 0
    iters_in_stage = 0

    if loaded_ckpt is not None:
        if isinstance(loaded_ckpt, dict) and "model_state_dict" in loaded_ckpt:
            ckpt_sd = loaded_ckpt["model_state_dict"]
            if warm_start_v2_to_v3:
                ckpt_sd = expand_v2_state_dict_to_v3(ckpt_sd, frame_stack=frame_stack)
                model.load_state_dict(ckpt_sd)
            else:
                model.load_state_dict(ckpt_sd)
                if not args.reset_optimizer and "optimizer_state_dict" in loaded_ckpt:
                    try:
                        optimizer.load_state_dict(loaded_ckpt["optimizer_state_dict"])
                    except Exception as e:
                        print(f"[!] Bỏ qua optimizer_state_dict do khác cấu hình: {e}")

            start_iteration = int(loaded_ckpt.get("iteration", 0)) + 1
            curriculum_stage = int(loaded_ckpt.get("curriculum_stage", 0))
            # Khi đổi Reward Profile hoặc bật Self-Play / Warm-Start, không giữ mốc best_mean_reward cũ
            same_regime = (
                not warm_start_v2_to_v3
                and not args.reset_optimizer
                and not args.self_play
                and (args.reward_profile is None or loaded_ckpt.get("reward_profile", "SHAPED_V6") == args.reward_profile)
            )
            if same_regime:
                best_mean_reward = float(loaded_ckpt.get("mean_reward", -float("inf")))
            print(
                f"[+] Đã nạp checkpoint: tiếp tục từ iteration {start_iteration}, "
                f"prev_reward={float(loaded_ckpt.get('mean_reward', 0.0)):+.2f}, stage={curriculum_stage}"
            )
        else:
            ckpt_sd = expand_v2_state_dict_to_v3(loaded_ckpt, frame_stack=frame_stack) if warm_start_v2_to_v3 else loaded_ckpt
            model.load_state_dict(ckpt_sd)
            print("[+] Đã nạp trọng số model (không có optimizer state).")

    if args.start_stage is not None:
        curriculum_stage = int(args.start_stage)
        best_mean_reward = -float("inf")
        print(f"[+] Ép khởi đầu ở Curriculum Stage {curriculum_stage}.")

    best_saved_stage = curriculum_stage
    latest_save_path = derive_latest_checkpoint_path(args.save_path)

    save_dir = os.path.dirname(args.save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    if args.export_dir:
        os.makedirs(args.export_dir, exist_ok=True)

    pool_mgr: Optional[OpponentPoolManager] = None
    if args.self_play:
        pool_mgr = OpponentPoolManager(args.pool_dir, device=device)
        existing_pool = pool_mgr.list_checkpoints()
        if not existing_pool:
            seed_payload = build_checkpoint_payload(
                iteration=max(0, start_iteration - 1),
                model=model,
                optimizer=optimizer,
                mean_reward=0.0,
                win_rate=0.5,
                profile_name=profile.name,
                device_type=device.type,
                obs_version=obs_version,
                frame_stack=frame_stack,
                action_mode=action_mode,
                state_dim=state_dim,
                curriculum_stage=curriculum_stage,
                reward_profile=args.reward_profile,
                self_play=True,
            )
            seeded = pool_mgr.save_snapshot(seed_payload, max(0, start_iteration - 1), tag=f"iter_{max(0, start_iteration - 1):04d}")
            print(f"[+] Self-Play Pool trống -> đã tạo snapshot khởi đầu: {seeded}")
        else:
            print(f"[+] Self-Play Opponent Pool ({args.pool_dir}): tìm thấy {len(existing_pool)} đối thủ.")

    # 3. Mở Non-blocking Multi-Client TCP Server
    sel = selectors.DefaultSelector()
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((HOST, args.port))
    server.listen(max(16, expected_sockets * 2))
    server.setblocking(False)
    sel.register(server, selectors.EVENT_READ, data=None)

    godot_procs: List[subprocess.Popen] = []
    env_slots: Dict[socket.socket, EnvSlot] = {}
    next_env_id = 0

    def accept_new_client() -> None:
        nonlocal next_env_id
        try:
            conn, addr = server.accept()
            conn.setblocking(False)
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            slot = EnvSlot(env_id=next_env_id, conn=conn, addr=addr)
            if pool_mgr is not None:
                slot.opponent_path = pool_mgr.sample_checkpoint_path(recent_prob=args.self_play_recent_prob)
            next_env_id += 1
            env_slots[conn] = slot
            sel.register(conn, selectors.EVENT_READ, data=slot)
            print(f"[+] Socket #{slot.env_id} kết nối thành công từ {addr} (Tổng đang hoạt động: {len(env_slots)})")
        except BlockingIOError:
            pass

    def close_slot(slot: EnvSlot) -> None:
        try:
            sel.unregister(slot.conn)
        except Exception:
            pass
        try:
            slot.conn.close()
        except Exception:
            pass
        env_slots.pop(slot.conn, None)
        print(f"[-] Socket #{slot.env_id} (P{slot.player_id}) đã ngắt kết nối (Còn lại: {len(env_slots)})")

    def broadcast_pause(paused: bool) -> None:
        payload = (json.dumps({"pause": bool(paused)}) + "\n").encode("utf-8")
        for slot in list(env_slots.values()):
            try:
                slot.conn.sendall(payload)
            except OSError:
                close_slot(slot)

    run_start_wall = time.perf_counter()
    final_iteration = start_iteration - 1
    total_env_steps = 0
    total_episodes = 0
    recent_episode_rewards: deque[float] = deque(maxlen=50)
    recent_outcomes: deque[str] = deque(maxlen=50)
    project_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    scene_list = resolve_training_scenes(args.scenes, project_dir)
    heatmap_tracker: Optional[TrainingHeatmapTracker] = None
    last_heatmap_path: Optional[str] = None
    if args.heatmap_dir and args.heatmap_interval >= 0:
        heatmap_tracker = TrainingHeatmapTracker(
            out_dir=args.heatmap_dir,
            scenes=scene_list,
            project_dir=project_dir,
        )
        print(
            f"[+] Auto-Heatmap: ON (dir={args.heatmap_dir}, maps={len(scene_list)}, interval="
            f"{args.heatmap_interval if args.heatmap_interval > 0 else 'end-only'})"
        )

    try:
        if args.launch_godot:
            godot_bin = find_godot_binary(args.godot_bin)
            if not godot_bin:
                print("[!] Lỗi: Không tìm thấy file thực thi Godot. Hãy truyền '--godot_bin /duong/dan/godot'.")
                return
            print(
                f"\n[*] Đang tự động khởi chạy {target_num_envs} tiến trình Godot từ: {godot_bin}\n"
                f"    Bản đồ ({len(scene_list)}): {', '.join(scene_list)}"
            )
            godot_procs = launch_godot_workers(
                godot_bin=godot_bin,
                project_dir=project_dir,
                num_envs=target_num_envs,
                port=args.port,
                time_scale=time_scale,
                watch_envs=watch_envs,
                reward_profile=args.reward_profile,
                self_play=args.self_play,
                max_round_time=args.max_round_time,
                dynamic_timeout=args.dynamic_timeout,
                general_spawn=args.general_spawn,
                scenes=scene_list,
            )

        print(f"[*] Đang lắng nghe tại {HOST}:{args.port} (chờ {expected_sockets} kết nối Godot)...")
        wait_deadline = time.time() + (25.0 if args.launch_godot else 3600.0)
        while len(env_slots) < expected_sockets:
            events = sel.select(timeout=0.1)
            for key, _ in events:
                if key.data is None:
                    accept_new_client()
            if len(env_slots) > 0 and time.time() >= wait_deadline:
                print(f"[!] Hết thời gian chờ đủ {expected_sockets} socket, bắt đầu train với {len(env_slots)} kết nối.")
                break

        print(f"[+] Bắt đầu huấn luyện Multi-Env PPO với {len(env_slots)} kết nối!\n")

        end_iteration = start_iteration + args.iterations - 1
        for run_idx, iteration in enumerate(range(start_iteration, end_iteration + 1)):
            final_iteration = iteration
            if args.no_anneal:
                current_lr = lr_start
                current_entropy_coef = entropy_start
            else:
                current_lr = compute_linear_schedule(run_idx, args.iterations, lr_start, args.lr_final)
                current_entropy_coef = compute_linear_schedule(
                    run_idx, args.iterations, entropy_start, args.entropy_end
                )
            for param_group in optimizer.param_groups:
                param_group["lr"] = current_lr

            # --- MULTI-ENV ROLLOUT PHASE (BATCHED INFERENCE) ---
            model.eval()
            for slot in env_slots.values():
                slot.clear_rollout()

            iter_start_time = time.perf_counter()
            step_in_rollout = 0

            while step_in_rollout < rollout_steps:
                if not env_slots:
                    print("\n[-] Toàn bộ môi trường Godot đã ngắt kết nối. Dừng huấn luyện.")
                    return

                events = sel.select(timeout=0.05)
                learner_items = []   # (slot, obs_np, reward, done, packet)
                opponent_items = []  # (slot, done, state_dict)

                for key, _ in events:
                    if key.data is None:
                        accept_new_client()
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
                        slot.player_id = int(state_dict.get("player_id", slot.player_id))
                        if "env_id" in packet:
                            slot.godot_env_id = int(packet["env_id"])
                        if heatmap_tracker is not None:
                            heatmap_tracker.record_step(slot, state_dict, done)

                        if args.self_play and slot.player_id == 1:
                            opponent_items.append((slot, done, state_dict))
                        else:
                            current_x = slot.build_obs(state_dict, obs_version=obs_version, frame_stack=frame_stack)
                            learner_items.append((slot, current_x, reward, done, packet))

                # 3a. Xử lý batch cho các đối thủ Player 1 (Self-Play Opponent Pool - no_grad)
                if opponent_items and pool_mgr is not None:
                    grouped_opp: Dict[Optional[str], list] = {}
                    for slot, done, state_dict in opponent_items:
                        if slot.conn not in env_slots:
                            continue
                        if slot.opponent_path is None:
                            slot.opponent_path = pool_mgr.sample_checkpoint_path(recent_prob=args.self_play_recent_prob)
                        grouped_opp.setdefault(slot.opponent_path, []).append((slot, done, state_dict))

                    for opp_path, items in grouped_opp.items():
                        if opp_path is not None:
                            entry = pool_mgr.get_model_entry(opp_path)
                            opp_model = entry.model
                            opp_obs_ver = entry.obs_version
                            opp_mode = entry.action_mode
                            opp_stack = entry.frame_stack
                        else:
                            opp_model = model
                            opp_obs_ver = obs_version
                            opp_mode = action_mode
                            opp_stack = frame_stack

                        opp_obs_list = [
                            slot.build_opponent_obs(sd, opp_obs_ver, opp_stack)
                            for slot, _done, sd in items
                        ]
                        opp_batch = torch.from_numpy(np.stack(opp_obs_list, axis=0)).to(device)
                        with torch.no_grad():
                            opp_actions, _, _ = opp_model.get_action(opp_batch, deterministic=False)

                        for idx, (slot, done, _sd) in enumerate(items):
                            if slot.conn not in env_slots:
                                continue
                            if done:
                                resp = {"move_x": 0.0, "move_y": 0.0, "shoot": False}
                            else:
                                mx, my, sh = decode_action_row_for_godot(opp_actions[idx], opp_mode)
                                resp = {"move_x": round(mx, 2), "move_y": round(my, 2), "shoot": sh}
                            try:
                                slot.conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
                            except OSError:
                                close_slot(slot)
                                continue

                            if done:
                                slot.reset_frame_stackers()
                                slot.opponent_episodes += 1
                                if slot.opponent_episodes >= max(1, args.self_play_swap_episodes):
                                    slot.opponent_episodes = 0
                                    slot.opponent_path = pool_mgr.sample_checkpoint_path(
                                        recent_prob=args.self_play_recent_prob
                                    )

                if not learner_items:
                    continue

                # 3b. Gom tất cả state của Learner (Player 2) thành 1 batch để suy luận trên GPU/MPS/CPU
                batch_np = np.stack([item[1] for item in learner_items], axis=0)
                batch_states = torch.from_numpy(batch_np).to(device)
                batch_shoot_mask = extract_shoot_mask(
                    batch_states, obs_version, args.mask_shoot_without_los
                )

                with torch.no_grad():
                    batch_actions, batch_log_probs, batch_values = model.get_action(
                        batch_states, deterministic=False, shoot_mask=batch_shoot_mask
                    )

                for idx, (slot, cur_obs_np, reward, done, packet) in enumerate(learner_items):
                    if slot.conn not in env_slots:
                        continue

                    state_dict = packet.get("state", {})
                    cur_state_t = batch_states[idx]
                    cur_action_t = batch_actions[idx]
                    cur_lp_t = batch_log_probs[idx]
                    cur_val_t = batch_values[idx]
                    slot.last_state_dict = state_dict
                    slot.last_obs_np = cur_obs_np

                    if slot.prev_state_tensor is not None:
                        slot.states.append(slot.prev_state_tensor)
                        slot.actions.append(slot.prev_action_tensor)
                        slot.rewards.append(reward)
                        slot.log_probs.append(slot.prev_log_prob)
                        slot.values.append(slot.prev_value)
                        slot.dones.append(done)

                        slot.episode_reward += reward
                        total_env_steps += 1
                        step_in_rollout += 1

                        if done:
                            total_episodes += 1
                            recent_episode_rewards.append(slot.episode_reward)
                            recent_outcomes.append(infer_round_outcome(packet, slot.episode_reward))
                            slot.episode_reward = 0.0

                    if done:
                        action_response = {"move_x": 0.0, "move_y": 0.0, "shoot": False}
                    else:
                        move_x, move_y, shoot = decode_action_row_for_godot(cur_action_t, action_mode)
                        action_response = {
                            "move_x": round(move_x, 2),
                            "move_y": round(move_y, 2),
                            "shoot": shoot,
                        }
                    if (args.auto_curriculum or args.start_stage is not None) and not args.self_play:
                        action_response["curriculum_stage"] = curriculum_stage
                    try:
                        slot.conn.sendall((json.dumps(action_response) + "\n").encode("utf-8"))
                    except OSError:
                        close_slot(slot)
                        continue

                    if done:
                        slot.prev_state_tensor = None
                        slot.prev_action_tensor = None
                        slot.prev_log_prob = None
                        slot.prev_value = None
                        slot.reset_frame_stackers()
                    else:
                        slot.prev_state_tensor = cur_state_t
                        slot.prev_action_tensor = cur_action_t
                        slot.prev_log_prob = cur_lp_t
                        slot.prev_value = cur_val_t

            rollout_dt = max(1e-3, time.perf_counter() - iter_start_time)
            steps_per_sec = step_in_rollout / rollout_dt

            # Tạm đóng băng toàn bộ tiến trình Godot trong lúc tính GAE & cập nhật PPO
            # (tránh xe chạy mù đâm góc tường và bị đếm timeout oan khi time_scale=16x)
            broadcast_pause(True)
            try:
                # --- TÍNH GAE ĐỘC LẬP CHO TỪNG ENV (CHỈ CÁC SLOT CỦA LEARNER) ---
                learner_slots = [s for s in env_slots.values() if not (args.self_play and s.player_id == 1)]
                packed = compute_multi_env_gae(
                    learner_slots, model, device, obs_version, args.gamma, args.gae_lambda, frame_stack=frame_stack
                )
                if packed is None:
                    continue
                b_states, b_actions, b_old_log_probs, b_returns, b_advantages = packed

                # --- PPO UPDATE PHASE ---
                model.train()
                dataset_size = b_states.size(0)
                total_p_loss = 0.0
                total_v_loss = 0.0
                total_kl = 0.0
                num_updates = 0
                early_stopped_kl = False

                for _ in range(ppo_epochs):
                    perm = torch.randperm(dataset_size, device=device)
                    epoch_kl_sum = 0.0
                    epoch_batches = 0
                    for start in range(0, dataset_size, batch_size):
                        batch_idx = perm[start : start + batch_size]

                        mb_states = b_states[batch_idx]
                        mb_actions = b_actions[batch_idx]
                        mb_old_log_probs = b_old_log_probs[batch_idx]
                        mb_returns = b_returns[batch_idx]
                        mb_advantages = b_advantages[batch_idx]
                        mb_shoot_mask = extract_shoot_mask(
                            mb_states, obs_version, args.mask_shoot_without_los
                        )

                        new_log_probs, new_values, entropy = model.evaluate_actions(
                            mb_states, mb_actions, shoot_mask=mb_shoot_mask
                        )

                        log_ratio = new_log_probs - mb_old_log_probs
                        ratios = torch.exp(log_ratio)
                        with torch.no_grad():
                            approx_kl = ((ratios - 1.0) - log_ratio).mean().item()

                        surr1 = ratios * mb_advantages
                        surr2 = torch.clamp(ratios, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * mb_advantages
                        policy_loss = -torch.min(surr1, surr2).mean()

                        value_loss = F.smooth_l1_loss(new_values, mb_returns)
                        entropy_loss = -current_entropy_coef * entropy.mean()
                        total_loss = policy_loss + 0.5 * value_loss + entropy_loss

                        optimizer.zero_grad()
                        total_loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                        optimizer.step()

                        total_p_loss += policy_loss.item()
                        total_v_loss += value_loss.item()
                        total_kl += approx_kl
                        epoch_kl_sum += approx_kl
                        epoch_batches += 1
                        num_updates += 1

                    if args.target_kl > 0.0 and epoch_batches > 0 and (epoch_kl_sum / epoch_batches) > args.target_kl:
                        early_stopped_kl = True
                        break
            finally:
                broadcast_pause(False)

            avg_p_loss = total_p_loss / max(1, num_updates)
            avg_v_loss = total_v_loss / max(1, num_updates)
            avg_kl = total_kl / max(1, num_updates)

            mean_reward_50 = float(np.mean(recent_episode_rewards)) if recent_episode_rewards else 0.0
            n_out = len(recent_outcomes)
            win_rate_50 = (sum(1 for o in recent_outcomes if o == "win") / n_out) if n_out > 0 else 0.0
            loss_rate_50 = (sum(1 for o in recent_outcomes if o == "loss") / n_out) if n_out > 0 else 0.0
            timeout_rate_50 = (sum(1 for o in recent_outcomes if o == "timeout") / n_out) if n_out > 0 else 0.0

            iters_in_stage += 1
            stage_note = ""
            if args.auto_curriculum and not args.self_play:
                new_stage = next_curriculum_stage(
                    curriculum_stage,
                    mean_reward_50,
                    len(recent_episode_rewards),
                    iters_in_stage,
                    thresholds=curriculum_thresholds,
                    win_rate=win_rate_50,
                    min_win_rate=args.curriculum_min_wr,
                    min_episodes=25,
                )
                if new_stage != curriculum_stage:
                    curriculum_stage = new_stage
                    iters_in_stage = 0
                    stage_note = f" [↑ Stage {curriculum_stage}]"

            ckpt_payload = build_checkpoint_payload(
                iteration=iteration,
                model=model,
                optimizer=optimizer,
                mean_reward=mean_reward_50,
                win_rate=win_rate_50,
                profile_name=profile.name,
                device_type=device.type,
                obs_version=obs_version,
                frame_stack=frame_stack,
                action_mode=action_mode,
                state_dim=state_dim,
                curriculum_stage=curriculum_stage,
                reward_profile=args.reward_profile,
                self_play=args.self_play,
            )

            status = ""
            enough_eps = len(recent_episode_rewards) >= 5
            should_save_best = False
            if enough_eps:
                if args.self_play:
                    if win_rate_50 > best_win_rate + 1e-4 or (
                        abs(win_rate_50 - best_win_rate) <= 1e-4 and mean_reward_50 > best_mean_reward
                    ):
                        best_win_rate = win_rate_50
                        best_mean_reward = mean_reward_50
                        should_save_best = True
                else:
                    if curriculum_stage > best_saved_stage and iters_in_stage >= 3:
                        best_saved_stage = curriculum_stage
                        best_mean_reward = mean_reward_50
                        should_save_best = True
                    elif curriculum_stage == best_saved_stage and mean_reward_50 > best_mean_reward:
                        best_mean_reward = mean_reward_50
                        should_save_best = True

            if should_save_best:
                torch.save(ckpt_payload, args.save_path)
                if args.export_dir:
                    torch.save(model.state_dict(), os.path.join(args.export_dir, "tank_rl_model.pt"))
                status = "★ Lưu tốt nhất!"

            # Lưu bản _latest.pt định kỳ và ở vòng cuối
            if (args.save_latest_interval > 0 and (run_idx + 1) % args.save_latest_interval == 0) or iteration == end_iteration:
                torch.save(ckpt_payload, latest_save_path)
                if not os.path.exists(args.save_path):
                    torch.save(ckpt_payload, args.save_path)

            # Self-Play: lưu snapshot định kỳ vào checkpoints/pool/ (có cổng kiểm duyệt chống đầu độc Pool)
            pool_note = ""
            if pool_mgr is not None and args.pool_save_interval > 0 and (run_idx + 1) % args.pool_save_interval == 0:
                if should_save_pool_snapshot(
                    timeout_rate=timeout_rate_50,
                    win_rate=win_rate_50,
                    num_episodes=n_out,
                    max_timeout_rate=args.pool_max_timeout,
                    min_win_rate=args.pool_min_wr,
                ):
                    saved_pool_path = pool_mgr.save_snapshot(ckpt_payload, iteration)
                    pool_note = f" [Pool:{os.path.basename(saved_pool_path)}]"
                else:
                    pool_note = f" [Pool:SKIP TO={timeout_rate_50 * 100:.0f}% WR={win_rate_50 * 100:.0f}%]"

            # Auto-Heatmap: cập nhật heatmap_latest.html liên tục mỗi live_interval vòng,
            # và lưu mốc heatmap_iter_XXXX.html mỗi heatmap_interval vòng (hoặc vòng cuối)
            hm_note = ""
            if heatmap_tracker is not None and heatmap_tracker.has_data():
                is_snapshot_due = (
                    (args.heatmap_interval > 0 and (run_idx + 1) % args.heatmap_interval == 0)
                    or iteration == end_iteration
                )
                is_live_due = (
                    args.heatmap_live_interval > 0 and (run_idx + 1) % args.heatmap_live_interval == 0
                )
                if is_snapshot_due or is_live_due:
                    hm_label = (
                        f"Iter {iteration:04d} | {args.reward_profile or 'SHAPED_V6'} | "
                        f"{obs_version} | WR:{win_rate_50 * 100:.0f}% TO:{timeout_rate_50 * 100:.0f}% | R:{mean_reward_50:+.2f}"
                    )
                    exported_hm = heatmap_tracker.export(
                        iteration,
                        source_label=hm_label,
                        reset_after=is_snapshot_due,
                        write_snapshot=is_snapshot_due,
                    )
                    if exported_hm:
                        last_heatmap_path = exported_hm
                        if is_snapshot_due:
                            hm_note = f" [HM:{os.path.basename(exported_hm)}]"

            kl_tag = "*" if early_stopped_kl else ""
            print(
                f"[Iter {iteration:03d}/{end_iteration}] Envs:{len(learner_slots):02d} ({steps_per_sec:5.0f} st/s) | "
                f"Steps:{total_env_steps:06d} | Ván:{total_episodes:03d} | Điểm TB:{mean_reward_50:+6.2f} | "
                f"WR:{win_rate_50 * 100:4.0f}% TO:{timeout_rate_50 * 100:3.0f}% | P:{avg_p_loss:+.4f} | V:{avg_v_loss:.3f} | "
                f"KL:{avg_kl:.4f}{kl_tag} {status}{stage_note}{pool_note}{hm_note}"
            )

        elapsed_sec = round(time.perf_counter() - run_start_wall, 1)
        final_mean_r = float(np.mean(recent_episode_rewards)) if recent_episode_rewards else 0.0
        n_out = len(recent_outcomes)
        final_wr = (sum(1 for o in recent_outcomes if o == "win") / n_out) if n_out > 0 else 0.0
        final_lr_rate = (sum(1 for o in recent_outcomes if o == "loss") / n_out) if n_out > 0 else 0.0
        final_to_rate = (sum(1 for o in recent_outcomes if o == "timeout") / n_out) if n_out > 0 else 0.0

        write_metrics_report(
            args.metrics_path,
            {
                "final_iteration": final_iteration,
                "iterations_completed": max(0, final_iteration - start_iteration + 1),
                "total_env_steps": total_env_steps,
                "total_episodes": total_episodes,
                "best_mean_reward": round(best_mean_reward, 3) if best_mean_reward > -1e8 else round(final_mean_r, 3),
                "final_mean_reward": round(final_mean_r, 3),
                "win_rate": round(final_wr, 4),
                "loss_rate": round(final_lr_rate, 4),
                "timeout_rate": round(final_to_rate, 4),
                "curriculum_stage": curriculum_stage,
                "obs_version": obs_version,
                "frame_stack": frame_stack,
                "action_mode": action_mode,
                "reward_profile": args.reward_profile or "SHAPED_V6",
                "self_play": args.self_play,
                "save_path": os.path.abspath(args.save_path),
                "latest_path": os.path.abspath(latest_save_path),
                "heatmap_path": os.path.abspath(last_heatmap_path) if last_heatmap_path else None,
                "elapsed_sec": elapsed_sec,
            },
        )

        print("\n[+] Hoàn tất huấn luyện Multi-Env PPO!")
        print(f"[+] Mô hình tốt nhất đã lưu tại: {args.save_path}")
        print(f"[+] Mô hình vòng cuối đã lưu tại: {latest_save_path}")
        if last_heatmap_path:
            print(f"[+] Heatmap mới nhất đã lưu tại: {os.path.join(args.heatmap_dir, 'heatmap_latest.html')}")

    except KeyboardInterrupt:
        print("\n[*] Nhận Ctrl+C — đang dừng sạch các tiến trình Godot và đóng server...")
        if heatmap_tracker is not None and heatmap_tracker.has_data() and final_iteration >= start_iteration:
            hm_path = heatmap_tracker.export(
                final_iteration,
                source_label=f"Interrupted at Iter {final_iteration:04d} ({args.reward_profile or 'SHAPED_V6'})",
                reset_after=True,
            )
            if hm_path:
                print(f"[+] Đã kịp xuất Heatmap tại vòng {final_iteration}: {hm_path}")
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
            print(f"[+] Đã đóng sạch {len(godot_procs)} tiến trình Godot con.")


if __name__ == "__main__":
    main()
