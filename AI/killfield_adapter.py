"""
AI/killfield_adapter.py
Bộ chuyển đổi (Adapter) giữa không gian quan sát/hành động của Godot (tank-arena)
và không gian quan sát/hành động của Killfield (OBS_DIM=1290, MOVEMENT_ACTIONS=129, FIRE_ACTIONS=2).
"""

import math
import sys
from pathlib import Path
import numpy as np
import torch

# Thêm thư mục killfield/training vào sys.path để import trực tiếp ppo_models
KILLFIELD_TRAINING_DIR = Path(__file__).resolve().parent.parent / "killfield" / "training"
if str(KILLFIELD_TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(KILLFIELD_TRAINING_DIR))

from ppo_models import (
    OBS_DIM,
    MAP_DIM,
    SELF_OFFSET,
    OPPONENT_OFFSET,
    BULLET_OFFSET,
    BULLET_SLOTS,
    BULLET_DIM,
    MOVEMENT_ACTIONS,
    make_actor_critic,
)


def godot_state_to_killfield_obs(
    state_dict: dict,
    arena_w: float = 1280.0,
    arena_h: float = 720.0,
) -> np.ndarray:
    """
    Chuyển đổi dictionary `state` nhận từ Godot sang vector quan sát 1290 chiều của Killfield.
    """
    obs = np.zeros(OBS_DIM, dtype=np.float32)

    pos = state_dict.get("position", [arena_w * 0.5, arena_h * 0.5])
    px = float(pos[0]) / max(1.0, arena_w)
    py = float(pos[1]) / max(1.0, arena_h)
    rot = float(state_dict.get("rotation", 0.0))

    hp = float(state_dict.get("health", 3)) / max(1.0, float(state_dict.get("max_health", 3)))
    ammo = float(state_dict.get("ammo", 5)) / max(1.0, float(state_dict.get("max_ammo", 5)))
    cooldown = min(1.0, float(state_dict.get("ammo_cooldown", 0.0)) / 2.0)

    # 1. Self state (bắt đầu từ SELF_OFFSET = 1081)
    obs[SELF_OFFSET + 0] = px * 2.0 - 1.0
    obs[SELF_OFFSET + 1] = py * 2.0 - 1.0
    obs[SELF_OFFSET + 2] = math.cos(rot)
    obs[SELF_OFFSET + 3] = math.sin(rot)
    obs[SELF_OFFSET + 4] = hp
    obs[SELF_OFFSET + 5] = ammo
    obs[SELF_OFFSET + 6] = cooldown

    # 2. Opponent state (bắt đầu từ OPPONENT_OFFSET = 1090)
    radar = state_dict.get("radar", {})
    enemy = radar.get("nearest_enemy", {})
    if enemy.get("found", False):
        e_dist = float(enemy.get("distance_normalized", 1.0))
        e_rel_angle = float(enemy.get("relative_angle_rad", 0.0))
        e_world_angle = rot + e_rel_angle
        obs[OPPONENT_OFFSET + 0] = 1.0
        obs[OPPONENT_OFFSET + 1] = e_dist
        obs[OPPONENT_OFFSET + 2] = math.cos(e_world_angle)
        obs[OPPONENT_OFFSET + 3] = math.sin(e_world_angle)
        obs[OPPONENT_OFFSET + 4] = 1.0 if radar.get("has_los_to_enemy", False) else 0.0

    # 3. Bullet slots (tối đa BULLET_SLOTS = 10, mỗi slot BULLET_DIM = 6)
    bullet = radar.get("nearest_bullet", {})
    if bullet.get("found", False):
        b_dist = float(bullet.get("distance_normalized", 1.0))
        b_rel_angle = float(bullet.get("relative_angle_rad", 0.0))
        b_world_angle = rot + b_rel_angle
        obs[BULLET_OFFSET + 0] = 1.0
        obs[BULLET_OFFSET + 1] = b_dist
        obs[BULLET_OFFSET + 2] = math.cos(b_world_angle)
        obs[BULLET_OFFSET + 3] = math.sin(b_world_angle)

    return obs


def killfield_action_to_godot(
    move_idx: int,
    fire_idx: int,
    player_rot: float,
    tank_controls: bool = True,
) -> dict:
    """
    Chuyển đổi hành động của Killfield (move_idx: 0..128, fire_idx: 0..1)
    sang lệnh điều khiển (move_x, move_y, shoot) của Godot tank-arena.
    """
    shoot = bool(fire_idx == 1)

    # Index 128 (MOVEMENT_ACTIONS - 1) là đứng yên
    if move_idx >= MOVEMENT_ACTIONS - 1 or move_idx < 0:
        return {"move_x": 0.0, "move_y": 0.0, "shoot": shoot}

    # 128 hướng đều nhau quanh vòng tròn [0, 2*PI)
    target_angle = float(move_idx) * (2.0 * math.pi / float(MOVEMENT_ACTIONS - 1))

    if not tank_controls:
        # Chế độ 8 hướng tự do
        return {
            "move_x": round(math.cos(target_angle), 3),
            "move_y": round(math.sin(target_angle), 3),
            "shoot": shoot,
        }

    # Chế độ tank_controls = true:
    # x: -1 (xoay trái), +1 (xoay phải), 0 (giữ góc)
    # y: -1 (tiến tới)
    angle_diff = (target_angle - player_rot + math.pi) % (2.0 * math.pi) - math.pi
    if abs(angle_diff) < 0.12:
        turn_x = 0.0
    elif angle_diff > 0:
        turn_x = 1.0
    else:
        turn_x = -1.0

    # Nếu góc lệch nhỏ hơn 90 độ thì vừa xoay vừa tiến, ngược lại xoay tại chỗ cho nhanh
    move_y = -1.0 if abs(angle_diff) < (math.pi * 0.5) else 0.0

    return {
        "move_x": turn_x,
        "move_y": move_y,
        "shoot": shoot,
    }


def load_killfield_model(
    checkpoint_path: str = "../killfield/outputs/ppo_paint_v1_directional128/nomem/s11/final.pt",
    model_type: str = "nomem",
):
    """Nạp model PPO đã train của Killfield từ file checkpoint .pt."""
    model = make_actor_critic(model_type)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model" in ckpt:
        model.load_state_dict(ckpt["model"])
    elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)
    model.eval()
    return model
