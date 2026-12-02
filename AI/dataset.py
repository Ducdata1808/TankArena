"""
AI/dataset.py
Đọc và tiền xử lý các file dữ liệu .json từ thư mục Recordings/ để nạp vào PyTorch DataLoader.
Hỗ trợ 2 phiên bản không gian quan sát:
- v1 (23 chiều, giữ tương thích ngược hoàn toàn với model cũ)
- v2 (30 chiều, đồng bộ 100% trong hệ tọa độ World-space + has_los + vận tốc đạn)
"""

import os
import glob
import json
import math
from collections import deque
from typing import Optional
import numpy as np
import torch
from torch.utils.data import Dataset

FEATURE_DIM = 23  # v1 mặc định: 16 ray + 2 enemy + 2 bullet + 3 tank status (giữ tương thích ngược)
FEATURE_DIM_V1 = 23
FEATURE_DIM_V2 = 30  # v2: 16 world wall rays + 6 self + 5 enemy (có has_los) + 3 bullet (có approaching_speed)
DEFAULT_FRAME_STACK = 3
FEATURE_DIM_V3 = FEATURE_DIM_V2 * DEFAULT_FRAME_STACK  # v3: 3 khung v2 liên tiếp = 90 chiều


def get_feature_dim(obs_version: str = "v1", frame_stack: int = DEFAULT_FRAME_STACK) -> int:
    ver = (obs_version or "v1").strip().lower()
    if ver == "v3":
        return FEATURE_DIM_V2 * max(1, int(frame_stack))
    if ver == "v2":
        return FEATURE_DIM_V2
    if ver == "v1":
        return FEATURE_DIM_V1
    raise ValueError(f"obs_version không hợp lệ: '{obs_version}'. Chỉ hỗ trợ: v1, v2, v3.")


class FrameStacker:
    """
    Bộ đệm xếp chồng K khung quan sát v2 liên tiếp (Nấc 3 - v3) giúp AI đọc vận tốc địch & quỹ đạo đạn nảy.
    Khi mới bắt đầu ván (sau reset), khung đầu tiên được nhân bản K lần theo chuẩn Atari/Gymnasium.
    """

    def __init__(self, frame_stack: int = DEFAULT_FRAME_STACK, base_dim: int = FEATURE_DIM_V2):
        self.frame_stack = max(1, int(frame_stack))
        self.base_dim = int(base_dim)
        self._frames: deque[np.ndarray] = deque(maxlen=self.frame_stack)

    def reset(self) -> None:
        self._frames.clear()

    def push(self, frame: np.ndarray) -> np.ndarray:
        arr = np.asarray(frame, dtype=np.float32).reshape(self.base_dim)
        if not self._frames:
            for _ in range(self.frame_stack):
                self._frames.append(arr.copy())
        else:
            self._frames.append(arr.copy())
        return np.concatenate(list(self._frames), axis=0).astype(np.float32, copy=False)

    def peek(self, next_frame: Optional[np.ndarray] = None) -> np.ndarray:
        if next_frame is None:
            if not self._frames:
                return np.zeros(self.base_dim * self.frame_stack, dtype=np.float32)
            return np.concatenate(list(self._frames), axis=0).astype(np.float32, copy=False)

        arr = np.asarray(next_frame, dtype=np.float32).reshape(self.base_dim)
        if not self._frames:
            return np.concatenate([arr] * self.frame_stack, axis=0).astype(np.float32, copy=False)
        frames = list(self._frames)[1:] + [arr]
        return np.concatenate(frames, axis=0).astype(np.float32, copy=False)


def extract_features_from_state(state: dict) -> np.ndarray:
    """
    Trích xuất vector số thực v1 (shape: 23) từ dictionary trạng thái của xe tăng:
    - 16 phần tử: 8 tia radar (mỗi tia gồm: khoảng cách chuẩn hóa, loại vật cản chuẩn hóa)
    - 2 phần tử: khoảng cách và góc lệch tương đối tới kẻ địch gần nhất
    - 2 phần tử: khoảng cách và góc lệch tương đối tới viên đạn gần nhất
    - 3 phần tử: tỉ lệ máu (hp/max_hp), tỉ lệ đạn (ammo/max_ammo), tỉ lệ cooldown hồi đạn
    """
    radar = state.get("radar", {})
    flat_features = radar.get("flat_features", [])

    # Nếu có sẵn flat_features (20 giá trị)
    if len(flat_features) == 20:
        base_features = list(flat_features)
    else:
        # Tự trích xuất dự phòng nếu chưa có flat_features
        base_features = []
        rays = radar.get("rays", [])
        for i in range(8):
            if i < len(rays):
                r = rays[i]
                base_features.append(float(r.get("distance_normalized", 1.0)))
                base_features.append(float(r.get("hit_type_id", 0)) / 3.0)
            else:
                base_features.extend([1.0, 0.0])

        enemy = radar.get("nearest_enemy", {})
        base_features.append(float(enemy.get("distance_normalized", 1.0)))
        base_features.append(float(enemy.get("relative_angle_rad", 0.0)) / np.pi)

        bullet = radar.get("nearest_bullet", {})
        base_features.append(float(bullet.get("distance_normalized", 1.0)))
        base_features.append(float(bullet.get("relative_angle_rad", 0.0)) / np.pi)

    # 3 thông số trạng thái nội tại của xe
    hp = float(state.get("health", 3)) / max(1.0, float(state.get("max_health", 3)))
    ammo = float(state.get("ammo", 5)) / max(1.0, float(state.get("max_ammo", 5)))
    cooldown = min(1.0, float(state.get("ammo_cooldown", 0.0)) / 2.0)

    base_features.extend([hp, ammo, cooldown])

    arr = np.array(base_features, dtype=np.float32)
    if len(arr) != FEATURE_DIM_V1:
        padded = np.zeros(FEATURE_DIM_V1, dtype=np.float32)
        n = min(len(arr), FEATURE_DIM_V1)
        padded[:n] = arr[:n]
        return padded
    return arr


def extract_features_v2_from_state(state: dict) -> np.ndarray:
    """
    Trích xuất vector số thực v2 (shape: 30) đồng bộ hoàn toàn trong hệ tọa độ World-space:
    - 16 phần tử: 16 tia quét tường cố định theo World-space (0°, 22.5°, ..., 337.5°)
    - 6 phần tử: pos_x/1280, pos_y/720, cos(rot), sin(rot), hp/max_hp, ammo/max_ammo
    - 5 phần tử: (enemy_x - my_x)/1280, (enemy_y - my_y)/720, dist/1280, has_los, aim_alignment
    - 3 phần tử: (bullet_x - my_x)/600, (bullet_y - my_y)/600, approaching_speed
    """
    radar = state.get("radar", {})
    flat_v2 = radar.get("flat_features_v2", [])
    if isinstance(flat_v2, list) and len(flat_v2) == FEATURE_DIM_V2:
        return np.array(flat_v2, dtype=np.float32)

    # Dự phòng nếu gói tin cũ chưa gửi flat_features_v2
    feats = [1.0] * 16  # 16 tia tường mặc định thoáng

    pos = state.get("position", [640.0, 360.0])
    px = float(pos[0]) if isinstance(pos, (list, tuple)) and len(pos) >= 2 else 640.0
    py = float(pos[1]) if isinstance(pos, (list, tuple)) and len(pos) >= 2 else 360.0
    rot = float(state.get("rotation", 0.0))
    hp = float(state.get("health", 3)) / max(1.0, float(state.get("max_health", 3)))
    ammo = float(state.get("ammo", 5)) / max(1.0, float(state.get("max_ammo", 5)))
    feats.extend([
        float(np.clip(px / 1280.0, 0.0, 1.0)),
        float(np.clip(py / 720.0, 0.0, 1.0)),
        math.cos(rot),
        math.sin(rot),
        float(np.clip(hp, 0.0, 1.0)),
        float(np.clip(ammo, 0.0, 1.0)),
    ])

    enemy = radar.get("nearest_enemy", {})
    e_dist_norm = float(enemy.get("distance_normalized", 1.0))
    e_rel_angle = float(enemy.get("relative_angle_rad", 0.0))
    e_world_angle = rot + e_rel_angle
    e_dist_px = e_dist_norm * 1000.0
    if enemy.get("found", False):
        feats.extend([
            float(np.clip((math.cos(e_world_angle) * e_dist_px) / 1280.0, -1.0, 1.0)),
            float(np.clip((math.sin(e_world_angle) * e_dist_px) / 720.0, -1.0, 1.0)),
            float(np.clip(e_dist_px / 1280.0, 0.0, 1.0)),
            1.0 if enemy.get("has_los", False) else 0.0,
            math.cos(e_rel_angle),
        ])
    else:
        feats.extend([0.0, 0.0, 1.0, 0.0, 0.0])

    bullet = radar.get("nearest_bullet", {})
    if bullet.get("found", False):
        b_dist_px = float(bullet.get("distance_normalized", 1.0)) * 600.0
        b_world_angle = rot + float(bullet.get("relative_angle_rad", 0.0))
        feats.extend([
            float(np.clip((math.cos(b_world_angle) * b_dist_px) / 600.0, -1.0, 1.0)),
            float(np.clip((math.sin(b_world_angle) * b_dist_px) / 600.0, -1.0, 1.0)),
            0.0,
        ])
    else:
        feats.extend([0.0, 0.0, 0.0])

    return np.array(feats[:FEATURE_DIM_V2], dtype=np.float32)


def extract_features(state: dict, obs_version: str = "v1") -> np.ndarray:
    ver = (obs_version or "v1").strip().lower()
    if ver in ("v2", "v3"):
        return extract_features_v2_from_state(state)
    if ver == "v1":
        return extract_features_from_state(state)
    raise ValueError(f"obs_version không hợp lệ: '{obs_version}'. Chỉ hỗ trợ: v1, v2, v3.")


class TankTrajectoryDataset(Dataset):
    """
    Dataset nạp toàn bộ các bước (states -> actions) từ tất cả file .json trong thư mục Recordings/
    """

    def __init__(self, data_dir: str = "../Recordings", obs_version: str = "v1"):
        self.samples = []
        self.obs_version = obs_version

        # Tìm tất cả file .json trong thư mục được chỉ định
        json_pattern = os.path.join(data_dir, "*.json")
        json_files = glob.glob(json_pattern)

        if not json_files:
            # Thử tìm tương đối từ thư mục hiện tại
            json_pattern = os.path.join("Recordings", "*.json")
            json_files = glob.glob(json_pattern)

        print(f"[*] Tìm thấy {len(json_files)} file trajectory: {json_files}")

        total_steps = 0
        for fpath in json_files:
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    steps = json.load(f)
                    if isinstance(steps, list):
                        for item in steps:
                            state = item.get("state", {})
                            action = item.get("action", {})

                            x = extract_features(state, obs_version=obs_version)

                            move_x = float(action.get("move_x", 0.0))
                            move_y = float(action.get("move_y", 0.0))
                            shoot = 1.0 if action.get("shoot", False) else 0.0

                            self.samples.append({
                                "state": x,
                                "move": np.array([move_x, move_y], dtype=np.float32),
                                "shoot": np.array([shoot], dtype=np.float32),
                            })
                            total_steps += 1
            except Exception as e:
                print(f"[!] Lỗi khi đọc file {fpath}: {e}")

        print(f"[+] Đã nạp thành công tổng cộng {total_steps} bước (samples) để huấn luyện.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        return (
            torch.from_numpy(s["state"]),
            torch.from_numpy(s["move"]),
            torch.from_numpy(s["shoot"]),
        )
