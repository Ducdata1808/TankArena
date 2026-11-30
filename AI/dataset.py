"""
AI/dataset.py
Đọc và tiền xử lý các file dữ liệu .json từ thư mục Recordings/ để nạp vào PyTorch DataLoader.
"""

import os
import glob
import json
import numpy as np
import torch
from torch.utils.data import Dataset

FEATURE_DIM = 23  # 16 ray features + 2 enemy + 2 bullet + 3 tank status (hp, ammo, cooldown)

def extract_features_from_state(state: dict) -> np.ndarray:
    """
    Trích xuất vector số thực (shape: 23) từ dictionary trạng thái của xe tăng:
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
    if len(arr) != FEATURE_DIM:
        # Đảm bảo đúng chiều dài 23
        padded = np.zeros(FEATURE_DIM, dtype=np.float32)
        n = min(len(arr), FEATURE_DIM)
        padded[:n] = arr[:n]
        return padded
    return arr


class TankTrajectoryDataset(Dataset):
    """
    Dataset nạp toàn bộ các bước (states -> actions) từ tất cả file .json trong thư mục Recordings/
    """
    def __init__(self, data_dir: str = "../Recordings"):
        self.samples = []
        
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
                            
                            x = extract_features_from_state(state)
                            
                            move_x = float(action.get("move_x", 0.0))
                            move_y = float(action.get("move_y", 0.0))
                            shoot = 1.0 if action.get("shoot", False) else 0.0
                            
                            self.samples.append({
                                "state": x,
                                "move": np.array([move_x, move_y], dtype=np.float32),
                                "shoot": np.array([shoot], dtype=np.float32)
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
            torch.from_numpy(s["shoot"])
        )
