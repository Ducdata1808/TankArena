"""
AI/model.py
Kiến trúc mạng nơ-ron đa nhiệm (Multi-Task Neural Network) điều khiển xe tăng Tank Arena:
- Input: Vector trạng thái 23 chiều (Radar, Máu, Đạn, Kẻ địch)
- Output 1: Vector di chuyển (move_x, move_y) trong [-1.0, 1.0]
- Output 2: Xác suất bắn đạn (shoot_prob) trong [0.0, 1.0]
"""

import torch
import torch.nn as nn
from dataset import FEATURE_DIM, extract_features_from_state

class TankPolicyNet(nn.Module):
    def __init__(self, input_dim: int = FEATURE_DIM, hidden_dim: int = 128):
        super().__init__()
        
        # Mạng trích xuất đặc trưng chung (Shared Backbone)
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # Nhánh ra quyết định di chuyển (Movement Head): dự đoán [move_x, move_y]
        self.move_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
            nn.Tanh() # Đảm bảo giá trị di chuyển luôn nằm trong khoảng [-1.0, 1.0]
        )
        
        # Nhánh ra quyết định bắn (Shoot Head): dự đoán xác suất bắn đạn
        self.shoot_head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid() # Đảm bảo xác suất luôn nằm trong khoảng [0.0, 1.0]
        )

    def forward(self, x: torch.Tensor):
        features = self.backbone(x)
        move = self.move_head(features)
        shoot = self.shoot_head(features)
        return move, shoot

    @torch.no_grad()
    def predict(self, state_dict: dict, shoot_threshold: float = 0.5) -> dict:
        """
        Dự đoán hành động từ dictionary trạng thái của Godot (dùng trong inference thời gian thực)
        """
        self.eval()
        x_np = extract_features_from_state(state_dict)
        x_tensor = torch.from_numpy(x_np).unsqueeze(0) # shape: (1, 23)
        
        # Đưa tensor lên cùng thiết bị với model (CPU/GPU)
        device = next(self.parameters()).device
        x_tensor = x_tensor.to(device)
        
        move, shoot = self.forward(x_tensor)
        
        move_x = float(move[0, 0].cpu().item())
        move_y = float(move[0, 1].cpu().item())
        shoot_prob = float(shoot[0, 0].cpu().item())
        
        return {
            "move_x": round(move_x, 2),
            "move_y": round(move_y, 2),
            "shoot": bool(shoot_prob >= shoot_threshold),
            "shoot_confidence": round(shoot_prob, 3)
        }
