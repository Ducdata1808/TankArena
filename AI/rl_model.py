"""
AI/rl_model.py
Mô hình Actor-Critic (PPO - Proximal Policy Optimization) điều khiển xe tăng Tank Arena:
- Actor (Chính sách): Dự đoán phân phối hành động di chuyển (Gaussian) và bắn đạn (Bernoulli)
- Critic (Định giá): Đánh giá giá trị kỳ vọng của trạng thái V(s)
Hỗ trợ cả state_dim=23 (v1) và state_dim=30 (v2), khởi tạo Orthogonal chuẩn PPO và kẹp log_std an toàn.
"""

import math
import torch
import torch.nn as nn
from torch.distributions import Normal, Bernoulli
from dataset import FEATURE_DIM


def _init_linear_orthogonal(layer: nn.Linear, gain: float) -> None:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)


class ActorCriticTank(nn.Module):
    LOG_STD_MIN = -2.0
    LOG_STD_MAX = 0.2

    def __init__(self, state_dim: int = FEATURE_DIM, hidden_dim: int = 128):
        super().__init__()
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim

        # Mạng trích xuất đặc trưng chung (Shared Feature Extractor)
        self.shared_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )

        # --- ACTOR (Chính sách hành động) ---
        # 1. Hướng di chuyển (move_x, move_y) trong [-1.0, 1.0]
        self.actor_move_mean = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 2),
            nn.Tanh(),
        )
        self.actor_move_log_std = nn.Parameter(torch.zeros(2) - 0.5)

        # 2. Khai hỏa (shoot): Logit xác suất bắn đạn
        self.actor_shoot_logits = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )

        # --- CRITIC (Giá trị trạng thái V(s)) ---
        self.critic_net = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        hidden_gain = math.sqrt(2.0)
        for module in self.shared_net:
            if isinstance(module, nn.Linear):
                _init_linear_orthogonal(module, gain=hidden_gain)

        _init_linear_orthogonal(self.actor_move_mean[0], gain=hidden_gain)
        _init_linear_orthogonal(self.actor_move_mean[2], gain=0.01)

        _init_linear_orthogonal(self.actor_shoot_logits[0], gain=hidden_gain)
        _init_linear_orthogonal(self.actor_shoot_logits[2], gain=0.01)

        _init_linear_orthogonal(self.critic_net[0], gain=hidden_gain)
        _init_linear_orthogonal(self.critic_net[2], gain=1.0)

    def forward(self, state: torch.Tensor):
        features = self.shared_net(state)

        # Movement distribution (kẹp log_std trong [-2.0, 0.2] để khám phá ổn định)
        move_mean = self.actor_move_mean(features)
        clamped_log_std = torch.clamp(self.actor_move_log_std, self.LOG_STD_MIN, self.LOG_STD_MAX)
        move_std = torch.exp(clamped_log_std).expand_as(move_mean)

        # Shoot distribution logits
        shoot_logits = self.actor_shoot_logits(features)

        # Value
        value = self.critic_net(features)
        return move_mean, move_std, shoot_logits, value

    @torch.no_grad()
    def get_action(self, state: torch.Tensor, deterministic: bool = False):
        """
        Lấy hành động trong quá trình tương tác với game.
        state shape: (1, state_dim) hoặc (B, state_dim)
        """
        move_mean, move_std, shoot_logits, value = self.forward(state)

        move_dist = Normal(move_mean, move_std)
        shoot_dist = Bernoulli(logits=shoot_logits)

        if deterministic:
            move_action = move_mean
            shoot_action = (torch.sigmoid(shoot_logits) >= 0.5).float()
        else:
            move_action = move_dist.sample()
            shoot_action = shoot_dist.sample()

        # Tính tổng log probability trên raw action (chưa clamp) để khớp chính xác
        # với phân phối Normal trong evaluate_actions() khi cập nhật PPO.
        # Việc kẹp [-1.0, 1.0] chỉ thực hiện khi gửi lệnh điều khiển sang Godot.
        move_log_prob = move_dist.log_prob(move_action).sum(dim=-1)
        shoot_log_prob = shoot_dist.log_prob(shoot_action).squeeze(-1)
        total_log_prob = move_log_prob + shoot_log_prob

        # Ghép thành vector action tổng hợp (move_x, move_y, shoot)
        combined_action = torch.cat([move_action, shoot_action], dim=-1)

        return combined_action, total_log_prob, value.squeeze(-1)

    def evaluate_actions(self, states: torch.Tensor, actions: torch.Tensor):
        """
        Đánh giá log_prob, entropy và value của batch dữ liệu phục vụ cập nhật PPO.
        actions shape: (B, 3) gồm [move_x, move_y, shoot]
        """
        move_mean, move_std, shoot_logits, values = self.forward(states)

        move_actions = actions[:, :2]
        shoot_actions = actions[:, 2:]

        move_dist = Normal(move_mean, move_std)
        shoot_dist = Bernoulli(logits=shoot_logits)

        move_log_prob = move_dist.log_prob(move_actions).sum(dim=-1)
        shoot_log_prob = shoot_dist.log_prob(shoot_actions).squeeze(-1)
        total_log_prob = move_log_prob + shoot_log_prob

        entropy = move_dist.entropy().sum(dim=-1) + shoot_dist.entropy().squeeze(-1)

        return total_log_prob, values.squeeze(-1), entropy
