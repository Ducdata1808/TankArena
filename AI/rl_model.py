"""
AI/rl_model.py
Mô hình Actor-Critic (PPO - Proximal Policy Optimization) điều khiển xe tăng Tank Arena:
1. DiscreteActorCriticTank (Khuyên dùng):
   - Di chuyển rời rạc 9 hướng (Đứng yên + 8 hướng như phím WASD) -> học cực nhanh, không bị rung tại chỗ
   - Bắn đạn Bernoulli, hỗ trợ Action Masking chuẩn PPO theo tầm nhìn thẳng (has_los)
2. ActorCriticTank (Continuous - giữ tương thích ngược 100% với checkpoint cũ):
   - Di chuyển Gaussian 2D liên tục + Bernoulli bắn đạn
"""

import math
from typing import Optional
import torch
import torch.nn as nn
from torch.distributions import Normal, Bernoulli, Categorical
from dataset import FEATURE_DIM, FEATURE_DIM_V2, DEFAULT_FRAME_STACK

# 9 tổ hợp điều khiển xe tăng (tank_controls = true):
# x: -1 (xoay trái), 0 (giữ góc), +1 (xoay phải)
# y: -1 (tiến tới),  0 (đứng yên), +1 (lùi lại)
DISCRETE_MOVE_TABLE = (
    (0.0, 0.0),    # 0: Đứng yên
    (1.0, 0.0),    # 1: Xoay phải tại chỗ
    (1.0, 1.0),    # 2: Xoay phải + Lùi
    (0.0, 1.0),    # 3: Lùi thẳng
    (-1.0, 1.0),   # 4: Xoay trái + Lùi
    (-1.0, 0.0),   # 5: Xoay trái tại chỗ
    (-1.0, -1.0),  # 6: Xoay trái + Tiến
    (0.0, -1.0),   # 7: Tiến thẳng
    (1.0, -1.0),   # 8: Xoay phải + Tiến
)
NUM_DISCRETE_MOVES = len(DISCRETE_MOVE_TABLE)


def decode_discrete_move(move_idx: int) -> tuple[float, float]:
    idx = max(0, min(NUM_DISCRETE_MOVES - 1, int(move_idx)))
    return DISCRETE_MOVE_TABLE[idx]


def _init_linear_orthogonal(layer: nn.Linear, gain: float) -> None:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)


def expand_v2_state_dict_to_v3(
    v2_state_dict: dict,
    frame_stack: int = DEFAULT_FRAME_STACK,
    base_dim: int = FEATURE_DIM_V2,
) -> dict:
    """
    Mở rộng trọng số từ model v2 (30 chiều) sang v3 (30 * K chiều) bảo toàn 100% hành vi ban đầu:
    - Đặt trọng số v2 vào K-th (khung mới nhất, cột cuối [-30:])
    - Đặt 0.0 cho các khung lịch sử phía trước [:-30] để mạng bắt đầu học vận tốc/quỹ đạo mượt mà
      mà không làm mất kỹ năng đã học ở Nấc 0-2.
    """
    k = max(1, int(frame_stack))
    if k == 1:
        return {name: tensor.clone() for name, tensor in v2_state_dict.items()}

    input_layer_keys = ("actor_backbone.0.weight", "critic_backbone.0.weight", "shared_net.0.weight")
    expanded = {}
    for name, tensor in v2_state_dict.items():
        if name in input_layer_keys and tensor.ndim == 2 and tensor.shape[1] == base_dim:
            new_w = torch.zeros(
                (tensor.shape[0], base_dim * k),
                dtype=tensor.dtype,
                device=tensor.device,
            )
            new_w[:, -base_dim:] = tensor
            expanded[name] = new_w
        else:
            expanded[name] = tensor.clone()
    return expanded


class SeparateDiscreteActorCriticTank(nn.Module):
    """
    Actor-Critic tách riêng hoàn toàn mạng Actor và Critic (chuẩn PPO CleanRL/SB3):
    - actor_backbone (256 -> 256 + LayerNorm): chỉ học chiến thuật lái 9 hướng & bắn đạn
    - critic_backbone (256 -> 256 + LayerNorm): chỉ học định giá V(s), không gây nhiễu gradient sang Actor
    """

    def __init__(self, state_dim: int = FEATURE_DIM, hidden_dim: int = 256):
        super().__init__()
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.action_mode = "discrete_sep"

        self.actor_backbone = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
        )
        self.actor_move_logits = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.Tanh(),
            nn.Linear(64, NUM_DISCRETE_MOVES),
        )
        self.actor_shoot_logits = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )

        self.critic_backbone = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
        )
        self.critic_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        hidden_gain = math.sqrt(2.0)
        for net in (self.actor_backbone, self.critic_backbone):
            for module in net:
                if isinstance(module, nn.Linear):
                    _init_linear_orthogonal(module, gain=hidden_gain)

        _init_linear_orthogonal(self.actor_move_logits[0], gain=hidden_gain)
        _init_linear_orthogonal(self.actor_move_logits[2], gain=0.01)

        _init_linear_orthogonal(self.actor_shoot_logits[0], gain=hidden_gain)
        _init_linear_orthogonal(self.actor_shoot_logits[2], gain=0.01)

        _init_linear_orthogonal(self.critic_head[0], gain=hidden_gain)
        _init_linear_orthogonal(self.critic_head[2], gain=1.0)

    def forward(self, state: torch.Tensor):
        actor_feat = self.actor_backbone(state)
        critic_feat = self.critic_backbone(state)
        move_logits = self.actor_move_logits(actor_feat)
        shoot_logits = self.actor_shoot_logits(actor_feat)
        value = self.critic_head(critic_feat)
        return move_logits, shoot_logits, value

    @torch.no_grad()
    def get_action(
        self,
        state: torch.Tensor,
        deterministic: bool = False,
        shoot_mask: Optional[torch.Tensor] = None,
        temperature: float = 1.0,
    ):
        move_logits, shoot_logits, value = self.forward(state)
        temp = max(1e-3, float(temperature))
        scaled_move_logits = move_logits if (deterministic or abs(temp - 1.0) < 1e-6) else (move_logits / temp)
        # Chỉ áp temperature lên move_logits (không chia shoot_logits để tránh bóp nghẹt xác suất bắn khi temp < 1.0)
        scaled_shoot_logits = shoot_logits if (deterministic or temp <= 1.0) else (shoot_logits / temp)

        move_dist = Categorical(logits=scaled_move_logits)
        shoot_dist = Bernoulli(logits=scaled_shoot_logits)

        if deterministic:
            move_idx = torch.argmax(move_logits, dim=-1)
            shoot_action = (torch.sigmoid(shoot_logits) >= 0.5).float()
        else:
            move_idx = move_dist.sample()
            shoot_action = shoot_dist.sample()

        move_log_prob = move_dist.log_prob(move_idx)
        shoot_log_prob = shoot_dist.log_prob(shoot_action).squeeze(-1)

        if shoot_mask is not None:
            mask = shoot_mask.to(state.device).float()
            shoot_action = shoot_action * mask.unsqueeze(-1)
            shoot_log_prob = shoot_log_prob * mask

        total_log_prob = move_log_prob + shoot_log_prob
        combined_action = torch.cat([move_idx.float().unsqueeze(-1), shoot_action], dim=-1)
        return combined_action, total_log_prob, value.squeeze(-1)

    def evaluate_actions(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        shoot_mask: Optional[torch.Tensor] = None,
    ):
        move_logits, shoot_logits, values = self.forward(states)
        move_idx = actions[:, 0].long()
        shoot_actions = actions[:, 1:2]

        move_dist = Categorical(logits=move_logits)
        shoot_dist = Bernoulli(logits=shoot_logits)

        move_log_prob = move_dist.log_prob(move_idx)
        shoot_log_prob = shoot_dist.log_prob(shoot_actions).squeeze(-1)

        move_entropy = move_dist.entropy()
        shoot_entropy = shoot_dist.entropy().squeeze(-1)

        if shoot_mask is not None:
            mask = shoot_mask.to(states.device).float()
            shoot_log_prob = shoot_log_prob * mask
            shoot_entropy = shoot_entropy * mask

        total_log_prob = move_log_prob + shoot_log_prob
        entropy = move_entropy + shoot_entropy
        return total_log_prob, values.squeeze(-1), entropy


class DiscreteActorCriticTank(nn.Module):
    """
    Actor-Critic với hành động di chuyển rời rạc 9 hướng (Categorical) + bắn (Bernoulli).
    Hỗ trợ shoot_mask (1.0 = được phép bắn, 0.0 = khóa bắn khi khuất tường) đúng chuẩn PPO.
    """

    def __init__(self, state_dim: int = FEATURE_DIM, hidden_dim: int = 128):
        super().__init__()
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.action_mode = "discrete"

        self.shared_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )

        # Nhánh di chuyển rời rạc 9 hướng
        self.actor_move_logits = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.Tanh(),
            nn.Linear(64, NUM_DISCRETE_MOVES),
        )

        # Nhánh bắn đạn
        self.actor_shoot_logits = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )

        # Nhánh định giá Critic V(s)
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

        _init_linear_orthogonal(self.actor_move_logits[0], gain=hidden_gain)
        _init_linear_orthogonal(self.actor_move_logits[2], gain=0.01)

        _init_linear_orthogonal(self.actor_shoot_logits[0], gain=hidden_gain)
        _init_linear_orthogonal(self.actor_shoot_logits[2], gain=0.01)

        _init_linear_orthogonal(self.critic_net[0], gain=hidden_gain)
        _init_linear_orthogonal(self.critic_net[2], gain=1.0)

    def forward(self, state: torch.Tensor):
        features = self.shared_net(state)
        move_logits = self.actor_move_logits(features)
        shoot_logits = self.actor_shoot_logits(features)
        value = self.critic_net(features)
        return move_logits, shoot_logits, value

    @torch.no_grad()
    def get_action(
        self,
        state: torch.Tensor,
        deterministic: bool = False,
        shoot_mask: Optional[torch.Tensor] = None,
        temperature: float = 1.0,
    ):
        """
        Trả về:
        - combined_action: shape (B, 2) gồm [move_idx (float), shoot (0/1)]
        - total_log_prob: shape (B,)
        - value: shape (B,)
        """
        move_logits, shoot_logits, value = self.forward(state)
        temp = max(1e-3, float(temperature))
        scaled_move_logits = move_logits if (deterministic or abs(temp - 1.0) < 1e-6) else (move_logits / temp)
        # Chỉ áp temperature lên move_logits (không chia shoot_logits để tránh bóp nghẹt xác suất bắn khi temp < 1.0)
        scaled_shoot_logits = shoot_logits if (deterministic or temp <= 1.0) else (shoot_logits / temp)

        move_dist = Categorical(logits=scaled_move_logits)
        shoot_dist = Bernoulli(logits=scaled_shoot_logits)

        if deterministic:
            move_idx = torch.argmax(move_logits, dim=-1)
            shoot_action = (torch.sigmoid(shoot_logits) >= 0.5).float()
        else:
            move_idx = move_dist.sample()
            shoot_action = shoot_dist.sample()

        move_log_prob = move_dist.log_prob(move_idx)
        shoot_log_prob = shoot_dist.log_prob(shoot_action).squeeze(-1)

        if shoot_mask is not None:
            mask = shoot_mask.to(state.device).float()
            shoot_action = shoot_action * mask.unsqueeze(-1)
            shoot_log_prob = shoot_log_prob * mask

        total_log_prob = move_log_prob + shoot_log_prob
        combined_action = torch.cat([move_idx.float().unsqueeze(-1), shoot_action], dim=-1)
        return combined_action, total_log_prob, value.squeeze(-1)

    def evaluate_actions(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        shoot_mask: Optional[torch.Tensor] = None,
    ):
        """
        Đánh giá log_prob, value và entropy cho cập nhật PPO.
        actions shape: (B, 2) gồm [move_idx, shoot]
        """
        move_logits, shoot_logits, values = self.forward(states)
        move_idx = actions[:, 0].long()
        shoot_actions = actions[:, 1:2]

        move_dist = Categorical(logits=move_logits)
        shoot_dist = Bernoulli(logits=shoot_logits)

        move_log_prob = move_dist.log_prob(move_idx)
        shoot_log_prob = shoot_dist.log_prob(shoot_actions).squeeze(-1)

        move_entropy = move_dist.entropy()
        shoot_entropy = shoot_dist.entropy().squeeze(-1)

        if shoot_mask is not None:
            mask = shoot_mask.to(states.device).float()
            shoot_log_prob = shoot_log_prob * mask
            shoot_entropy = shoot_entropy * mask

        total_log_prob = move_log_prob + shoot_log_prob
        entropy = move_entropy + shoot_entropy
        return total_log_prob, values.squeeze(-1), entropy


class ActorCriticTank(nn.Module):
    """
    Actor-Critic với hành động di chuyển Gaussian 2D liên tục (giữ tương thích ngược với checkpoint cũ).
    """

    LOG_STD_MIN = -2.0
    LOG_STD_MAX = 0.2

    def __init__(self, state_dim: int = FEATURE_DIM, hidden_dim: int = 128):
        super().__init__()
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.action_mode = "continuous"

        self.shared_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )

        self.actor_move_mean = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 2),
            nn.Tanh(),
        )
        self.actor_move_log_std = nn.Parameter(torch.zeros(2) - 0.5)

        self.actor_shoot_logits = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )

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

        move_mean = self.actor_move_mean(features)
        clamped_log_std = torch.clamp(self.actor_move_log_std, self.LOG_STD_MIN, self.LOG_STD_MAX)
        move_std = torch.exp(clamped_log_std).expand_as(move_mean)

        shoot_logits = self.actor_shoot_logits(features)
        value = self.critic_net(features)
        return move_mean, move_std, shoot_logits, value

    @torch.no_grad()
    def get_action(
        self,
        state: torch.Tensor,
        deterministic: bool = False,
        shoot_mask: Optional[torch.Tensor] = None,
        temperature: float = 1.0,
    ):
        move_mean, move_std, shoot_logits, value = self.forward(state)
        temp = max(1e-3, float(temperature))
        scaled_std = move_std if (deterministic or abs(temp - 1.0) < 1e-6) else (move_std * temp)
        scaled_shoot_logits = shoot_logits if (deterministic or abs(temp - 1.0) < 1e-6) else (shoot_logits / temp)

        move_dist = Normal(move_mean, scaled_std)
        shoot_dist = Bernoulli(logits=scaled_shoot_logits)

        if deterministic:
            move_action = move_mean
            shoot_action = (torch.sigmoid(shoot_logits) >= 0.5).float()
        else:
            move_action = move_dist.sample()
            shoot_action = shoot_dist.sample()

        move_log_prob = move_dist.log_prob(move_action).sum(dim=-1)
        shoot_log_prob = shoot_dist.log_prob(shoot_action).squeeze(-1)

        if shoot_mask is not None:
            mask = shoot_mask.to(state.device).float()
            shoot_action = shoot_action * mask.unsqueeze(-1)
            shoot_log_prob = shoot_log_prob * mask

        total_log_prob = move_log_prob + shoot_log_prob
        combined_action = torch.cat([move_action, shoot_action], dim=-1)
        return combined_action, total_log_prob, value.squeeze(-1)

    def evaluate_actions(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        shoot_mask: Optional[torch.Tensor] = None,
    ):
        move_mean, move_std, shoot_logits, values = self.forward(states)

        move_actions = actions[:, :2]
        shoot_actions = actions[:, 2:]

        move_dist = Normal(move_mean, move_std)
        shoot_dist = Bernoulli(logits=shoot_logits)

        move_log_prob = move_dist.log_prob(move_actions).sum(dim=-1)
        shoot_log_prob = shoot_dist.log_prob(shoot_actions).squeeze(-1)

        move_entropy = move_dist.entropy().sum(dim=-1)
        shoot_entropy = shoot_dist.entropy().squeeze(-1)

        if shoot_mask is not None:
            mask = shoot_mask.to(states.device).float()
            shoot_log_prob = shoot_log_prob * mask
            shoot_entropy = shoot_entropy * mask

        total_log_prob = move_log_prob + shoot_log_prob
        entropy = move_entropy + shoot_entropy
        return total_log_prob, values.squeeze(-1), entropy
