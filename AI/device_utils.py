"""
AI/device_utils.py
Quản lý thiết bị huấn luyện (CUDA / Apple Silicon MPS / CPU) và cấu hình tối ưu
theo từng máy:
- rtx4060ti (CUDA): PC dùng RTX 4060 Ti + Z690 UD AX DDR4 (TF32, cuDNN benchmark, batch lớn, pin_memory)
- m1 (MPS): MacBook Air M1 (Apple Silicon MPS, batch vừa phải để ổn định nhiệt, num_workers=0)
- cpu: Fallback CPU
"""

from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class TrainingProfile:
    name: str
    label: str
    device: torch.device
    # Imitation Learning defaults
    imitation_batch_size: int
    imitation_epochs: int
    imitation_lr: float
    num_workers: int
    pin_memory: bool
    non_blocking: bool
    # Reinforcement Learning (PPO) defaults
    rl_batch_size: int
    rl_rollout_steps: int
    rl_ppo_epochs: int
    rl_lr: float
    rl_num_envs: int
    godot_time_scale: float
    # Runtime flags
    enable_tf32: bool
    enable_cudnn_benchmark: bool


PROFILE_ALIASES = {
    "auto": "auto",
    "m1": "m1",
    "air_m1": "m1",
    "mps": "m1",
    "rtx4060ti": "rtx4060ti",
    "4060ti": "rtx4060ti",
    "cuda": "rtx4060ti",
    "cpu": "cpu",
}


def get_device(preferred: str = "auto") -> torch.device:
    """
    Trả về torch.device theo ưu tiên:
    - preferred == 'auto': cuda -> mps -> cpu
    - preferred in ('cuda', 'mps', 'cpu'): kiểm tra khả dụng và trả về đúng thiết bị yêu cầu.
    """
    key = (preferred or "auto").strip().lower()
    if key == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    if key == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Đã yêu cầu '--device cuda' nhưng không phát hiện GPU CUDA khả dụng.")
        return torch.device("cuda")

    if key == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("Đã yêu cầu '--device mps' nhưng Apple Silicon MPS không khả dụng.")
        return torch.device("mps")

    if key == "cpu":
        return torch.device("cpu")

    raise ValueError(f"Thiết bị không hợp lệ: '{preferred}'. Chỉ hỗ trợ: auto, cuda, mps, cpu.")


def resolve_training_profile(profile_name: str = "auto", preferred_device: str = "auto") -> TrainingProfile:
    """
    Phân chia cấu hình train theo phần cứng (MacBook Air M1 vs PC RTX 4060 Ti vs CPU).
    """
    raw_profile = (profile_name or "auto").strip().lower()
    if raw_profile not in PROFILE_ALIASES:
        raise ValueError(
            f"Profile không hợp lệ: '{profile_name}'. Hỗ trợ: auto, m1, rtx4060ti, cuda, cpu."
        )
    normalized = PROFILE_ALIASES[raw_profile]

    # Nếu người dùng không ép --device, chọn thiết bị tương ứng với profile
    if (preferred_device or "auto").strip().lower() == "auto":
        if normalized == "auto":
            device = get_device("auto")
        elif normalized == "rtx4060ti":
            device = get_device("cuda")
        elif normalized == "m1":
            # Trên Air M1 ưu tiên MPS nếu có, fallback CPU nếu chạy môi trường không có MPS
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = torch.device("mps")
            else:
                device = torch.device("cpu")
        else:
            device = torch.device("cpu")
    else:
        device = get_device(preferred_device)

    # Tự suy ra profile khi để auto
    if normalized == "auto":
        if device.type == "cuda":
            normalized = "rtx4060ti"
        elif device.type == "mps":
            normalized = "m1"
        else:
            normalized = "cpu"

    if normalized == "rtx4060ti":
        use_cuda_opts = device.type == "cuda"
        return TrainingProfile(
            name="rtx4060ti",
            label="PC RTX 4060 Ti (CUDA / Z690 DDR4)",
            device=device,
            imitation_batch_size=256,
            imitation_epochs=80,
            imitation_lr=1e-3,
            num_workers=2,
            pin_memory=use_cuda_opts,
            non_blocking=use_cuda_opts,
            rl_batch_size=128,
            rl_rollout_steps=2048,
            rl_ppo_epochs=6,
            rl_lr=3e-4,
            rl_num_envs=8,
            godot_time_scale=8.0,
            enable_tf32=use_cuda_opts,
            enable_cudnn_benchmark=use_cuda_opts,
        )

    if normalized == "m1":
        return TrainingProfile(
            name="m1",
            label="MacBook Air M1 (Apple Silicon MPS)",
            device=device,
            imitation_batch_size=64,
            imitation_epochs=60,
            imitation_lr=1e-3,
            num_workers=0,
            pin_memory=False,
            non_blocking=False,
            rl_batch_size=64,
            rl_rollout_steps=1024,
            rl_ppo_epochs=4,
            rl_lr=3e-4,
            rl_num_envs=4,
            godot_time_scale=6.0,
            enable_tf32=False,
            enable_cudnn_benchmark=False,
        )

    return TrainingProfile(
        name="cpu",
        label="CPU Fallback",
        device=device,
        imitation_batch_size=64,
        imitation_epochs=60,
        imitation_lr=1e-3,
        num_workers=0,
        pin_memory=False,
        non_blocking=False,
        rl_batch_size=64,
        rl_rollout_steps=1024,
        rl_ppo_epochs=4,
        rl_lr=3e-4,
        rl_num_envs=2,
        godot_time_scale=5.0,
        enable_tf32=False,
        enable_cudnn_benchmark=False,
    )


def configure_device_runtime(profile: TrainingProfile) -> None:
    """
    Áp dụng các tối ưu runtime của PyTorch tương ứng với phần cứng đang chạy.
    """
    if profile.device.type == "cuda":
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = profile.enable_tf32
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = profile.enable_tf32
            torch.backends.cudnn.benchmark = profile.enable_cudnn_benchmark
        if hasattr(torch, "set_float32_matmul_precision") and profile.enable_tf32:
            torch.set_float32_matmul_precision("high")


def print_runtime_summary(profile: TrainingProfile, mode: str) -> None:
    """
    In thông tin thiết bị và profile cấu hình đang sử dụng.
    """
    print(f"[+] Profile phần cứng: {profile.label} ({profile.name})")
    if profile.device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024 ** 3)
        print(f"[+] GPU CUDA: {gpu_name} ({vram_gb:.1f} GB VRAM) | Số GPU: {torch.cuda.device_count()}")
        print(f"[+] Tối ưu CUDA: TF32={profile.enable_tf32}, cuDNN benchmark={profile.enable_cudnn_benchmark}, pin_memory={profile.pin_memory}")
    elif profile.device.type == "mps":
        print("[+] GPU Apple Silicon (MPS): bật chế độ batch vừa phải, num_workers=0, tối ưu bộ nhớ hợp nhất.")
        if mode == "rl":
            print("[i] Mẹo Air M1: Nếu rollout 1-step qua socket chậm do đồng bộ MPS, có thể thử thêm '--device cpu'.")
    else:
        print("[!] Đang huấn luyện trên CPU.")
