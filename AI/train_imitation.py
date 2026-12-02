"""
AI/train_imitation.py
Script huấn luyện mô hình AI theo phương pháp Học bắt chước (Imitation Learning / Behavioral Cloning).
Hỗ trợ tự động nhận diện hoặc chọn profile phần cứng:
- MacBook Air M1 (MPS):      python train_imitation.py --profile m1
- PC RTX 4060 Ti (CUDA):     python train_imitation.py --profile rtx4060ti
- Tự động:                   python train_imitation.py
"""

import os
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from dataset import TankTrajectoryDataset, FEATURE_DIM
from model import TankPolicyNet
from device_utils import (
    configure_device_runtime,
    print_runtime_summary,
    resolve_training_profile,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Huấn luyện Tank Arena AI bằng Imitation Learning")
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
    parser.add_argument("--epochs", type=int, default=None, help="Số lượt huấn luyện (mặc định theo profile)")
    parser.add_argument("--batch_size", type=int, default=None, help="Kích thước batch (mặc định theo profile)")
    parser.add_argument("--lr", type=float, default=None, help="Tốc độ học Learning Rate (mặc định theo profile)")
    parser.add_argument("--num_workers", type=int, default=None, help="Số worker cho DataLoader (mặc định theo profile)")
    parser.add_argument(
        "--shoot_pos_weight",
        type=float,
        default=None,
        help="Trọng số cho lớp bắn (shoot=1) để xử lý mất cân bằng dữ liệu (mặc định: tự tính trong [1.0, 10.0])",
    )
    parser.add_argument("--data_dir", type=str, default="../Recordings", help="Thư mục chứa file JSON")
    parser.add_argument("--save_path", type=str, default="checkpoints/best_model.pt", help="Nơi lưu checkpoint tốt nhất")
    parser.add_argument("--export_dir", type=str, default="../Models", help="Nơi xuất file model cho Godot")
    parser.add_argument("--resume", type=str, default=None, help="Đường dẫn checkpoint để tiếp tục huấn luyện")
    return parser.parse_args()


def compute_weighted_bce(pred_shoots: torch.Tensor, shoots: torch.Tensor, pos_weight: float) -> torch.Tensor:
    """
    Tính BCE có trọng số cho lớp dương (shoot=1) mà vẫn giữ nguyên đầu ra Sigmoid của TankPolicyNet.
    """
    pred_clamped = pred_shoots.clamp(1e-6, 1.0 - 1e-6)
    sample_weights = torch.where(shoots >= 0.5, pos_weight, 1.0)
    return F.binary_cross_entropy(pred_clamped, shoots, weight=sample_weights)


def main():
    args = parse_args()

    print("=" * 74)
    print("      HUẤN LUYỆN TANK ARENA AI (IMITATION LEARNING)       ")
    print("=" * 74)

    # 1. Nhận diện thiết bị & profile phần cứng
    profile = resolve_training_profile(args.profile, args.device)
    configure_device_runtime(profile)
    device = profile.device

    epochs = args.epochs if args.epochs is not None else profile.imitation_epochs
    batch_size = args.batch_size if args.batch_size is not None else profile.imitation_batch_size
    lr = args.lr if args.lr is not None else profile.imitation_lr
    num_workers = args.num_workers if args.num_workers is not None else profile.num_workers

    print_runtime_summary(profile, mode="imitation")
    print(
        f"[+] Tham số train: epochs={epochs} | batch_size={batch_size} | "
        f"lr={lr} | num_workers={num_workers} | pin_memory={profile.pin_memory}"
    )

    # 2. Nạp dữ liệu
    print(f"\n[*] Đang nạp dữ liệu từ: {args.data_dir}...")
    dataset = TankTrajectoryDataset(data_dir=args.data_dir)

    if len(dataset) < 2:
        print("\n[!] CẢNH BÁO: Cần tối thiểu 2 mẫu dữ liệu trong thư mục Recordings/ để chia Train/Validation!")
        print("[!] Vui lòng mở game Godot chơi 1 - 2 ván để tự động sinh file JSON trước khi train.")
        return

    # Chia tập Train (80%) và Validation (20%)
    val_size = max(1, int(len(dataset) * 0.2))
    train_size = len(dataset) - val_size
    train_set, val_set = random_split(dataset, [train_size, val_size])

    # Tự tính pos_weight cho hành động bắn nếu người dùng không truyền tay
    if args.shoot_pos_weight is not None:
        shoot_pos_weight = max(1.0, float(args.shoot_pos_weight))
    else:
        pos_count = sum(1 for idx in train_set.indices if dataset.samples[idx]["shoot"][0] >= 0.5)
        neg_count = max(1, len(train_set.indices) - pos_count)
        if pos_count > 0:
            shoot_pos_weight = min(10.0, max(1.0, neg_count / pos_count))
        else:
            shoot_pos_weight = 1.0

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=profile.pin_memory,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=profile.pin_memory,
    )

    print(
        f"[+] Tập Train: {train_size} bước | Tập Validation: {val_size} bước | "
        f"Shoot pos_weight: {shoot_pos_weight:.2f}"
    )

    # 3. Khởi tạo Model & Optimizer
    model = TankPolicyNet(input_dim=FEATURE_DIM, hidden_dim=128).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    mse_criterion = nn.MSELoss()  # Hàm mất mát cho di chuyển (move_x, move_y)

    start_epoch = 1
    best_val_loss = float("inf")

    if args.resume:
        if os.path.exists(args.resume):
            print(f"[*] Đang nạp checkpoint để tiếp tục train từ: {args.resume}")
            ckpt = torch.load(args.resume, map_location=device)
            if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
                model.load_state_dict(ckpt["model_state_dict"])
                if "optimizer_state_dict" in ckpt:
                    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                start_epoch = int(ckpt.get("epoch", 0)) + 1
                best_val_loss = float(ckpt.get("val_loss", float("inf")))
                print(f"[+] Đã nạp checkpoint: tiếp tục từ epoch {start_epoch}, best_val_loss={best_val_loss:.4f}")
            else:
                model.load_state_dict(ckpt)
                print("[+] Đã nạp trọng số model (không có optimizer state).")
        else:
            print(f"[!] Cảnh báo: Không tìm thấy file resume '{args.resume}', bắt đầu train mới.")

    save_dir = os.path.dirname(args.save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    if args.export_dir:
        os.makedirs(args.export_dir, exist_ok=True)

    print("\n[*] Bắt đầu vòng lặp huấn luyện...")
    print("-" * 78)
    print(f"{'Epoch':^7} | {'Train Loss':^11} | {'Val Loss':^11} | {'Shoot Acc':^10} | {'Shoot F1':^9} | {'Trạng thái'}")
    print("-" * 78)

    end_epoch = start_epoch + epochs - 1
    for epoch in range(start_epoch, end_epoch + 1):
        # --- TRAIN ---
        model.train()
        total_train_loss = 0.0

        for states, moves, shoots in train_loader:
            states = states.to(device, non_blocking=profile.non_blocking)
            moves = moves.to(device, non_blocking=profile.non_blocking)
            shoots = shoots.to(device, non_blocking=profile.non_blocking)

            optimizer.zero_grad()
            pred_moves, pred_shoots = model(states)

            loss_move = mse_criterion(pred_moves, moves)
            loss_shoot = compute_weighted_bce(pred_shoots, shoots, shoot_pos_weight)

            # Trọng số ưu tiên học bắn đạn chuẩn xác
            loss = loss_move + 2.0 * loss_shoot
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_loader)

        # --- VALIDATION ---
        model.eval()
        total_val_loss = 0.0
        correct_shoots = 0
        total_eval_samples = 0
        tp = 0
        fp = 0
        fn = 0

        with torch.no_grad():
            for states, moves, shoots in val_loader:
                states = states.to(device, non_blocking=profile.non_blocking)
                moves = moves.to(device, non_blocking=profile.non_blocking)
                shoots = shoots.to(device, non_blocking=profile.non_blocking)

                pred_moves, pred_shoots = model(states)

                loss_move = mse_criterion(pred_moves, moves)
                loss_shoot = compute_weighted_bce(pred_shoots, shoots, shoot_pos_weight)
                val_loss = loss_move + 2.0 * loss_shoot
                total_val_loss += val_loss.item()

                # Đo độ chính xác & F1 dự đoán phát bắn
                binary_preds = (pred_shoots >= 0.5).float()
                correct_shoots += (binary_preds == shoots).sum().item()
                total_eval_samples += shoots.size(0)
                tp += ((binary_preds == 1.0) & (shoots >= 0.5)).sum().item()
                fp += ((binary_preds == 1.0) & (shoots < 0.5)).sum().item()
                fn += ((binary_preds == 0.0) & (shoots >= 0.5)).sum().item()

        avg_val_loss = total_val_loss / len(val_loader)
        shoot_acc = (correct_shoots / max(1, total_eval_samples)) * 100.0
        denom = 2 * tp + fp + fn
        shoot_f1 = (2 * tp / denom) * 100.0 if denom > 0 else 0.0

        status = ""
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            # Lưu checkpoint tốt nhất
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": best_val_loss,
                    "feature_dim": FEATURE_DIM,
                    "profile": profile.name,
                    "device": device.type,
                },
                args.save_path,
            )

            # Đồng thời sao chép 1 bản sang thư mục Models/ của game
            godot_model_path = os.path.join(args.export_dir, "tank_p2_model.pt")
            torch.save(model.state_dict(), godot_model_path)
            status = "★ Lưu tốt nhất!"

        if epoch % 5 == 0 or epoch == start_epoch or status != "":
            print(
                f"{epoch:^7d} | {avg_train_loss:^11.4f} | {avg_val_loss:^11.4f} | "
                f"{shoot_acc:^9.1f}% | {shoot_f1:^8.1f}% | {status}"
            )

    print("-" * 78)
    print("\n[+] Huấn luyện hoàn tất!")
    print(f"[+] Checkpoint tốt nhất đã lưu tại: {args.save_path}")
    print(f"[+] File trọng số sẵn sàng cho game tại: {os.path.join(args.export_dir, 'tank_p2_model.pt')}")


if __name__ == "__main__":
    main()
