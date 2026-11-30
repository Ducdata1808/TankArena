"""
AI/train_imitation.py
Script huấn luyện mô hình AI theo phương pháp Học bắt chước (Imitation Learning / Behavioral Cloning)
Tự động nhận diện GPU (CUDA) nếu có, fallback về CPU mượt mà.

Cách chạy:
    python train_imitation.py --epochs 60 --batch_size 64 --lr 0.001
"""

import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from dataset import TankTrajectoryDataset, FEATURE_DIM
from model import TankPolicyNet

def parse_args():
    parser = argparse.ArgumentParser(description="Huấn luyện Tank Arena AI bằng Imitation Learning")
    parser.add_argument("--epochs", type=int, default=60, help="Số lượt huấn luyện (epochs)")
    parser.add_argument("--batch_size", type=int, default=64, help="Kích thước batch")
    parser.add_argument("--lr", type=float, default=0.001, help="Tốc độ học (Learning Rate)")
    parser.add_argument("--data_dir", type=str, default="../Recordings", help="Thư mục chứa file JSON")
    parser.add_argument("--save_path", type=str, default="checkpoints/best_model.pt", help="Nơi lưu checkpoint tốt nhất")
    parser.add_argument("--export_dir", type=str, default="../Models", help="Nơi xuất file model cho Godot")
    return parser.parse_args()

def main():
    args = parse_args()
    
    print("=" * 65)
    print("      HUẤN LUYỆN TANK ARENA AI (IMITATION LEARNING)       ")
    print("=" * 65)

    # 1. Tự động kiểm tra GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"[+] Sử dụng GPU: {torch.cuda.get_device_name(0)}")
        print(f"[+] Số lượng GPU khả dụng: {torch.cuda.device_count()}")
    else:
        print("[!] Không phát hiện GPU. Huấn luyện trên CPU (vẫn nhanh với mạng MLP nhỏ).")

    # 2. Nạp dữ liệu
    print(f"\n[*] Đang nạp dữ liệu từ: {args.data_dir}...")
    dataset = TankTrajectoryDataset(data_dir=args.data_dir)
    
    if len(dataset) == 0:
        print("\n[!] CẢNH BÁO: Không tìm thấy mẫu dữ liệu nào trong thư mục Recordings/!")
        print("[!] Vui lòng mở game Godot chơi 1 - 2 ván để tự động sinh file JSON trước khi train.")
        return

    # Chia tập Train (80%) và Validation (20%)
    val_size = max(1, int(len(dataset) * 0.2))
    train_size = len(dataset) - val_size
    train_set, val_set = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)
    
    print(f"[+] Tập Train: {train_size} bước | Tập Validation: {val_size} bước")

    # 3. Khởi tạo Model & Optimizer
    model = TankPolicyNet(input_dim=FEATURE_DIM, hidden_dim=128).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    
    mse_criterion = nn.MSELoss()      # Hàm mất mát cho di chuyển (move_x, move_y)
    bce_criterion = nn.BCELoss()      # Hàm mất mát cho bắn đạn (shoot_prob)

    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    os.makedirs(args.export_dir, exist_ok=True)

    best_val_loss = float("inf")
    
    print("\n[*] Bắt đầu vòng lặp huấn luyện...")
    print("-" * 65)
    print(f"{'Epoch':^7} | {'Train Loss':^12} | {'Val Loss':^12} | {'Val Shoot Acc':^15} | {'Trạng thái'}")
    print("-" * 65)

    for epoch in range(1, args.epochs + 1):
        # --- TRAIN ---
        model.train()
        total_train_loss = 0.0
        
        for states, moves, shoots in train_loader:
            states = states.to(device)
            moves = moves.to(device)
            shoots = shoots.to(device)

            optimizer.zero_grad()
            pred_moves, pred_shoots = model(states)

            loss_move = mse_criterion(pred_moves, moves)
            loss_shoot = bce_criterion(pred_shoots, shoots)
            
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

        with torch.no_grad():
            for states, moves, shoots in val_loader:
                states = states.to(device)
                moves = moves.to(device)
                shoots = shoots.to(device)

                pred_moves, pred_shoots = model(states)
                
                loss_move = mse_criterion(pred_moves, moves)
                loss_shoot = bce_criterion(pred_shoots, shoots)
                val_loss = loss_move + 2.0 * loss_shoot
                total_val_loss += val_loss.item()

                # Đo độ chính xác dự đoán phát bắn
                binary_preds = (pred_shoots >= 0.5).float()
                correct_shoots += (binary_preds == shoots).sum().item()
                total_eval_samples += shoots.size(0)

        avg_val_loss = total_val_loss / len(val_loader)
        shoot_acc = (correct_shoots / total_eval_samples) * 100.0

        status = ""
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            # Lưu checkpoint tốt nhất
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": best_val_loss,
                "feature_dim": FEATURE_DIM
            }, args.save_path)
            
            # Đồng thời sao chép 1 bản sang thư mục Models/ của game
            godot_model_path = os.path.join(args.export_dir, "tank_p2_model.pt")
            torch.save(model.state_dict(), godot_model_path)
            status = "★ Lưu tốt nhất!"

        if epoch % 5 == 0 or epoch == 1 or status != "":
            print(f"{epoch:^7d} | {avg_train_loss:^12.4f} | {avg_val_loss:^12.4f} | {shoot_acc:^14.1f}% | {status}")

    print("-" * 65)
    print(f"\n[+] Huấn luyện hoàn tất!")
    print(f"[+] Checkpoint tốt nhất đã lưu tại: {args.save_path}")
    print(f"[+] File trọng số sẵn sàng cho game tại: {os.path.join(args.export_dir, 'tank_p2_model.pt')}")

if __name__ == "__main__":
    main()
