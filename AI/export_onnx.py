"""
AI/export_onnx.py
Xuất mô hình PyTorch đã huấn luyện sang định dạng chuẩn ONNX (.onnx)
để nạp trực tiếp vào Godot hoặc các game engine khác mà không cần cài đặt Python.

Cách chạy:
    python export_onnx.py
"""

import os
import argparse
import torch
from model import TankPolicyNet, FEATURE_DIM

def parse_args():
    parser = argparse.ArgumentParser(description="Xuất Model PyTorch sang ONNX cho Godot")
    parser.add_argument("--weights_path", type=str, default="checkpoints/best_model.pt", help="File checkpoint cần xuất")
    parser.add_argument("--output_path", type=str, default="../Models/tank_model.onnx", help="Nơi lưu file .onnx")
    return parser.parse_args()

def main():
    args = parse_args()
    
    print("=" * 60)
    print("        XUẤT MÔ HÌNH SANG ĐỊNH DẠNG ONNX CHO GODOT       ")
    print("=" * 60)
    
    if not os.path.exists(args.weights_path):
        # Thử tìm file trong thư mục Models
        alt_path = os.path.join("../Models", "tank_p2_model.pt")
        if os.path.exists(alt_path):
            args.weights_path = alt_path
        else:
            print(f"[!] Lỗi: Không tìm thấy file checkpoint tại: {args.weights_path}")
            print("[!] Vui lòng chạy 'python train_imitation.py' trước để sinh file trọng số.")
            return

    print(f"[*] Đang nạp mô hình từ: {args.weights_path}...")
    model = TankPolicyNet(input_dim=FEATURE_DIM, hidden_dim=128)
    
    checkpoint = torch.load(args.weights_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
        
    model.eval()

    # Tạo vector đầu vào giả lập (shape: 1 batch x 23 features)
    dummy_input = torch.randn(1, FEATURE_DIM, requires_grad=False)
    
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    
    print(f"[*] Đang xuất sang ONNX tại: {args.output_path}...")
    torch.onnx.export(
        model,
        dummy_input,
        args.output_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["state"],
        output_names=["move", "shoot"],
        dynamic_axes={
            "state": {0: "batch_size"},
            "move": {0: "batch_size"},
            "shoot": {0: "batch_size"}
        }
    )
    
    # Kiểm tra tính toàn vẹn nếu có thư viện onnx
    try:
        import onnx
        onnx_model = onnx.load(args.output_path)
        onnx.checker.check_model(onnx_model)
        print("[+] File ONNX đã được kiểm tra tính hợp lệ thành công!")
    except ImportError:
        pass
        
    file_size_kb = os.path.getsize(args.output_path) / 1024.0
    print(f"[+] Hoàn tất! Kích thước file ONNX: {file_size_kb:.1f} KB")
    print(f"[+] File đã sẵn sàng tại: {args.output_path}")

if __name__ == "__main__":
    main()
