# 🚀 Tank Arena - Hệ thống Game & AI Huấn Luyện (Reinforcement Learning - PPO)

Dự án game đối kháng xe tăng 2D được xây dựng trên **Godot 4.x**, tích hợp hệ thống huấn luyện AI tự động bằng **Học tăng cường (Reinforcement Learning - thuật toán PPO)** qua socket kết nối trực tiếp với **Python (PyTorch)**.

---

## 📂 Cấu trúc dự án

```text
tank-arena/
├── Assets/                 # Hình ảnh sprite, icon xe tăng, tim (máu), đạn
├── Scenes/                 # Các scene Godot (level.tscn, player.tscn, ui.tscn, game_over.tscn, wall.tscn)
├── Scripts/                # Mã nguồn GDScript
│   ├── level.gd            # Quản lý trận đấu, tự động reset ván đấu khi train RL
│   ├── player.gd           # Điều khiển xe tăng, cơ chế máu, đạn, điểm thưởng RL
│   ├── radar_sensor.gd     # Cảm biến Radar 8 tia quét 360° phát hiện tường, địch, đạn
│   ├── ai_network_controller.gd # Giao tiếp TCP Socket hai chiều gửi State/Reward sang Python
│   ├── bullet.gd           # Cơ chế đạn bay dội tường, phân bổ điểm thưởng bắn trúng
│   ├── state_recorder.gd   # Bộ ghi nhận quỹ đạo và replay ván đấu
│   └── ui.gd               # Giao diện HUD tối giản (tim máu, vòng tròn đạn, đồng hồ)
├── Recordings/             # Thư mục chứa dữ liệu quỹ đạo các ván chơi (.json)
├── Models/                 # Thư mục chứa mô hình AI sau khi huấn luyện (.pt, .onnx)
│
├── AI/                     # THƯ MỤC HUẤN LUYỆN PYTHON
│   ├── .gdignore           # Ngăn Godot quét thư mục Python & .venv
│   ├── .gitignore          # Chặn commit .venv và checkpoint nặng lên Git
│   ├── requirements.txt    # Danh sách thư viện Python (torch, numpy, onnx)
│   ├── rl_model.py         # Mạng nơ-ron Actor-Critic PPO (dự đoán di chuyển và bắn)
│   ├── train_rl.py         # SCRIPT HUẤN LUYỆN CHÍNH (PPO Reinforcement Learning)
│   ├── play_vs_rl.py       # Server nạp model RL để thi đấu trực tiếp với người chơi
│   ├── dataset.py          # Module trích xuất 23 đặc trưng (Radar, máu, đạn, địch)
│   ├── model.py            # Mô hình phụ trợ cho Imitation Learning
│   ├── train_imitation.py  # Script huấn luyện phụ trợ (Imitation Learning từ JSON)
│   └── export_onnx.py      # Xuất mô hình sang định dạng chuẩn ONNX
│
├── .gitignore              # Cấu hình Git cho toàn bộ dự án
└── project.godot           # File cấu hình dự án Godot 4.x
```

---

## 🎯 Cơ chế Reinforcement Learning (PPO)

Trong chế độ Học tăng cường, mô hình AI **không cần dữ liệu người chơi có sẵn**:
1. AI tự quan sát môi trường qua **Radar 8 tia**, máu, đạn và góc lệch kẻ địch (Vector 23 chiều).
2. AI tự ra quyết định di chuyển và bắn đạn dựa trên mạng nơ-ron **Actor-Critic**.
3. Game tự động chấm điểm thưởng / phạt (**Rewards**) sau mỗi nhịp và tự động **reset ván đấu ngay lập tức** khi có xe bị bắn hạ:

| Hành động trong Game | Điểm thưởng / Phạt (Reward) | Mục đích giáo dục cho AI |
| :--- | :--- | :--- |
| **Bắn trúng kẻ địch** | **$+4.0$** | Khuyến khích ngắm chuẩn và xả súng khi có cơ hội |
| **Đạn nảy dội tường** | **$+0.02$** | Thưởng nhỏ khuyến khích tận dụng góc nảy tường |
| **Hạ gục đối thủ (Thắng)** | **$+10.0$** | Mục tiêu tối thượng của trận đấu |
| **Bị trúng đạn** | **$-3.0$** | Học phản xạ né đạn đang bay tới |
| **Tự bắn trúng bản thân** | **$-3.0$** | Tránh bắn đạn vuông góc vào tường dội lại mình |
| **Bị hạ gục (Thua)** | **$-10.0$** | Hình phạt tối đa khi cạn máu |
| **Thời gian trôi qua mỗi bước** | **$-0.005$** | Phạt nhẹ thời gian để tránh AI đứng im một chỗ cắm trại (anti-camping) |

---

## 🛠 Yêu cầu môi trường

1. **Godot Engine**: Phiên bản `4.2+` (khuyên dùng `4.7+`).
2. **Python**: Phiên bản `3.9+` (tự động nhận diện GPU NVIDIA CUDA để train siêu tốc, có fallback về CPU nếu không có GPU).

---

## 📖 Hướng dẫn từng bước từ đầu (Step-by-Step)

### Bước 1: Thiết lập môi trường Python

Mở Terminal (PowerShell hoặc Command Prompt) tại thư mục gốc của dự án:

```bash
# 1. Di chuyển vào thư mục AI
cd AI

# 2. Khởi tạo môi trường ảo Python .venv
python -m venv .venv

# 3. Kích hoạt môi trường ảo:
# Trên Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# (Nếu gặp lỗi ExecutionPolicy, chạy: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass rồi kích hoạt lại)
# Trên Command Prompt (cmd):
.\.venv\Scripts\activate.bat
# Trên Linux/macOS:
source .venv/bin/activate

# 4. Cài đặt các thư viện cần thiết:
pip install -r requirements.txt
```

> 💡 **Cài đặt PyTorch tối ưu cho GPU NVIDIA (khuyên dùng trên máy train):**
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cu121
> ```

---

### Bước 2: Bật chế độ AI Network Mode trong Godot

1. Mở dự án trong **Godot Engine**.
2. Mở scene `Scenes/level.tscn`.
3. Nhấp chọn node **`Player2`**.
4. Trong bảng **Inspector** bên phải (mục *AI & Imitation Mode*):
   - Đánh dấu tick bật **`Ai Network Mode`**: `ON`.
   - *(Tuỳ chọn)* Đánh dấu tick **`Show Radar Debug`**: `ON` để quan sát trực tiếp các tia radar quét thời gian thực.
5. Lưu scene (`Ctrl + S`).

---

### Bước 3: Bắt đầu quá trình Huấn luyện Reinforcement Learning (PPO)

1. Mở Terminal trong thư mục `AI` (đã kích hoạt `.venv`), chạy lệnh:
   ```bash
   python train_rl.py --iterations 200 --rollout_steps 1024
   ```
   *(Terminal sẽ báo: `[*] Đang lắng nghe tại 127.0.0.1:11000 ... Đang chờ Godot kết nối...`)*

2. Trong **Godot**, bấm **Play** (`F5`):
   - Game sẽ tự động kết nối sang Python Server qua Socket TCP.
   - Bạn có thể cầm Player 1 (WASD + Space) đấu với Player 2 để AI học từ phản xạ của bạn, hoặc để cả 2 xe tự tương tác.
   - **Tự động lặp lại liên tục (Auto-Reset):** Mỗi khi có xe hết máu, ván đấu tự động khởi động lại sau 0.05 giây mà không cần bấm nút nào.
   - Python sẽ liên tục thu thập hàng nghìn bước tương tác, tối ưu hóa mạng Actor-Critic và in nhật ký tiến độ:
     ```text
     [Iter 001/200] Steps: 001024 | Ván: 004 | Điểm TB:  -2.45 | P-Loss: 0.0312 | V-Loss: 1.2410
     [Iter 015/200] Steps: 015360 | Ván: 048 | Điểm TB:  +6.80 | P-Loss: -0.0124 | V-Loss: 0.3204 ★ Lưu tốt nhất!
     ```
3. Mô hình có điểm số tốt nhất sẽ tự động được lưu tại:
   - Checkpoint: `AI/checkpoints/best_rl_model.pt`
   - File model sẵn sàng cho game: `Models/tank_rl_model.pt`

---

### Bước 4: Thi đấu trực tiếp với AI đã train (Inference Mode)

Sau khi quá trình huấn luyện hoàn thành, để thi đấu trực tiếp với mô hình AI thông minh nhất:

1. Chạy lệnh:
   ```bash
   python play_vs_rl.py
   ```
2. Trong Godot, bấm `F5`:
   - Bạn cầm Player 1 (WASD + Space).
   - **Player 2 sẽ do mô hình PPO vừa được huấn luyện điều khiển hoàn toàn tự động theo chính sách tất định (deterministic)!**

---

### Bước 5 (Tuỳ chọn): Xuất ra định dạng ONNX

Nếu muốn đóng gói mô hình sang định dạng ONNX chuẩn:
```bash
python export_onnx.py
```
File `Models/tank_model.onnx` sẽ được tạo ra.

---

## 📌 Hướng dẫn Push lên GitHub

Repository đã được cấu hình `.gitignore` đầy đủ để bỏ qua thư mục `.venv/` và các file tạm:

```bash
git add .
git commit -m "feat: switch to PPO reinforcement learning system"
git push origin main
```
Người nhận chỉ cần clone về, làm theo **Bước 1** và **Bước 3** là có thể bắt đầu huấn luyện ngay trên máy của họ!
