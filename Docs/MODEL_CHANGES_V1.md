# Báo Cáo Toàn Bộ Thay Đổi So Với Repo Gốc — Tank Arena AI

* **Commit gốc đối chiếu:** `4f638a3` (`feat: implement PPO reinforcement learning architecture and basic necesssary features for visualizing game in Godot`)
* **Phạm vi cập nhật:** Toàn bộ hệ thống huấn luyện AI (PyTorch), phân chia phần cứng (MacBook Air M1 vs PC RTX 4060 Ti), sửa lỗi cảm biến/vật lý trong Godot, nâng cấp không gian quan sát 30 chiều (`v2`), hệ thống 6 phiên bản Reward (`LEGACY_V1` → `SHAPED_V6`), tìm đường vòng tường BFS, Auto-Curriculum và bộ Unit Test.

---

## 1. Bảng Tổng Hợp Các File Thêm Mới & Chỉnh Sửa

### File thêm mới
| File | Vai trò |
| :--- | :--- |
| `AI/device_utils.py` | Quản lý thiết bị (`cuda` / `mps` / `cpu`) và profile phần cứng cho **Air M1** (`m1`) và **PC RTX 4060 Ti** (`rtx4060ti`). |
| `AI/tests/test_device_utils.py` | Unit test kiểm tra tự động chọn thiết bị và profile phần cứng (8 test). |
| `AI/tests/test_rl_pipeline.py` | Unit test kiểm tra vector `v1`/`v2`, `ActorCriticTank`, `log_prob`, kẹp `log_std`, lịch trình Annealing và Curriculum (7 test). |
| `Scripts/reward_profiles.gd` | Quản lý 6 bộ Reward độc lập (`LEGACY_V1` → `SHAPED_V6`), không ghi đè lẫn nhau. |
| `Scripts/path_distance_grid.gd` | Lưới BFS 32×18 ô (40px/ô, 8 hướng, có chế độ làm mượt từng frame) tính khoảng cách đường đi thực tế vòng qua tường cho mọi bản đồ. |
| `Docs/AI_OPTIMIZATION_ROADMAP.md` | Tài liệu lộ trình kỹ thuật chi tiết các bug, kiến trúc `v2`, reward `v5` và kế hoạch triển khai. |
| `Docs/CHANGE_REPORT.md` | Báo cáo tổng hợp toàn bộ thay đổi này. |

### File chỉnh sửa
| File | Thay đổi chính |
| :--- | :--- |
| `AI/dataset.py` | Giữ `v1` (23 chiều) tương thích ngược; bổ sung `v2` (30 chiều World-space + `has_los` + vận tốc đạn). |
| `AI/rl_model.py` | Sửa lỗi `clamp` trước khi tính `log_prob`, thêm khởi tạo **Orthogonal** chuẩn PPO và kẹp `log_std` trong `[-2.0, 0.2]`. |
| `AI/train_rl.py` | Tích hợp profile `m1`/`rtx4060ti`, `--obs_version v1|v2` (tự phát hiện khi `--resume`), sửa mẫu số `P-Loss`/`V-Loss`, `torch.randperm`, `std(unbiased=False)`, LR/Entropy Annealing, Huber Value Loss (`SmoothL1Loss`), và `--auto_curriculum`. |
| `AI/train_imitation.py` | Tích hợp profile `m1`/`rtx4060ti` (`pin_memory`, `non_blocking`, TF32), thêm weighted BCE chống mất cân bằng lớp bắn, hiển thị `Shoot F1`, thêm `--resume`, sửa edge case `os.makedirs` và dataset nhỏ. |
| `AI/play_vs_rl.py` | Tự động nhận diện kích thước đầu vào `v1` (23) hoặc `v2` (30) từ checkpoint, thêm cờ `--weights`. |
| `AI/.gitignore` | Mở ngoại lệ theo dõi các checkpoint chính (`best_model.pt`, `best_rl_model.pt`, `best_rl_v5.pt`, `best_rl_v6.pt`) để đồng bộ giữa các máy train. |
| `Scripts/radar_sensor.gd` | Sửa lỗi nhận nhầm đạn thành kẻ địch, lọc bỏ đạn của mình khi `bounces == 0`, thêm `has_los` và khóa mới `flat_features_v2` (30 chiều). |
| `Scripts/bullet.gd` | Thêm cờ `_has_hit` chặn 1 viên đạn gây sát thương 2 lần trong cùng 1 frame; đọc điểm thưởng/phạt theo `RewardProfiles`. |
| `Scripts/ai_network_controller.gd` | Tích hợp `RewardProfiles` (V1→V6), khoảng cách BFS mượt, bắn có chủ đích, `aim_requires_los`, phạt kẹt tường/ủi tường và nhận `curriculum_stage` từ Python. |
| `Scripts/level.gd` | Thêm tua nhanh `training_time_scale` (`5.0x`), chọn `reward_profile` trên Inspector, giới hạn thời gian ván `max_rl_round_time_sec = 25s`, `randomize_spawn_in_rl`, xây lưới BFS và `apply_curriculum_stage()`. |
| `Scripts/player.gd` | Thêm chế độ quân xanh luật cứng `sparring_bot_mode` (mặc định TẮT, có tùy chỉnh bật/tắt bắn trả và chu kỳ bắn). |

---

## 2. Chi Tiết Các Nhóm Thay Đổi Lớn

### 2.1. Phân chia phần cứng: MacBook Air M1 vs PC RTX 4060 Ti (Z690 UD AX DDR4)
Trong `AI/device_utils.py`:
* **`--profile m1` (MacBook Air M1 — Apple Silicon MPS / CPU):**
  * Imitation: `batch_size=64`, `epochs=60`, `num_workers=0`, `pin_memory=False`.
  * PPO: `rollout_steps=1024`, `batch_size=64`, `ppo_epochs=4`.
  * Cho phép ép `--device cpu` khi muốn tránh độ trễ đồng bộ MPS trên rollout 1-step.
* **`--profile rtx4060ti` (PC RTX 4060 Ti — CUDA):**
  * Bật `TF32` (`matmul` + `cudnn`) và `cudnn.benchmark`.
  * Imitation: `batch_size=256`, `epochs=80`, `num_workers=2`, `pin_memory=True`, `non_blocking=True`.
  * PPO: `rollout_steps=2048`, `batch_size=128`, `ppo_epochs=6`.
* **`--profile auto`:** Tự chọn đúng profile theo phần cứng máy đang chạy; mọi tham số truyền tay trên CLI đều ghi đè mặc định của profile.

### 2.2. Các lỗi nghiêm trọng đã sửa
1. **Lệch `log_prob` trong PPO (`AI/rl_model.py`):** Trước đây kẹp `torch.clamp(move_action, -1.0, 1.0)` trước khi tính `move_dist.log_prob(...)` làm sai gradient ở biên. Đã sửa tính `log_prob` trên raw action và chỉ kẹp `[-1.0, 1.0]` khi gửi sang Godot.
2. **In sai `P-Loss` / `V-Loss` (`AI/train_rl.py`):** Trước đây chia tổng loss mọi mini-batch cho `ppo_epochs` (lớn gấp 16 lần thực tế). Đã sửa chia đúng cho `num_updates`.
3. **Phạt kép `-28 điểm/ván` & thưởng bắn tường (`Scripts/bullet.gd`):** Đạn nảy tường trúng chính mình trước đây bị trừ 2 lần (`-3.0` ở `bullet.gd` + `-3.0` ở `take_damage`), đồng thời được `+0.02` mỗi lần đập tường khiến AI xả đạn vào tường rồi tự sát. Đã tách sạch sang các profile reward mới.
4. **Chặn đạn trúng đúp trong cùng 1 frame (`Scripts/bullet.gd`):** Thêm cờ `_has_hit` tránh gọi `take_damage(1)` 2 lần từ `_physics_process` và `_on_hit_area_body_entered`.
5. **Nhận nhầm Đạn thành Kẻ địch trong Radar (`Scripts/radar_sensor.gd`):** Vì `Bullet` kế thừa `CharacterBody2D`, nhánh `is CharacterBody2D` trước đây bắt luôn cả đạn. Đã đưa kiểm tra `is_in_group("bullets")` lên trước.
6. **Nhiễu đạn vừa bắn ở đầu nòng (`Scripts/radar_sensor.gd`):** Lọc bỏ đạn của chính mình khi `bounces == 0` khỏi `nearest_bullet`.
7. **Lệch hệ tọa độ Sensor vs Action (`Scripts/radar_sensor.gd` & `AI/dataset.py`):** Cảm biến `v1` xoay theo mũi xe nhưng bỏ qua `rotation`/`position`, trong khi đầu ra `(move_x, move_y)` theo tọa độ màn hình. Đã khắc phục hoàn toàn bằng không gian quan sát **`v2` (30 chiều World-space đồng bộ)**:
   * 16 tia quét tường cố định theo màn hình (`0° → 337.5°`, tầm `600px`).
   * 6 chiều bản thân (`pos_x, pos_y, cos(rot), sin(rot), hp, ammo`).
   * 5 chiều đối thủ (`dx, dy, dist, has_los, aim_alignment`).
   * 3 chiều đạn nguy hiểm nhất (`dx, dy, approaching_speed`).
8. **Ván đấu treo vô hạn khi AI hết tự sát (`Scripts/level.gd`):** Thêm `max_rl_round_time_sec = 25.0` tự kết thúc và reset ván kèm phạt timeout.

### 2.3. Tiến hóa 6 bộ Reward (không ghi đè lẫn nhau)
Chọn trực tiếp trên Inspector của node `Level` (`Scripts/reward_profiles.gd`):

| Profile | Đặc điểm chính |
| :--- | :--- |
| **`LEGACY_V1`** | Giữ nguyên 100% bộ reward gốc của repo (`+4` trúng, `-3` phạt phụ tự bắn, `+0.02` đập tường, `-0.005`/bước). |
| **`SHAPED_V2`** | Bỏ phạt đúp & bỏ `+0.02` đập tường; thêm dẫn đường Euclidean ngoài tầm `> 250px` (miễn trừ trong tầm `≤ 250px` để tự do né đạn/lách ngang), thưởng ngắm `+0.01`, phạt đứng yên `-0.02`. |
| **`SHAPED_V3`** | Thêm cột mốc vượt tường 1 lần/ván (`+2.0`, `+3.0`), thưởng lần đầu thấy địch (`LOS +1.5`), phạt ủi tường `-0.03`. |
| **`SHAPED_V4`** | Thêm cơ chế bắn có chủ đích (`+0.15` bắn có `LOS` + ngắm chuẩn / `-0.10` bắn mù). |
| **`SHAPED_V5`** | Thay cột mốc `x` cứng bằng khoảng cách đường đi vòng tường **BFS Pathfinding** (`PathDistanceGrid`), giảm chồng chéo phạt tường, thêm phạt timeout theo chênh lệch máu. |
| **`SHAPED_V6`** *(mặc định)* | Tăng tương phản bắn có chủ đích (`+0.35` / `-0.25`), `aim_reward = +0.02` chỉ thưởng khi đang có `LOS` (không kéo xe quay vào tường), và bật nội suy khoảng cách BFS mượt từng frame (`smooth_path_distance = true`). |

### 2.4. Tối ưu thuật toán PPO & Tiện ích huấn luyện
* **PPO (`AI/rl_model.py`, `AI/train_rl.py`):** Khởi tạo trọng số Orthogonal, kẹp `log_std ∈ [-2.0, 0.2]`, giảm dần Learning Rate & Entropy (`Annealing`), dùng Huber Loss (`F.smooth_l1_loss`) cho Critic để ổn định khi điểm thay đổi mạnh.
* **Tua nhanh Godot (`Scripts/level.gd`):** `training_time_scale = 5.0x` (tự tăng `Engine.max_physics_steps_per_frame`, tự trả về `1.0x` khi thoát scene) — rút ngắn 200 iterations từ ~2,8 giờ xuống ~30–35 phút.
* **Random Spawn & Auto-Curriculum (`Scripts/level.gd`, `Scripts/player.gd`):** 30% ván spawn vùng giữa map để sớm học bắn, 70% random 2 bên map; cờ `--auto_curriculum` tự nâng độ khó `Player1` từ đứng yên → bot di chuyển → bot bắn trả `1.0s` → `0.7s`.

---

## 3. Kết Quả Kiểm Thử & Đo Đạc Thực Tế

* **Unit Tests (`AI/tests/`):** **15/15 PASS** (`0.035s`) bao gồm `test_device_utils.py` (8 test) và `test_rl_pipeline.py` (7 test).
* **Tốc độ suy luận (CPU MacBook Air M1):** **`0.158 ms / bước`** (~6.315 bước/giây) — thừa đủ chạy thời gian thực `60 FPS`.
* **Tiến độ điểm trung bình (`mean_reward`) qua các phiên bản:**
  * `LEGACY_V1` (`best_rl_model.pt`, iter 5): `-22.85`
  * `SHAPED_V2` (`best_rl_v2.pt`, iter 36): `-14.88`
  * `SHAPED_V5 + v2` (`best_rl_v5.pt`, iter 62): **`-11.34`** (Critic đã phân biệt rõ trạng thái có `LOS` `-3.18` so với khuất tường `-5.60`).

---

## 4. Lệnh Chạy Nhanh Trên 2 Máy

```bash
# Chạy toàn bộ unit test (từ thư mục gốc TankArena)
python3 -m unittest discover -s AI/tests -v

# Train tiếp trên MacBook Air M1 với SHAPED_V6 + hạ Entropy
cd AI
python3 train_rl.py --profile m1 --obs_version v2 --iterations 250 \
  --entropy_start 0.008 --entropy_end 0.001 \
  --auto_curriculum --resume checkpoints/best_rl_v5.pt --save_path checkpoints/best_rl_v6.pt

# Train tiếp trên PC RTX 4060 Ti (Z690 UD AX DDR4)
cd AI
python train_rl.py --profile rtx4060ti --obs_version v2 --iterations 400 \
  --entropy_start 0.008 --entropy_end 0.001 \
  --auto_curriculum --resume checkpoints/best_rl_v5.pt --save_path checkpoints/best_rl_v6.pt

# Đấu trực tiếp với AI (nhớ bỏ tick Enable Training Speedup trên node Level để chơi 1x)
cd AI
python3 play_vs_rl.py --weights checkpoints/best_rl_v6.pt
```
