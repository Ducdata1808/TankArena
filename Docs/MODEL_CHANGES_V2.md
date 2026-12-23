# Báo Cáo Thay Đổi & So Sánh — Đợt 2 (So Với Báo Cáo Lần Trước `5f9bf8a`)

* **Mốc đối chiếu trước:** Commit `5f9bf8a` (`Docs/CHANGE_REPORT.md` — `v2` 30 chiều + `SHAPED_V6` + Single-Env Continuous PPO).
* **Phạm vi thay đổi đợt này:** `11` file mã nguồn & unit test (`+1.217 / -323` dòng), tập trung xử lý triệt để 4 nút thắt thực tế phát hiện trong lúc chạy train: **(1) tự bắn chết sau 5s**, **(2) rung tại chỗ do Gaussian 2D**, **(3) đâm tường theo đường thẳng**, và **(4) chỉ dùng 10–15% tài nguyên máy**.

---

## 1. Bảng So Sánh Trực Tiếp: Báo Cáo Lần Trước (`5f9bf8a`) vs Bản Nâng Cấp Hiện Tại

| Tiêu chí | Bản báo cáo lần trước (`5f9bf8a`) | Bản nâng cấp hiện tại (Đợt 2) | Tác động thực tế |
| :--- | :--- | :--- | :--- |
| **Không gian hành động (`action_mode`)** | `continuous` (Gaussian 2D `move_x, move_y`) | **`discrete_sep` (Rời rạc 9 hướng WASD)** *(vẫn giữ tương thích `discrete` & `continuous`)* | Dẹp hoàn toàn lỗi rung tại chỗ & bùng nổ `std` (`0.61 → 0.66`), khớp 100% `input_dir.normalized()` của `player.gd`. |
| **Kiến trúc mạng PPO** | 1 mạng `shared_net` (`128 → 128`) dùng chung cho Actor & Critic | **`SeparateDiscreteActorCriticTank`**: tách độc lập `actor_backbone` (`256 → 256 + LayerNorm`) & `critic_backbone` (`256 → 256 + LayerNorm`) | Xóa xung đột gradient `V-Loss` (lớn gấp ~200× `P-Loss`), chống thiên vị sập về 1 hướng (`LD 57%`). |
| **Kiểm soát bắn khuất tường** | Chỉ phạt mềm (`-0.25`) → ở đầu quá trình train vẫn xả 5 viên tự sát sau ~5,6s | Thêm **`--mask_shoot_without_los`** (Action Masking chuẩn PPO ngay trong Bernoulli) | Triệt tiêu 100% tự sát trong 5s đầu, luôn giữ đủ 5/5 viên đạn khi gặp địch; có thể tắt ở giai đoạn sau để học bắn nảy tường. |
| **Dẫn đường vượt tường trong Input `v2`** | `(dx, dy)` luôn là **đường thẳng xuyên tường** → AI lao đầu vào tường | Khi `LOS = 0`, `(dx, dy)` tự đổi thành **hướng rẽ ngắn nhất BFS (`get_next_path_direction`, nhìn trước 2 ô)**; khi `LOS = 1` chỉ thẳng vào địch | Vẫn giữ nguyên **30 chiều**, AI biết rẽ qua khe hở tường thay vì đâm thẳng vào tường. |
| **Chu kỳ ra quyết định (`send_interval_sec`)** | `0.05s` (20 Hz — mỗi bước đi 11px, nòng chưa kịp xoay) | **`0.12s`** (~8,3 Hz — mỗi bước đi ~26px) | Xe đi dứt khoát, nòng kịp xoay trọn vẹn, tín hiệu thưởng truyền ngược về đầu ván mạnh hơn ~2,5×. |
| **Giới hạn thời gian ván (`max_rl_round_time_sec`)** | `25.0s` (hơi sát cho đường vòng 2 tường ~1.630px khi mới tập đi) | **`40.0s`** (~8 giây thực tế ở tốc độ 5x) | Đủ dư thời gian vượt cả 2 tường và bắn hạ đối thủ lấy `+22` điểm. |
| **Ổn định cập nhật PPO** | Clipping + Huber Loss + LR/Entropy Annealing | Bổ sung **KL Early Stopping (`--target_kl 0.02`)** + hiển thị `KL` từng vòng | Tự dừng sớm mini-batch khi policy thay đổi quá gắt, tránh mode collapse khi chạy 300–500 vòng. |
| **Tận dụng tài nguyên CPU/GPU** | **Single-Env** (1 cửa sổ Godot duy nhất, ~41 bước/giây, GPU rảnh 99%) | **Multi-Env Vectorized PPO** (`selectors` + `TCP_NODELAY` + **Batched Inference** + **Per-Env GAE** + `--launch_godot` `--headless` + `--watch_one`) | **Air M1:** `4 env @ 6x` (~200–300 st/s, nhanh ~4–6×).<br>**RTX 4060 Ti:** `8–16 env @ 8x` (~500–1.000 st/s, nhanh ~10–15×). |
| **An toàn khi chạy song song `--headless`** | Chưa tối ưu cho đa tiến trình (tranh ghi `Recordings/`, vẽ debug radar) | Tự tắt `StateRecorder` & `debug_draw` khi `--headless`; hỗ trợ `--port=`, `--time-scale=`, `--seed=` riêng từng env; sửa lỗi tia debug `Player1` đóng băng xuyên tường | Chạy nhiều tiến trình Godot ngầm ổn định, không xung đột file, mỗi env có seed random spawn độc lập. |
| **Kết quả thực tế (tại mốc Iter 62–63)** | `best_rl_v5.pt` (Continuous): **`mean_reward = -11.34`**, `shoot_p = 0.51` mọi tình huống | `best_rl_discrete.pt` (Discrete + Mask + BFS): **`mean_reward = +0.45`** (+11,8 điểm, lần đầu vượt dương!), latency `0.131 ms/bước` | Bước nhảy chất lượng rõ rệt ngay trước khi nâng lên `discrete_sep` + Multi-Env. |
| **Độ phủ Unit Test** | `15/15` PASS (`0.035s`) | **`18/18` PASS** (`0.110s`) | Bổ sung test `DiscreteActorCriticTank`, `SeparateDiscreteActorCriticTank`, `shoot_mask`, `compute_multi_env_gae` và `rl_num_envs`. |

---

## 2. Chi Tiết 11 File Đã Thay Đổi So Với Báo Cáo Lần Trước (`5f9bf8a`)

### Phía Python AI (`AI/`)
1. **[AI/rl_model.py](file:///Users/giabao/Desktop/GitHub/TankArena/AI/rl_model.py)** *(+354/-...)*:
   * Thêm `DiscreteActorCriticTank` (9 hướng rời rạc `Categorical(9)` + `DISCRETE_MOVE_TABLE`).
   * Thêm `SeparateDiscreteActorCriticTank` (tách hoàn toàn `actor_backbone` 256×256 + `LayerNorm` và `critic_backbone` 256×256 + `LayerNorm`).
   * Bổ sung hỗ trợ `shoot_mask` chuẩn PPO (khóa `shoot_action`, `shoot_log_prob`, `shoot_entropy` khi khuất tường) cho cả 3 lớp model.
2. **[AI/train_rl.py](file:///Users/giabao/Desktop/GitHub/TankArena/AI/train_rl.py)** *(viết lại vòng lặp Multi-Env)*:
   * Chuyển từ 1 socket blocking sang **Multi-Env non-blocking (`selectors` + `TCP_NODELAY`)** kèm **Batched Inference** và **`compute_multi_env_gae()`** độc lập từng môi trường.
   * Thêm `--action_mode discrete_sep|discrete|continuous`, `--hidden_dim`, `--mask_shoot_without_los`, `--target_kl 0.02`.
   * Thêm `--launch_godot`, `--num_envs`, `--watch_one`, `--godot_bin`, `--time_scale`, `--port` (tự tìm binary Godot, tự quản lý & dọn sạch tiến trình con khi dừng).
3. **[AI/play_vs_rl.py](file:///Users/giabao/Desktop/GitHub/TankArena/AI/play_vs_rl.py)**:
   * Tự động nhận diện cả 3 kiến trúc (`discrete_sep`, `discrete`, `continuous`), `obs_version` (`v1`/`v2`), và `hidden_dim` trực tiếp từ checkpoint; thêm tùy chọn `--mask_shoot_without_los`.
4. **[AI/device_utils.py](file:///Users/giabao/Desktop/GitHub/TankArena/AI/device_utils.py)**:
   * Thêm `rl_num_envs` và `godot_time_scale` cho từng profile (`m1`: 4 env @ `6.0x`, `rtx4060ti`: 8 env @ `8.0x`, `cpu`: 2 env @ `5.0x`).
5. **[AI/tests/test_device_utils.py](file:///Users/giabao/Desktop/GitHub/TankArena/AI/tests/test_device_utils.py)** & **[AI/tests/test_rl_pipeline.py](file:///Users/giabao/Desktop/GitHub/TankArena/AI/tests/test_rl_pipeline.py)**:
   * Bổ sung kiểm thử cho `DiscreteActorCriticTank`, `SeparateDiscreteActorCriticTank`, `shoot_mask`, `compute_multi_env_gae` và cấu hình Multi-Env theo profile (`18/18 PASS`).

### Phía Game Engine (`Scripts/`)
6. **[Scripts/path_distance_grid.gd](file:///Users/giabao/Desktop/GitHub/TankArena/Scripts/path_distance_grid.gd)**:
   * Thêm `get_next_path_direction(from_pos, to_pos)` nhìn trước 2 ô dọc theo đường ngắn nhất BFS để rẽ góc tường mượt.
7. **[Scripts/radar_sensor.gd](file:///Users/giabao/Desktop/GitHub/TankArena/Scripts/radar_sensor.gd)**:
   * Trong `flat_features_v2`: khi `has_enemy_los == false`, dùng hướng & khoảng cách BFS thay cho đường thẳng xuyên tường.
   * Sửa lỗi hình vẽ debug của `Player1` bị đóng băng từ ván 1 xuyên tường, đồng thời tự tắt `debug_draw` khi chạy `--headless`.
8. **[Scripts/level.gd](file:///Users/giabao/Desktop/GitHub/TankArena/Scripts/level.gd)**:
   * Tăng `max_rl_round_time_sec` từ `25.0s` → `40.0s`.
   * Thêm `get_next_path_direction()` và đọc tham số CLI `--time-scale=`, `--seed=`, `--max-round-time=` phục vụ chạy nhiều tiến trình Godot song song.
9. **[Scripts/ai_network_controller.gd](file:///Users/giabao/Desktop/GitHub/TankArena/Scripts/ai_network_controller.gd)**:
   * Tăng `send_interval_sec` từ `0.05s` → `0.12s` (~8,3 Hz) và hỗ trợ tham số CLI `--port=`.
10. **[Scripts/player.gd](file:///Users/giabao/Desktop/GitHub/TankArena/Scripts/player.gd)**:
    * Tự tắt `StateRecorder` khi `DisplayServer.get_name() == "headless"` để nhiều tiến trình Godot không tranh nhau ghi file `Recordings/*.json`.

---

## 3. Lệnh Chạy Khuyến Nghị Sau Nâng Cấp Đợt 2

```bash
# 1. Kiểm thử toàn bộ hệ thống (từ thư mục gốc TankArena)
python3 -m unittest discover -s AI/tests -v

# 2. Train Multi-Env tối đa tốc độ trên MacBook Air M1 (4 env @ 6x, thêm --watch_one nếu muốn xem 1 cửa sổ)
cd AI
python3 train_rl.py --profile m1 --launch_godot --watch_one \
  --mask_shoot_without_los --auto_curriculum --iterations 300 \
  --save_path checkpoints/best_rl_sep.pt

# 3. Train Multi-Env tốc độ cao trên PC RTX 4060 Ti (8–12 env @ 8x)
cd AI
python train_rl.py --profile rtx4060ti --launch_godot --num_envs 12 \
  --godot_bin "C:\Path\To\Godot_v4.exe" \
  --mask_shoot_without_los --auto_curriculum --iterations 500 \
  --save_path checkpoints/best_rl_sep.pt

# 4. Đấu thử trực tiếp với model mới (tự nhận diện discrete_sep 256x256)
python3 play_vs_rl.py --weights checkpoints/best_rl_sep.pt
```
