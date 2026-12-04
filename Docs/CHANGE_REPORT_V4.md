# Báo Cáo Thay Đổi & So Sánh — Đợt 4 (Commit `76d0ce5` so với Mốc `be63453`)

* **Mốc đối chiếu trước:** Commit `be63453` (`Docs/HUONG_PHAT_TRIEN.md` + `README.md` + `Docs/CHANGE_REPORT_V3.md`).
* **Commit mới nhất ghi nhận:** `76d0ce5` (`Ducdata1808`, 04/12/2026) — `15` file thay đổi.
* **Phạm vi thay đổi:** Bổ sung cơ chế an toàn khi bắn gần tường, trạng thái bất tử `1s` sau khi trúng đạn, bật `ai_network_mode` cho cả 2 xe trong scene chính, thêm script mô phỏng 100 trận và chuẩn hóa docstring (`##`) cho toàn bộ thư mục `Scripts/`.

---

## 1. Bảng So Sánh Trực Tiếp: Mốc `be63453` vs Hiện Tại (`76d0ce5`)

| Tiêu chí | Mốc trước (`be63453`) | Hiện tại (`76d0ce5`) | Tác động thực tế |
| :--- | :--- | :--- | :--- |
| **Kiểm soát bắn gần tường / dội ngược (`ai_network_controller.gd`)** | Chỉ phạt điểm bắn mù (`blind_shot_penalty`), chưa chặn vật lý trước khi bóp cò | Thêm **`_is_unsafe_shot()`** với `min_wall_shoot_distance = 90.0` và `block_back_reflection_cos = -0.88` | Chặn AI tự bắn khi tường quá gần trước nòng (`< 90px`) hoặc tia phản xạ dội ngược trùng đường bắn (`dot <= -0.88`), trừ khi raycast chạm trực tiếp địch trước. |
| **Bảo vệ sau khi trúng đạn (`player.gd`)** | Có `_flash_hit()` nhấp nháy `0.2s`, không có bất tử (dễ ăn nhiều đạn liên tiếp) | Thêm **`is_invincible`** + **`invincible_duration` (`1.0s`)**, `_start_invincibility()` (5 chu kỳ nhấp nháy đỏ/trắng) & `reset_invincibility()` | Xe có `1s` bất tử sau khi mất máu (nếu còn sống), tránh mất nhiều máu cùng lúc do đạn dội hoặc spam đạn. |
| **Cấu hình mặc định `Scenes/level.tscn`** | `Player1`: `show_radar_debug = true`; `Player2`: `imitation_mode = true`, `ai_network_mode = true` | Cả **`Player1`** và **`Player2`** đều bật **`ai_network_mode = true`** (bỏ `show_radar_debug` ở P1 và `imitation_mode` ở P2) | Scene `level.tscn` mặc định sẵn sàng cho chế độ 2 xe AI đấu nhau qua TCP (`--self-play` / `sim_100_matches.py`). *(Lưu ý: nếu người chơi muốn tự lái `Player1` cần tắt `ai_network_mode` trên `Player1`).* |
| **Xử lý hết ván ở `Scripts/level.gd`** | Khi không có cờ RL thì chuyển thẳng `game_over.tscn` | Thêm `@export var show_game_over_when_playing: bool = false`; khi chuyển `GameOver` vẫn gửi `send_terminal_step("win"/"loss")` cho cả P1 & P2 | Đảm bảo Python server nhận đủ gói tin kết thúc ván (`done=true`) ngay cả khi chơi có màn hình Game Over. |
| **Mô phỏng đối kháng (`AI/sim_100_matches.py`)** | Chỉ có `eval_rl.py` (đấu với Bot luật cứng) và `play_vs_rl.py` | Thêm mới **[AI/sim_100_matches.py](file:///C:/Users/giaba/Desktop/GiaBao/GitHub/TankArena/AI/sim_100_matches.py)** (`233` dòng) | Tự động chạy `100` trận tốc độ cao (mặc định `--difficulty hard`), cho 1 xe chỉ di chuyển (`shoot=False`) đối đầu 1 xe vừa di chuyển vừa bắn. |
| **Tài liệu hóa mã nguồn GDScript (`Scripts/*.gd`)** | Một số hàm chưa có docstring | Bổ sung comment `##` mô tả chức năng cho các hàm trong `Scripts/` (`ai_network_controller.gd`, `bullet.gd`, `game_manager.gd`, `game_over.gd`, `level.gd`, `path_distance_grid.gd`, `player.gd`, `radar_sensor.gd`, `reward_profiles.gd`, `state_recorder.gd`, `ui.gd`, `visual.gd`) | Dễ đọc, dễ bảo trì và hiển thị mô tả hàm trực tiếp trong Godot Editor. |
| **Dữ liệu quỹ đạo (`Recordings/`)** | Bản cũ | Cập nhật `Recordings/player_1_trajectory.json` (`+897.327 / -5.103` dòng) | Bổ sung dữ liệu ghi nhận quỹ đạo mới. |

---

## 2. Chi Tiết Các File Thay Đổi Chính

1. **`Scripts/ai_network_controller.gd`**
   * Thêm `@export var min_wall_shoot_distance: float = 90.0` và `@export var block_back_reflection_cos: float = -0.88`.
   * Trong `_receive_actions_from_python()`, chỉ gọi `player.shoot()` khi `not _is_unsafe_shot()`.
   * `_is_unsafe_shot()` quét tia `PhysicsRayQueryParameters2D` trên Layer `1 | 2` tối đa `max(min_wall_shoot_distance, 500.0)`: nếu chạm `collider.has_method("take_damage")` trước thì cho phép bắn; nếu chạm tường trước với `dist < 90.0` hoặc `shoot_dir.dot(reflected_dir) <= -0.88` thì chặn bắn.
2. **`Scripts/player.gd`**
   * Thay `_flash_hit()` bằng cơ chế bất tử `is_invincible` trong `invincible_duration = 1.0s` (`_start_invincibility()`, `reset_invincibility()`), bỏ qua sát thương khi `is_dead or is_invincible`.
3. **`Scripts/level.gd` & `Scenes/level.tscn`**
   * Thêm `show_game_over_when_playing: bool = false`, kiểm tra `is_cli_rl` khi `on_player_died()` và gửi `send_terminal_step()` cho `p1`, `p2` trước khi chuyển sang `Scenes/game_over.tscn`.
   * `Scenes/level.tscn` đặt `ai_network_mode = true` cho cả `Player1` và `Player2`.
4. **`AI/sim_100_matches.py`** *(mới)*
   * Kết nối 2 client (`Player 1` và `Player 2`) qua cổng `11000`, nạp cấu hình từ `Models/ai_difficulties.json`, hỗ trợ `--matches`, `--difficulty`, `--move_only_id` để thống kê tỷ lệ thắng/thua/hòa sau 100 trận.

---

## 3. Nâng Cấp Mới Bổ Sung (`SHAPED_V9` & `AI/heatmap_viz.py`)

1. **`SHAPED_V9` (`Scripts/reward_profiles.gd`, `AI/train_rl.py`):**
   * Xây dựng trên `SHAPED_V8`, giữ nguyên các profile cũ (`LEGACY_V1 → SHAPED_V8`).
   * **Chống camp góc / kẹt chờ hết giờ ở Self-Play:** tăng `timeout_base_penalty` từ `-3.0` → **`-7.0`**, `stuck_penalty` từ `-0.01` → **`-0.03`**, `wall_collision_penalty` từ `-0.01` → **`-0.025`**, `time_penalty` từ `-0.004` → **`-0.005`**.
   * **Hạn chế tự dính đạn nảy tường:** thêm `self_hit_extra_penalty = -2.0`.
   * Cập nhật `--reward_profile SHAPED_V9` vào `AI/train_rl.py`.
2. **Công cụ trực quan hóa Heatmap (`AI/heatmap_viz.py`):**
   * Hỗ trợ đọc từ `Recordings/*.json` (`--from_recording`) hoặc chạy giả lập trực tiếp (`--matches N --launch_godot`) để xuất báo cáo HTML5 Canvas tương tác hiển thị **Heatmap di chuyển** và **Quỹ đạo/Heatmap đường đạn (kèm nảy tường)** trên bản đồ `1280×720`.

---

## 4. Lưu Ý Khi Tiếp Tục Train Trên PC Hiện Tại (RTX 4060 Ti)

* Cơ chế `_is_unsafe_shot()` và bất tử `1.0s` (`is_invincible`) làm thay đổi nhẹ nhịp giao tranh so với lúc train Nấc 0–3 trước đó.
* Khi train tiếp trên `best_rl_stage3_latest.pt`, dùng **`--reward_profile SHAPED_V9`** kèm **`--lr 1e-4 --entropy_start 0.008 --entropy_end 0.002`** (không reset optimizer) để giữ kỹ năng vượt tường và ép 2 xe chủ động tìm nhau.
