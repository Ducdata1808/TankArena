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

## 4. Bản Vá Chống Ôm Góc Tường & Tự Dính Đạn Nảy Tường (Sau Phân Tích Heatmap 20 Trận)

Qua phân tích định lượng heatmap 20 trận Self-Play trên `best_rl_stage3.pt`, phát hiện P1/P2 ôm sát tường `< 65px` tới **`58.7% / 51.5%`** thời gian (tập trung tại góc vuông `(400..480, 0..80)` và đầu tường `(320..400, 480)`), với **`64.8% / 66.7%`** phát bắn có tia nảy 1–2 lần quét ngang vùng `< 65px` quanh người bắn. Đã vá triệt để 3 điểm gốc:

1. **Sửa bán kính & cắt góc BFS (`Scripts/path_distance_grid.gd`, `Scripts/level.gd`):**
   * Nâng `agent_radius` từ `18.0` → **`34.0`** cho khớp thân xe `50×50` (bán kính góc chéo `35.4px`).
   * Bổ sung `_has_blocked_in_box()` trong `get_next_path_direction()`: chỉ nhìn trước ô thứ 2 nếu không cắt chéo qua ô tường.
2. **Nâng cấp `_is_unsafe_shot()` 2 lần nảy + Phạt PPO (`Scripts/ai_network_controller.gd`):**
   * Mô phỏng tối đa **2 lần nảy tường** xuất phát từ **`Muzzle` (+38px)** trong tầm `680px` (`min_wall_shoot_distance = 95.0`, `block_back_reflection_cos = -0.82`, `self_ricochet_danger_radius = 54.0`).
   * Chặn cả trường hợp đầu nòng áp sát tường, phản xạ góc vuông 90° (2 lần nảy), và tia phản xạ cắt vào vị trí hiện tại hoặc vị trí dự đoán của xe theo `player.velocity`.
   * Thêm `_apply_blocked_unsafe_shot_penalty()`: phạt `blind_shot_penalty` khi AI cố tình ra lệnh bắn nguy hiểm bị chặn để PPO học bỏ thói quen xả đạn vào tường.
3. **Chuẩn hóa đo phát bắn thực tế (`AI/heatmap_viz.py`):**
   * Chỉ ghi nhận đường đạn khi lượng đạn thực sự giảm trong Godot (`ammo < last_ammo`).
   * **Kết quả đối chiếu 20 trận sau vá (cùng checkpoint `best_rl_stage3.pt`):** số phát bắn thực tế giảm từ `344 / 363` → **`156 / 153`**; số phát dội gần người bắn (`< 65px`) giảm gần **4 lần** từ `223 / 242` (`64.8% / 66.7%`) → **`59 / 55` (`37.8% / 35.9%`)**; unit tests **`26/26` PASS**.

---

## 5. Lưu Ý Khi Tiếp Tục Train Trên PC Hiện Tại (RTX 4060 Ti)

* Cơ chế `_is_unsafe_shot()` và bất tử `1.0s` (`is_invincible`) làm thay đổi nhịp giao tranh so với lúc train Nấc 0–3 trước đó.
* Kiểm tra Probe cho thấy `best_rl_stage3.pt` (`iter 2030`, train trước bản vá) bị mode collapse xuống `1/4` hướng (`Điểm TB Stage 3 = +1.38`), trong khi **`checkpoints/best_rl_stage1.pt`** vẫn giữ nguyên **`4/4` hướng phân biệt** (`shoot_p(no_LOS) = 0.426`, `Điểm TB Stage 3 = +10.32`).
* Khuyến nghị **Warm-Start lại từ `checkpoints/best_rl_stage1.pt` lên `v3` (`--obs_version v3 --frame_stack 3`)** với **`--reward_profile SHAPED_V9`**, `--lr 1.5e-4 --lr_final 3e-5 --entropy_start 0.012 --entropy_end 0.003` và lưu sang `checkpoints/best_rl_stage3_v9.pt`.
