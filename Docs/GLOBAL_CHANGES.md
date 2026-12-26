# Tổng Hợp Thay Đổi Toàn Cục — Tank Arena (Đợt Cải Tiến Hệ Thống, Bản Đồ, Sensor & AI)

> **Phạm vi tài liệu:** Ghi lại toàn bộ thay đổi **toàn cục** (Godot Engine, vật lý điều khiển, 6 bản đồ mới, cảm biến Radar Egocentric, hệ thống Reward 3 Vòng Tròn `SHAPED_V11 → SHAPED_V13`, sửa lỗi gốc, pipeline train đa bản đồ & trực quan hóa Heatmap 7 map) so với mốc commit `692251b` / `GLOBAL_HANDOFF_V1.md`.

---

## 1. Bản Đồ & Đường Đi Đa Địa Hình (`Scenes/Maps/`, `Scripts/path_distance_grid.gd`, `Scripts/level.gd`)

* **Tạo mới 6 bản đồ chiến thuật (`1280×720`, đối xứng cho Self-Play):**
  * [Scenes/Maps/map_cross.tscn](file:///Users/giabao/Desktop/GitHub/TankArena/Scenes/Maps/map_cross.tscn): Chữ thập mở tâm (`+`), luyện rình góc và đạn nảy chéo.
  * [Scenes/Maps/map_pillars.tscn](file:///Users/giabao/Desktop/GitHub/TankArena/Scenes/Maps/map_pillars.tscn): 4 trụ cột đối xứng + tấm chắn giữa, luyện kiting & 3 vòng tròn.
  * [Scenes/Maps/map_corridors.tscn](file:///Users/giabao/Desktop/GitHub/TankArena/Scenes/Maps/map_corridors.tscn): Hành lang ngang-dọc & vách chắn 2 bên.
  * [Scenes/Maps/map_open_cover.tscn](file:///Users/giabao/Desktop/GitHub/TankArena/Scenes/Maps/map_open_cover.tscn): Đấu trường mở với 2 khiên nghiêng `30°`.
  * [Scenes/Maps/map_maze_labyrinth.tscn](file:///Users/giabao/Desktop/GitHub/TankArena/Scenes/Maps/map_maze_labyrinth.tscn): Mê cung 19 đoạn tường ngắn (`≤ 160 px`) nhiều cửa thông (`130–160 px`).
  * [Scenes/Maps/map_maze_zigzag.tscn](file:///Users/giabao/Desktop/GitHub/TankArena/Scenes/Maps/map_maze_zigzag.tscn): Mê cung zigzag 15 đoạn tường ngắn kết hợp 3 tấm phản xạ chéo `45°`.
* **Chống spawn kẹt góc ([Scripts/path_distance_grid.gd](file:///Users/giabao/Desktop/GitHub/TankArena/Scripts/path_distance_grid.gd)):**
  * Lọc riêng `_open_spawn_cells` (chỉ chọn ô có `≥ 5/8` ô lân cận trống) cho `sample_spawn_pair()` để không sinh xe vào góc chữ L hẹp đầu ván.
* **Bật mặc định Random Spawn tổng quát ([Scripts/level.gd](file:///Users/giabao/Desktop/GitHub/TankArena/Scripts/level.gd)):**
  * Đặt `use_general_random_spawn = true` mặc định.

---

## 2. Cảm Biến Radar & Đồng Bộ Hệ Tọa Độ (`Scripts/radar_sensor.gd`)

* **Chuyển toàn bộ vector `v2/v3` (`30/90` chiều) sang hệ tọa độ gắn mũi xe (Egocentric) khi `tank_controls = true`:**
  * **16 tia tường xoay theo mũi xe:** Tia `i = 0` luôn hướng thẳng trước mũi xe. Riêng tia tiến (`i = 0`) và lùi (`i = 8`) quét kèm **2 vai xe (`±19 px`)** lấy `min` để cảm nhận đúng bề rộng thân xe tròn `r = 25 px`, tránh mắc vai vào đầu tường mỏng `20 px`.
  * **Chuẩn hóa đồng nhất `feats[22..23]`:** Dùng vector đơn vị `(cos Δθ, sin Δθ) ∈ [-1, +1]` cho cả khi thấy địch (`LOS = 1`) lẫn dẫn đường BFS (`LOS = 0`).
  * **Tín hiệu 3 Vòng Tròn (`feats[26]`):** Truyền trực tiếp trạng thái vòng (`-1.0` Vòng 1 nguy hiểm, `0.0` Vòng 2, `+0.5` Vòng 3, `+1.0` ngoài tầm/khuất tường).
  * **Phát hiện góc chữ L tổng quát (`last_corner_enclosed`):** Kiểm tra 4 nhóm tia Trước/Phải/Sau/Trái; nếu 2 hướng vuông góc liền kề bị khóa `< 72 px` sẽ đánh dấu kẹt góc ở bất kỳ đâu trên bản đồ.
  * **Vẽ 3 vòng tròn Debug (`draw_tactical_rings`):** Hiển thị trực quan 3 vòng Đỏ / Xanh lá / Xanh dương quanh xe khi bật `show_radar_debug = true`.

---

## 3. Vật Lý Điều Khiển, Sửa Lỗi Gốc & Chống Kẹt (`Scripts/player.gd`, `Scripts/ai_network_controller.gd`)

* **Làm mượt điều khiển & tăng nhẹ độ linh hoạt xe tăng ([Scripts/player.gd](file:///Users/giabao/Desktop/GitHub/TankArena/Scripts/player.gd)):**
  * Nâng tốc độ Tiến `220 → 245 px/s`, tỉ lệ số Lùi `0.60 → 0.72` (`132 → 176.4 px/s`, `@export var reverse_speed_ratio`), tốc độ xoay `4.5 → 4.6 rad/s`, gia tốc/phanh `move_accel = 1250.0`, `move_decel = 1550.0`.
  * **Sửa Sparring Bot (`_get_sparring_bot_dir`):** Quy đổi hướng mục tiêu & dẫn đường BFS sang lệnh `(steer_x, throttle_y)` chuẩn `tank_controls = true` (trước đó bot bị xoay tròn tại chỗ).
  * **Chặn đạn xuyên tường mỏng khi áp sát (`shoot()`):** Raycast từ tâm xe tới `Muzzle (38 px)` trên Layer 2 trước khi sinh đạn.
  * Đặt `recording_enabled = false` mặc định để tránh ghi đè file `Recordings/` khi chơi thử.
* **Điều phối mạng & bảo vệ bắn ([Scripts/ai_network_controller.gd](file:///Users/giabao/Desktop/GitHub/TankArena/Scripts/ai_network_controller.gd)):**
  * Tinh chỉnh nhịp gửi/nhận từ `0.12s` → **`0.08s` (`12.5 Hz`)**.
  * **Sửa `_is_unsafe_shot()`:** Mở khóa bắn khi địch ở trong nón ngắm `≤ 12°` có `LOS` gần hơn tường; chỉ chặn dội ngược vuông góc khi tường gần `< 190 px`; thu gọn tầm kiểm tra tự dính đạn về `340 px` (hết lỗi đứng đơ không dám bắn trong hành lang).
  * **Chống bắn sau khi chết (`Corpse Shooting`) & tự cày điểm né đạn:** Chặn `shoot` khi `player.is_dead` hoặc `get_tree().paused`; bỏ qua đạn do chính mình mới bắn (`bounces == 0`) khi tính `dodge_bullet_reward`.
  * **Thoát góc chữ L ở Vòng 1:** Tắt thưởng lùi / phạt tiến trong Vòng 1 khi `last_corner_enclosed == true` hoặc lưng sát tường `< 75 px`.

---

## 4. Tiến Hóa Hệ Thống Reward 3 Vòng Tròn (`Scripts/reward_profiles.gd`)

*(Bảo tồn toàn bộ `LEGACY_V1 → SHAPED_V10`, mở rộng 3 thế hệ mới cho `tank_controls = true`)*:

* **`SHAPED_V11`:** Giới thiệu **3 Vòng Tròn Chiến Thuật** (`160 / 180–420 / 720 px`), ma trận thưởng bắn theo vòng (giữ 2 viên dự phòng ở Vòng 3) và miễn `stuck_penalty` khi xoay nòng tại chỗ.
* **`SHAPED_V12`:** Cắt sạch thưởng đứng đơ thụ động (`ring2/ring3_position = 0.0`, `aim_reward = 0.002 < |time_penalty| = 0.003`), giảm nửa phạt tĩnh khớp nhịp `0.08s`, xóa bẫy cài số lùi, thêm phạt đứng im khi bị đạn lao tới (`-0.025`) hoặc ở Vòng 1 (`-0.020`).
* **`SHAPED_V13`:**
  * Thu gọn bán kính khớp hành lang mê cung: **Vòng 1 `< 115 px`**, **Vòng 2 `130 – 300 px`**, **Vòng 3 `300 – 500 px`**.
  * Kéo tấn công chủ động khi địch xa `> 320 px` (`approach_combat_range_px = 240.0`, `+0.004/px`), thưởng vừa chạy vừa bắn Vòng 2 (`+0.004`), phạt cố thủ vùng bán kính `65 px` quá `22` bước (`-0.015`), kết hợp phát hiện góc chữ L tổng quát.
* **`SHAPED_V14` (Cấu hình theo key cho Radar & Controller — xem chi tiết [MODEL_CHANGES_V6.md](MODEL_CHANGES_V6.md)):**
  * Tính lại 3 vòng theo phân vị LOS 7 map: **Vòng 1 `< 135 px`**, đệm `135–155 px`, **Vòng 2 `155–380 px`**, **Vòng 3 `380–560 px`**, kéo áp sát khi có LOS chỉ bật `> 460 px`.
  * `radar_sensor.gd` đọc động `radar_shoulder_offset_px` (`24 px` ở V14, giữ `19 px` ở V13 trở về trước); `ai_network_controller.gd` bổ sung cơ chế bật theo cfg: chống trượt tường (`combat_strafe_requires_wall_free`, phạt tì tường lũy tiến), miễn phạt lùi/BFS khi kẹt, phễu ngắm góc trúng thật $\arcsin(28/d)$, giảm thưởng bắn tại chỗ và `aim_snap_assist` 60Hz.

---

## 5. Công Cụ Huấn Luyện, Đánh Giá & Heatmap (`AI/`)

* **[AI/train_rl.py](file:///Users/giabao/Desktop/GitHub/TankArena/AI/train_rl.py):**
  * Thêm cờ `--scenes` (`all` hoặc danh sách map) chạy song song đa bản đồ trên nhiều tiến trình Godot.
  * Đặt mặc định `--gamma 0.993`; thêm khóa `--curriculum_min_wr 0.60` (đủ cả điểm lẫn Win-Rate mới lên Stage); sửa lỗi không gửi `curriculum_stage` khi dùng `--start_stage` đơn lẻ.
  * Nâng cấp `TrainingHeatmapTracker` tự tách dữ liệu & vẽ đúng tường thật của từng map, xuất Dashboard 7 tab (`heatmap_latest.html`, `heatmap_iter_XXXX.html`), từng file map (`maps/heatmap_<map>.html`) và lịch sử JSON (`summary_history.json`).
  * Không gửi lệnh `shoot: true` ở bước `done == true`.
* **[AI/heatmap_viz.py](file:///Users/giabao/Desktop/GitHub/TankArena/AI/heatmap_viz.py):**
  * Thêm `parse_walls_from_tscn()` & `raycast_segment_obb()` đọc chính xác tường & tường xoay góc từ file `.tscn`.
  * Thêm chế độ `--all_maps` xuất Heatmap cho 7 bản đồ + Dashboard tổng hợp `heatmap_all_7_maps.html`.
* **[AI/rl_model.py](file:///Users/giabao/Desktop/GitHub/TankArena/AI/rl_model.py), [AI/eval_rl.py](file:///Users/giabao/Desktop/GitHub/TankArena/AI/eval_rl.py), [AI/play_vs_rl.py](file:///Users/giabao/Desktop/GitHub/TankArena/AI/play_vs_rl.py):**
  * Không chia `shoot_logits` theo `temperature < 1.0` trong `rl_model.py` (tránh bóp nghẹt xác suất bắn).
  * Cập nhật `--probe_only` trong `eval_rl.py` theo hệ Egocentric đơn vị.
  * Chặn `play_vs_rl.py` gửi lệnh bắn ở bước `done == true`.

---

## 6. Kiểm Chứng Hiện Tại

* **Unit Tests ([AI/tests/](file:///Users/giabao/Desktop/GitHub/TankArena/AI/tests)):** **`31/31` PASS** (`0.138s`, bổ sung `Pool Quality Gate`).
* **Godot `4.7.2` Headless trên cả 7 bản đồ (`SHAPED_V15`, `SHAPED_V14` & `SHAPED_V13`):** **0 lỗi, 0 cảnh báo**.
