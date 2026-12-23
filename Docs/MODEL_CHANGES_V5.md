# Báo Cáo Thay Đổi & So Sánh — Đợt 5 (So Với Mốc `09a5fca` / `CHANGE_REPORT_V4.md`)

* **Mốc đối chiếu trước:** Commit `09a5fca` (`Docs/CHANGE_REPORT_V4.md` — `SHAPED_V9`, bảo vệ bắn dội 2 lần nảy, bất tử `1.0s`, BFS `agent_radius=34`).
* **Phạm vi thay đổi đợt này:** Xử lý dứt điểm 4 lỗi gốc phát hiện qua thực nghiệm trực tiếp và Heatmap: **(1) `WR = 0% / Timeout ~100%` khi chạy `8 envs @ 16x`**, **(2) xe kẹt góc tường khi xoay & 2 xe chồng lên nhau**, **(3) hai xe chơi trò bám đuôi nhau do thưởng tiến gần**, và **(4) tích hợp tự xuất Heatmap trực tiếp trong lúc train + đa kết nối cho `play_vs_rl.py`**.

---

## 1. Bảng So Sánh Trực Tiếp: Mốc `09a5fca` (Đợt 4) vs Hiện Tại (Đợt 5)

| Tiêu chí | Mốc trước (`09a5fca`) | Hiện tại (Đợt 5) | Tác động thực tế |
| :--- | :--- | :--- | :--- |
| **Đồng bộ Godot khi PPO Update (`train_rl.py`, `ai_network_controller.gd`)** | Godot vẫn chạy vật lý tự do trong lúc Python chạy PPO backprop (`1.5s × 16x = 24s` game time) → 2 xe đâm 4 góc tường & hết giờ (`WR = 0%`, `TO ≈ 100%`) | Gửi gói điều khiển `{"pause": true/false}` đóng băng `SceneTree` trong lúc tính GAE/PPO (`process_mode = PROCESS_MODE_ALWAYS` trên `AINetworkController`) | **`WR` nhảy từ `0%` → `52% – 68%`**, **`TO` (Timeout) tụt từ `~100%` → `0% – 2%`**, triệt tiêu hoàn toàn ván chết oan do lag update. |
| **Collider thân xe & va chạm 2 xe (`Scenes/player.tscn`, `level.gd`)** | `RectangleShape2D (50×50)` (xoay 45° góc nhọn phình `35.4px` đâm lún tường gây kẹt cứng) + `collision_mask = 2` (2 xe đi xuyên / chồng lên nhau) | Đổi sang **`CircleShape2D (radius = 25.0)`** + **`collision_mask = 3`** (`Layer 1 | Layer 2`), chỉnh BFS `agent_radius = 30.0` | **Hết 100% kẹt góc khi xoay sát tường** và **2 xe không còn chồng lên nhau**. |
| **Cơ chế tính điểm chống bám đuôi (`SHAPED_V10`)** | `SHAPED_V9` vẫn thưởng tiến gần kể cả khi đã có `LOS`, không phạt dí quá sát `< 140px` → 2 xe hay bám đuôi xoay vòng | Thêm **`SHAPED_V10`** *(giữ nguyên `V1 → V9`)*: `approach_only_without_los = true` (`> 340px`), phạt quá gần `< 140px` (**`-0.025/bước`**), thưởng giữ cự ly đẹp `180–420px` có `LOS` (**`+0.012/bước`**) | AI vòng tường tìm địch khi khuất, hễ thấy địch là giữ cự ly bắn chuẩn thay vì dí sát mặt. |
| **Vá lỗi bất tử `1.0s` (`bullet.gd`, `level.gd`)** | `bullet.gd` vẫn cộng `+4.0/+5.5` khi bắn trúng xe đang bất tử; `reset_round()` quên gọi `reset_invincibility()`; sàn timeout động chỉ `20s` | Chỉ cộng thưởng bắn trúng khi mục tiêu `not is_dead and not is_invincible`; gọi `reset_invincibility()` mỗi khi `reset_round()`; nâng sàn timeout động lên `max(35.0, dist/65 + 22)` | Chặn farm điểm trên xe bất tử, đảm bảo đủ thời gian hoàn thành ván 3 HP. |
| **Phạt chặn bắn nguy hiểm (`ai_network_controller.gd`)** | Phạt cứng `blind_shot_penalty` (`-0.12`) mỗi tick khiến AI sợ bấm bắn | Hạ nhẹ còn `max(-0.05, blind_shot_penalty * 0.5)` | Vẫn bỏ thói quen xả đạn vào tường nhưng không làm AI sợ bóp cò khi an toàn. |
| **Auto-Heatmap trong lúc train (`train_rl.py`, `heatmap_viz.py`)** | Phải chạy riêng `heatmap_viz.py` sau khi train | Thêm `TrainingHeatmapTracker` (0 tốn thêm Godot): tự cập nhật `AI/heatmaps/heatmap_latest.html` mỗi `--heatmap_live_interval` vòng (mặc định `5`, atomic write) + lưu mốc `heatmap_iter_XXXX.html` mỗi `--heatmap_interval` vòng + hiển thị `TO:XX%` trên log | Mở sẵn 1 tab trình duyệt, bấm `Cmd+R` bất cứ lúc nào để theo dõi heatmap trực tiếp. |
| **Đấu thử & Mô phỏng (`play_vs_rl.py`, `sim_100_matches.py`, `heatmap_viz.py`)** | `play_vs_rl.py` chỉ nhận 1 socket (xe còn lại đứng yên khi cả 2 bật `ai_network_mode`); `sim_100_matches.py` & `heatmap_viz.py` đọc sai key `has_los_to_enemy` | Nâng `play_vs_rl.py` sang đa luồng (`threading` + `TCP_NODELAY`); thêm `--weights`, `--both_shoot`, `--port` cho `sim_100_matches.py`; sửa đúng key `nearest_enemy.has_los` và bắt lỗi ngắt kết nối sạch | Bấm `F5` trong Godot chạy mượt cả 2 xe AI tự đấu lẫn người vs AI. |
| **Độ phủ Unit Test** | `26/26` PASS | **`27/27` PASS** (`0.137s`) | Thêm `test_training_heatmap_tracker_records_and_exports`. |

---

## 2. Kết Quả Kiểm Chứng Thực Tế

* **Biên dịch & kiểm thử:**
  * `python3 -m py_compile AI/*.py AI/tests/*.py`: **0 lỗi**.
  * `Godot --headless --quit Scenes/level.tscn -- --reward-profile=SHAPED_V10`: **0 lỗi, 0 cảnh báo**.
  * `python3 -m unittest discover -s AI/tests -v`: **`27/27` PASS (`0.137s`)**.
* **Checkpoint mới train trên MacBook Air M1 (sau khi vá):**
  * **`checkpoints/best_rl_stage3_v9.pt`** *(Iter 537, `SHAPED_V9`, `v3` 90 chiều)*: `WR = 58%`, `TO = 2%`, `mean_reward = +0.76`, Probe **`4/4` hướng phân biệt**, `shoot_p(LOS+aim) = 0.576` vs `shoot_p(no_LOS) = 0.315`.
  * **`checkpoints/best_rl_stage3_v10.pt`** *(Iter 549, `SHAPED_V10`, `v3` 90 chiều)*: **`WR = 68%`**, **`mean_reward = +2.24`**, Probe **`4/4` hướng phân biệt**, `shoot_p(LOS+aim) = 0.483` vs `shoot_p(no_LOS) = 0.287`.

---

## 3. Chi Tiết Các File Thay Đổi Trong Đợt 5

1. **[Scenes/player.tscn](file:///Users/giabao/Desktop/GitHub/TankArena/Scenes/player.tscn)**: Đổi collider sang `CircleShape2D (r=25.0)` và `collision_mask = 3`.
2. **[Scripts/reward_profiles.gd](file:///Users/giabao/Desktop/GitHub/TankArena/Scripts/reward_profiles.gd)**: Thêm `SHAPED_V10` (chống bám đuôi + thưởng cự ly bắn chuẩn).
3. **[Scripts/ai_network_controller.gd](file:///Users/giabao/Desktop/GitHub/TankArena/Scripts/ai_network_controller.gd)**: Hỗ trợ `{"pause": true/false}` (`PROCESS_MODE_ALWAYS`), logic shaping `SHAPED_V10`, giảm nhẹ phạt blocked unsafe shot.
4. **[Scripts/bullet.gd](file:///Users/giabao/Desktop/GitHub/TankArena/Scripts/bullet.gd)**: Không cộng thưởng bắn trúng nếu mục tiêu đang bất tử/đã chết.
5. **[Scripts/level.gd](file:///Users/giabao/Desktop/GitHub/TankArena/Scripts/level.gd)**: Gọi `reset_invincibility()` trong `reset_round()`, chỉnh `agent_radius = 30.0`, nâng sàn timeout động lên `35s`.
6. **[AI/train_rl.py](file:///Users/giabao/Desktop/GitHub/TankArena/AI/train_rl.py)**: Thêm `broadcast_pause()`, `TrainingHeatmapTracker` (`--heatmap_dir`, `--heatmap_interval`, `--heatmap_live_interval`), hiển thị `TO:XX%`, hỗ trợ `--reward_profile SHAPED_V10`.
7. **[AI/heatmap_viz.py](file:///Users/giabao/Desktop/GitHub/TankArena/AI/heatmap_viz.py)**: Atomic write khi xuất HTML (`quiet` option), sửa key `nearest_enemy.has_los`, bắt lỗi ngắt kết nối sạch.
8. **[AI/play_vs_rl.py](file:///Users/giabao/Desktop/GitHub/TankArena/AI/play_vs_rl.py)** & **[AI/sim_100_matches.py](file:///Users/giabao/Desktop/GitHub/TankArena/AI/sim_100_matches.py)**: Đa kết nối (`threading`), hỗ trợ `--weights`/`--both_shoot`/`--port`, sửa key `nearest_enemy.has_los`.
9. **[AI/tests/test_stages_and_pipeline.py](file:///Users/giabao/Desktop/GitHub/TankArena/AI/tests/test_stages_and_pipeline.py)** & **[README.md](file:///Users/giabao/Desktop/GitHub/TankArena/README.md)**: Bổ sung unit test heatmap tracker và đồng bộ tài liệu.
