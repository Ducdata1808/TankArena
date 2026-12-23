# Báo Cáo Thay Đổi & So Sánh — Đợt 3 (So Với Báo Cáo Đợt 2 `CHANGE_REPORT_V2.md`)

* **Mốc đối chiếu trước:** `Docs/CHANGE_REPORT_V2.md` (`discrete_sep` 256×256 + `v2` 30 chiều + `SHAPED_V6` + Multi-Env PPO + `18/18` unit tests).
* **Phạm vi thay đổi đợt này:** Hoàn thiện toàn bộ lộ trình **Nấc 1 → Nấc 4** (`SHAPED_V7/V8`, Self-Play + Opponent Pool, Frame Stacking `v3` 90 chiều + Warm-Start bảo toàn hành vi, Đa bản đồ/Spawn tổng quát, Đánh giá kiểm chuẩn & Đóng gói 3 độ khó) cùng **bộ điều phối tự động nối tiếp sau mốc 300 vòng** (`AI/run_training_pipeline.py`).

---

## 1. Bảng So Sánh Trực Tiếp: Đợt 2 vs Đợt 3

| Tiêu chí | Đợt 2 (`CHANGE_REPORT_V2.md`) | Đợt 3 (Hiện tại) | Tác động thực tế |
| :--- | :--- | :--- | :--- |
| **Hệ sinh thái Reward (`reward_profiles.gd`)** | `LEGACY_V1 → SHAPED_V6` | Thêm **`SHAPED_V7`** *(đạn nảy tường `+5.5`, phạt bắn mù `-0.12` khi `ammo ≥ 3`)* và **`SHAPED_V8`** *(giảm shaping ~40% cho Self-Play)* + CLI `--reward-profile=` | Mở khóa học bắn đạn nảy tường ở Nấc 1 và chuyển trọng tâm về thắng/thua thuần ở Self-Play Nấc 2/3 mà không sửa profile cũ. |
| **Điều khiển Curriculum (`train_rl.py`)** | Cố định từ Stage 0 với ngưỡng `+12 / +15 / +18`; chỉ lưu `best` theo điểm TB | Thêm **`--start_stage`**, **`--curriculum_thresholds`** *(vd: `6.0,10.0,14.0`)*, **`--reset_optimizer`**, lưu `best` theo Stage cao nhất + **`*_latest.pt`** + **`--metrics_path`** | Tránh kẹt ở Stage 0 khi điểm TB dao động `+5..+10`; model Stage cao không bị mất khi điểm tạm giảm lúc lên độ khó. |
| **Đối thủ huấn luyện (Nấc 2 Self-Play)** | Chỉ đấu với Bot luật cứng (`sparring_bot_mode`) | Thêm **`--self_play`** (2 socket/env cho cả `Player 1` & `Player 2`) + **`OpponentPoolManager`** (`checkpoints/pool/`, 80% bản gần / 20% bản cũ, hỗ trợ đối thủ đa thế hệ `v2`/`v3`) + đo **`Win-Rate`** từng vòng | Thoát trần kỹ năng của Bot luật cứng, chống quên bài bằng pool lịch sử, đo tiến bộ khách quan bằng `Win-Rate`. |
| **Không gian quan sát & Trí nhớ (Nấc 3)** | `v2` (30 chiều — chỉ 1 khung hiện tại) | Thêm **`v3` Frame Stacking (`30 × 3 = 90` chiều)** qua `FrameStacker` + **`expand_v2_state_dict_to_v3()`** (Warm-Start bảo toàn 100% hành vi từ `v2`) | AI đọc được vận tốc địch & quỹ đạo đạn nảy tường ngay từ Nấc 3 mà không phải train lại từ con số 0. |
| **Đa bản đồ & Spawn (`path_distance_grid.gd`, `level.gd`)** | Hằng số cứng `32×18` (`1280×720`), spawn theo 2 vùng chữ nhật cố định, timeout cố định | Lưới BFS tự tính theo kích thước `Background`, thêm `_walkable_cells` + **`sample_spawn_pair()`** (`--general-spawn`), **timeout động theo đường đi BFS** (`--dynamic-timeout`), đồng bộ `arena_size` sang `RadarSensor` | Sẵn sàng mở rộng sang map lớn (`1920×1080`, `2560×1440`...) và bố cục tường bất kỳ. |
| **Đánh giá & Đóng gói độ khó (Nấc 4)** | Chưa có script đánh giá chuẩn hóa và chế độ độ khó | Thêm **[AI/eval_rl.py](file:///Users/giabao/Desktop/GitHub/TankArena/AI/eval_rl.py)** *(Probe 6 tình huống + Đấu kiểm chuẩn Bot Stage 0..3)* và chế độ **`--difficulty easy\|medium\|hard`** (`temperature` + `Models/ai_difficulties.json`) trong [AI/play_vs_rl.py](file:///Users/giabao/Desktop/GitHub/TankArena/AI/play_vs_rl.py) | Đo `Win-Rate` khách quan sau mỗi nấc và đóng gói 3 độ khó sẵn sàng chơi ngay. |
| **Tự động hóa sau mốc 300 vòng** | Phải tự canh & gõ tay từng lệnh | Thêm **[AI/run_training_pipeline.py](file:///Users/giabao/Desktop/GitHub/TankArena/AI/run_training_pipeline.py)** với `--wait_for_port 11000`, cổng kiểm chuẩn tự retry Nấc 1 nếu `< 65% WR`, chia chặng Nấc 2, lưu trạng thái resume `pipeline_state.json` | Bật 1 lệnh duy nhất: tự đợi Nấc 0 xong, hậu kiểm, chạy nối tiếp Nấc 1 → Nấc 4 và tự resume nếu bị gián đoạn. |
| **Độ phủ Unit Test** | `18/18` PASS (`0.110s`) | **`25/25` PASS** (`0.145s`) | Bổ sung 7 bộ test mới cho `FrameStacker`, `v2 → v3` Warm-Start (`atol=1e-5`), `OpponentPoolManager` đa thế hệ, `eval_rl`, `temperature`, pipeline & đóng gói độ khó. |

---

## 2. Chi Tiết Các File Thay Đổi & Bổ Sung Trong Đợt 3

### Phía Game Engine (`Scripts/`)
1. **[Scripts/reward_profiles.gd](file:///Users/giabao/Desktop/GitHub/TankArena/Scripts/reward_profiles.gd)**: Thêm `SHAPED_V7`, `SHAPED_V8` và `parse_profile_name()`; giữ nguyên tuyệt đối `LEGACY_V1 → SHAPED_V6`.
2. **[Scripts/bullet.gd](file:///Users/giabao/Desktop/GitHub/TankArena/Scripts/bullet.gd)**: Dùng `ricochet_hit_bonus` (`+5.5` ở V7/V8) khi `target != shooter` và `bounces >= 1`.
3. **[Scripts/ai_network_controller.gd](file:///Users/giabao/Desktop/GitHub/TankArena/Scripts/ai_network_controller.gd)**: Hỗ trợ phạt bắn mù theo lượng đạn trước khi bắn (`ammo_before_shot >= 3`), thêm `env_id` và `round_result` (`win/loss/timeout`) trong gói tin terminal.
4. **[Scripts/player.gd](file:///Users/giabao/Desktop/GitHub/TankArena/Scripts/player.gd)**: Hỗ trợ cờ CLI `--self-play` tự bật `ai_network_mode` cho `Player 1`.
5. **[Scripts/path_distance_grid.gd](file:///Users/giabao/Desktop/GitHub/TankArena/Scripts/path_distance_grid.gd)**: Bỏ hằng số cứng `GRID_W/GRID_H`, tự tính theo `arena_size`, lưu `_walkable_cells` và thêm `sample_spawn_pair()`.
6. **[Scripts/radar_sensor.gd](file:///Users/giabao/Desktop/GitHub/TankArena/Scripts/radar_sensor.gd)**: Chuẩn hóa `nav_dist` theo `arena_size` cho đa bản đồ.
7. **[Scripts/level.gd](file:///Users/giabao/Desktop/GitHub/TankArena/Scripts/level.gd)**: Đọc CLI `--reward-profile=`, `--self-play`, `--dynamic-timeout`, `--general-spawn`; đồng bộ `arena_size` từ `Background`; truyền `win/loss/timeout` vào `send_terminal_step()`; bảo vệ `p1.ai_network_mode` trong `apply_curriculum_stage()`.

### Phía Python AI & Tài Liệu (`AI/`, `Docs/`)
8. **[AI/dataset.py](file:///Users/giabao/Desktop/GitHub/TankArena/AI/dataset.py)**: Thêm `FEATURE_DIM_V3 = 90`, hỗ trợ `obs_version="v3"` và lớp `FrameStacker`.
9. **[AI/rl_model.py](file:///Users/giabao/Desktop/GitHub/TankArena/AI/rl_model.py)**: Thêm `expand_v2_state_dict_to_v3()` (mở rộng lớp đầu vào bảo toàn chính xác policy & value) và tham số `temperature` trong `get_action()`.
10. **[AI/train_rl.py](file:///Users/giabao/Desktop/GitHub/TankArena/AI/train_rl.py)**: Bổ sung toàn bộ hỗ trợ Nấc 1–3 (`--reward_profile`, `--start_stage`, `--curriculum_thresholds`, `--reset_optimizer`, `--self_play`, `OpponentPoolManager`, `--obs_version v3`, `--frame_stack`, `--dynamic_timeout`, `--general_spawn`, lưu `*_latest.pt` và JSON metrics).
11. **[AI/eval_rl.py](file:///Users/giabao/Desktop/GitHub/TankArena/AI/eval_rl.py)** *(mới)*: Công cụ kiểm tra hành vi 6 tình huống (`--probe_only`) và đấu kiểm chuẩn thực tế Godot headless đối đầu Bot Stage `0..3`.
12. **[AI/play_vs_rl.py](file:///Users/giabao/Desktop/GitHub/TankArena/AI/play_vs_rl.py)**: Hỗ trợ `v3` `FrameStacker`, `--temperature`, `--stochastic`, `--port`, và `--difficulty easy|medium|hard` từ `Models/ai_difficulties.json`.
13. **[AI/run_training_pipeline.py](file:///Users/giabao/Desktop/GitHub/TankArena/AI/run_training_pipeline.py)** *(mới)*: Bộ điều phối tự động chờ Nấc 0 xong (`--wait_for_port 11000`), hậu kiểm, chạy nối tiếp Nấc 1 → Nấc 4 với cổng kiểm chuẩn & khả năng resume.
14. **[AI/tests/test_stages_and_pipeline.py](file:///Users/giabao/Desktop/GitHub/TankArena/AI/tests/test_stages_and_pipeline.py)** *(mới)*: 7 bộ unit test cho Nấc 1–4 và bộ điều phối pipeline.
15. **[Docs/AI_TRAINING_STAGES_AND_REWARDS.md](file:///Users/giabao/Desktop/GitHub/TankArena/Docs/AI_TRAINING_STAGES_AND_REWARDS.md)**: Cập nhật bảng 8 Reward Profiles (`V1 → V8`), chiến lược tự động sau mốc 300, bảng lệnh và checklist tiến độ.

---

## 3. Kiểm Chứng & Lệnh Chạy Nhanh

* **Kiểm tra Nấc 0 hiện tại (`best_rl_sep.pt`, Iter 291/300):** `mean_reward = +5.62`, Probe 6 tình huống đạt **`4/4` hướng phân biệt**, `shoot_p(LOS+aim) = 0.583`.
* **Unit test:** `python3 -m unittest discover -s AI/tests -v` → **`25/25` PASS (`0.145s`)**.
* **Dry-run pipeline:** `python3 AI/run_training_pipeline.py --profile m1 --num_envs 4 --dry_run` → sinh đầy đủ chuỗi lệnh `0_verify → 1 → 2 (2 chặng) → 3 → 4`.

```bash
# Chạy tự động nối tiếp ngay khi Nấc 0 (300 vòng) kết thúc trên cổng 11000:
cd AI
python3 run_training_pipeline.py --profile m1 --num_envs 4 --time_scale 12.0 --stage2_time_scale 10.0 --wait_for_port 11000
```
