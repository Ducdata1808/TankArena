# Báo Cáo Thay Đổi Mô Hình & Reward — Đợt 6 (`SHAPED_V14`: Chống Trượt Tường, Khóa Tâm Đạn Đạo & 3 Vòng Chuẩn 7 Map)

> **Mốc nền (Baseline):** Checkpoint `AI/checkpoints/best_rl_v13_attack_v3.pt` (Iter 1935, `SHAPED_V13`, `v3` 90 chiều, Self-Play 7 map):
> - Đấu thực tế 30 ván vs Stage 3 Bot: **`53.3%` WR** (`16W/14L/0T`), `Điểm TB = +5.50`, `TB bước = 49.4`.
> - Probe 6 tình huống: `4-hướng = 3/4`, `shoot_p(LOS+aim) = 0.965`, `shoot_p(no_LOS) = 0.018`.

---

## 1. Năm Lỗi Hành Vi & Nguyên Nhân Gốc Đã Xác Định

1. **Kẹt vào mũi góc ngoài của tường chữ L (`map_maze_labyrinth`):**
   - Thân xe tròn có bán kính vật lý `25 px` (`Scenes/player.tscn`), nhưng 2 tia vai của `radar_sensor.gd` chỉ đặt lệch `±19 px` → còn khe mù `6 px` ở rìa thân xe móc vào đầu tường mỏng `20 px`.
   - Khi đang chạm tường ở trạng thái khuất LOS hoặc địch xa `> 180 px`, hành động cài số Lùi để gỡ kẹt vẫn bị trừ `unnecessary_reverse_penalty (-0.005)` và trừ điểm tiến gần BFS.
2. **Trượt/trôi men theo tường sau khi thấy địch (`move_and_slide` Exploit):**
   - Với `tank_controls = true`, khi thân xe tì xiên `30°–60°` vào tường và bấm Tiến/Lùi, `CharacterBody2D.move_and_slide()` chiếu vận tốc lên mặt tường (`110–180 px/s`) giúp xe trôi ngang mà không lệch nòng ngắm.
   - Ở `SHAPED_V13`, `combat_strafe_reward (+0.004)` chỉ kiểm tra `velocity.length() >= 90` mà không kiểm tra `not _is_touching_wall()`, trong khi `wall_collision_penalty (-0.012)` là hằng số phẳng không tăng dần theo thời gian tì tường.
   - `approach_pull_dist_px = 320 px` quá ngắn so với phân vị LOS thực tế của 7 map, khiến xe vừa ló qua đầu tường ở tầm `330–460 px` lập tức bị lực kéo ép ủi chéo vào mép tường.
3. **Đứng yên một chỗ xả đạn ("lô cốt"):**
   - Thưởng bắn phẳng `ring2_aimed_shot_reward = +0.30` quá lớn so với chênh lệch giữa đứng yên (`-0.016`) và di chuyển (`+0.004`), trong khi `camp_anchor_max_ticks = 22` (~1.76s) kích hoạt quá muộn.
4. **Nòng dừng lệch `10°–18°` vẫn bắn trượt mục tiêu đứng yên:**
   - Bước xoay rời rạc mỗi nhịp `0.08s`: `rotation_speed × 0.08 = 4.5 × 0.08 = 0.36 rad ≈ 20.6°/bước`, lớn hơn nhiều so với nửa góc trúng thật ở tầm `250–300 px` (`arcsin(28/270) ≈ 0.104 rad ≈ 6.0°`) → bấm xoay là vọt lố qua tâm.
   - Phễu thưởng `ring2_aim_angle_rad = 0.32 rad` (`±18.3°`) thưởng phẳng `+0.30` như nhau từ `0°` đến `18.3°`, không tạo động lực chỉnh tâm về `0°`.
5. **Kích thước 3 Vòng `SHAPED_V13` (`115 / 130–300 / 500 px`) chưa khớp phân bố địa hình 7 map:**
   - Đo trực tiếp trên toàn bộ 7 file `.tscn` (`1280×720`):

| Bản đồ | Tường trong | Độ hở tường `p25 / p50` | Phân vị khoảng cách có LOS `p10 / p25 / p50 / p75 / p90` (px) |
| :--- | :---: | :---: | :---: |
| `level.tscn` | 2 | `75 / 104 px` | `126 / 188 / 289 / 426 / 543` |
| `map_corridors.tscn` | 4 | `60 / 75 px` | `111 / 213 / 352 / 543 / 771` |
| `map_cross.tscn` | 4 | `65 / 90 px` | `140 / 210 / 352 / 543 / 787` |
| `map_pillars.tscn` | 5 | `60 / 85 px` | `140 / 235 / 379 / 564 / 742` |
| `map_open_cover.tscn` | 2 | `75 / 110 px` | `140 / 235 / 391 / 561 / 768` |
| `map_maze_labyrinth.tscn` | 19 | `50 / 60 px` | `105 / 175 / 282 / 420 / 560` |
| `map_maze_zigzag.tscn` | 15 | `45 / 55 px` | `105 / 178 / 301 / 456 / 643` |
| **Tổng hợp 7 map** | — | — | **`p10=126` \| `p20=178` \| `p50=346` \| `p70=470` \| `p85=620`** |

---

## 2. Thay Đổi Trong `SHAPED_V14` (Bảo Toàn 100% `LEGACY_V1 → SHAPED_V13`)

Tất cả cơ chế mới trong `Scripts/radar_sensor.gd` và `Scripts/ai_network_controller.gd` đều được điều khiển bởi key cấu hình của `Profile.SHAPED_V14` trong `Scripts/reward_profiles.gd` (mặc định tắt ở mọi profile cũ):

| Nhóm | `SHAPED_V13` | `SHAPED_V14` | Mục đích |
| :--- | :---: | :---: | :--- |
| **3 Vòng Chiến Thuật** | `115 / 130–300 / 500 px` | **`135 / 155–360 / 540 px`** *(BFS R1 `< 145`)* | Khớp ngưỡng né đạn (`~0.34s ≈ 135px`), vùng đệm `20px > 17.6px/bước`, ôm trọn dải LOS `p20–p80` của 7 map. |
| **Lực kéo áp sát (Approach)** | `pull=320`, `combat=240` | **`pull=360`, `combat=260`** *(khép kín vùng chết: `pull == ring2_max`, thuần thế năng BFS)* | Xóa vùng chết đứng nhìn nhau ở tầm trung-xa, bảo toàn thế năng tránh exploit cọ tường. |
| **Cảm biến bản thân (`feats[16..19]`)** | Tọa độ World-space `[x/W, y/H, cos θ, sin θ]` | **`ego_kinematic_self=true`**: `[v_fwd, v_lat, ang_vel, touching_wall]` *(vẫn 30/90 chiều)* | Bất biến 100% theo vị trí sân (hết học vẹt góc P1/P2) và có cảm giác trượt/chạm tường trực tiếp. |
| **Chống trượt tường** | Không kiểm tra tường khi strafe; phạt chạm phẳng `-0.012` | `combat_strafe_requires_wall_free=true` (`min_wall_px=36.0`); phạt chạm tường tăng dần sau `2` bước (`-0.005/bước`, tối đa `-0.030`) | Triệt tiêu exploit `move_and_slide()` trượt men tường ăn thưởng strafe. |
| **Gỡ kẹt góc & Mở xoay tại chỗ** | Tia vai `±19 px`; miễn xoay chỉ khi có LOS (4 bước); `_find_nearest_free_cell` ưu tiên góc trên-trái | `radar_shoulder_offset_px=24.0`; `reverse_exempt_when_stuck=true`; `pivot_turn_allow_nav=true` (`max=8` bước ~`0.64s`, áp dụng cả khi điều hướng BFS); `_find_nearest_free_cell` theo khoảng cách Euclid; **Random spawn ngay Ván 1** trong `level.gd` | Hết khe mù vai xe, hết spawn góc hẹp Ván 1, cho phép dừng xoay 90° qua ngã rẽ mê cung. |
| **Cân bằng bắn & Khóa tâm đạn đạo** | Phễu phẳng `±18.3°`, `ricochet=5.5`, `--resume` reset `entropy=0.025` | `ricochet_hit_bonus=4.0`; `ring2_aimed_shot=0.28`, phễu $\arcsin(45/d)$ (min `0.20 rad` ~`11.5°`), `near_miss=0.0`, phạt bắn mù đầy đạn `-0.05` / ít đạn `-0.14`, `aim_snap_assist=true`; `train_rl.py` tự hạ `entropy_start=0.008` khi `--resume` | Giữ `shoot_prob > 0.84` khi chạy deterministic (`play_vs_rl.py`) mà vẫn giữ `no_LOS ~2.5%`. |
| **Chống cố thủ nhẹ** | `camp_anchor_radius=65 / max_ticks=22` | `camp_anchor_radius=70 / max_ticks=18`, `combat_strafe=0.005` | Chống đứng ỳ lâu một chỗ mà không bóp nghẹt hành động xoay ngắm. |

---

## 3. Kiểm Chứng Tĩnh & Smoke Test Bản Sửa Sạch (Đã Xác Minh)

* **Unit Tests (`AI/tests/`):** `30/30 PASS` (`0.151s`).
* **Godot `4.7.2` Headless (`--quit`):** `7/7` bản đồ với `--reward-profile=SHAPED_V14` và tương thích ngược `SHAPED_V13` trên `Scenes/level.tscn` → **0 lỗi, 0 cảnh báo**.
* **Smoke Test 20 vòng + Trace Deterministic 4 map (`ego_kinematic_self=true`, `entropy=0.008→0.004`, `1m49s`):**
  * `KL` hạ mượt (`0.0170 → 0.0050`, **19/19 vòng sau Iter 1936 không còn early-stop `*`**), `V = 4.13–5.69`, `TO = 0%`, `WR` lên tới `64%` (`Điểm TB = +6.78`).
  * **Probe**: `4-hướng = 3/4`, `shoot_p(LOS+aim) = 0.841`, `shoot_p(no_LOS) = 0.025`.
  * **Trace trực tiếp chế độ Deterministic (`play_vs_rl.py`) trên 4/4 map (`100` bước/map)**: `level` (`2` ván xong, `60/59` phát bắn), `map_maze_labyrinth` (`1` ván xong, `39/25` phát bắn), `map_cross` (`2` ván xong, `50/60` phát bắn), `map_pillars` (`1` ván xong, `47/46` phát bắn) — **0 map đứng đơ, random spawn ngay từ Ván 1**.

---

## 4. Lệnh Fine-Tune Chuẩn Hóa (`pool_v14_ego`, Trộn Đủ 7 Map)

### Train 300 vòng trên cả 7 bản đồ
```bash
/Users/giabao/miniforge3/bin/python AI/train_rl.py \
  --resume AI/checkpoints/best_rl_v13_attack_v3.pt \
  --save_path AI/checkpoints/best_rl_v14_ego_v3.pt \
  --self_play --pool_dir AI/checkpoints/pool_v14_ego \
  --reward_profile SHAPED_V14 \
  --scenes all \
  --general_spawn --dynamic_timeout --launch_godot \
  --num_envs 7 --time_scale 16.0 --port 11020 --device cpu \
  --rollout_steps 2048 --lr 0.00015 --iterations 300 --gamma 0.993 \
  --heatmap_dir AI/heatmaps_v14_ego --heatmap_live_interval 5 --heatmap_interval 50 \
  --metrics_path AI/checkpoints/metrics_v14_ego.json \
  --godot_bin /Applications/Godot.app/Contents/MacOS/Godot
```

### Đánh giá đối chứng với Stage 3 Bot (30 ván)
```bash
/Users/giabao/miniforge3/bin/python AI/eval_rl.py \
  --weights AI/checkpoints/best_rl_v14_clean_v3.pt \
  --stage 3 --episodes 30 --num_envs 4 --time_scale 16.0 --port 11030 \
  --godot_bin /Applications/Godot.app/Contents/MacOS/Godot \
  --reward_profile SHAPED_V14 --general_spawn --dynamic_timeout
```

### Xem 2 xe AI tự đấu trên map mê cung (nhớ tắt bản Godot Editor chạy ngầm để chỉ 1 cửa sổ nối server)
* **Terminal 1**:
  ```bash
  /Users/giabao/miniforge3/bin/python AI/play_vs_rl.py --weights AI/checkpoints/best_rl_v14_ego_boost_v3.pt
  ```
* **Terminal 2**:
  ```bash
  /Applications/Godot.app/Contents/MacOS/Godot --path /Users/giabao/Desktop/GitHub/TankArena Scenes/Maps/map_maze_labyrinth.tscn -- --self-play --reward-profile=SHAPED_V14 --general-spawn
  ```

---

## 5. Mở Rộng `SHAPED_V15` — Kiting Giữ Tầm, Mở Số Lùi & Né Đạn Hình Học Vuông Góc

* **Nâng nhẹ tốc độ xe ([Scripts/player.gd](file:///Users/giabao/Desktop/GitHub/TankArena/Scripts/player.gd)):** Tiến `220 → 245 px/s`, số Lùi `0.60 → 0.72` (`132 → 176.4 px/s`), xoay `4.5 → 4.6 rad/s`, `accel/decel = 1250 / 1550`.
* **Cơ chế `SHAPED_V15` (bản cân bằng chống vòng xoáy câu giờ — [Scripts/reward_profiles.gd](file:///Users/giabao/Desktop/GitHub/TankArena/Scripts/reward_profiles.gd), [Scripts/ai_network_controller.gd](file:///Users/giabao/Desktop/GitHub/TankArena/Scripts/ai_network_controller.gd), [Scripts/level.gd](file:///Users/giabao/Desktop/GitHub/TankArena/Scripts/level.gd), [AI/train_rl.py](file:///Users/giabao/Desktop/GitHub/TankArena/AI/train_rl.py)):**
  1. **Tách Vòng 1 trực diện khỏi ngưỡng đi mê cung**: khi có LOS, Vòng 1 `< 165 px` (đệm `165–185 px`, Vòng 2 `185–370 px`, phạt vừa phải `-0.025`, `advance = -0.012` để giữ tầm lách đạn mà không bỏ chạy khỏi giao tranh); khi khuất tường giữ `< 130 px` (`BFS < 140 px`).
  2. **Mở khóa hoàn toàn Số Lùi khi có LOS (`reverse_allowed_max_px = 370.0`)** và tắt thưởng `combat_strafe_reward` nếu lao thẳng thu hẹp `< 210 px`; ngược lại phạt nghiêm đi lùi mù khi khuất tường (`unnecessary_reverse_penalty = -0.014`, `reverse_exempt_only_when_stationary = true` chỉ miễn khi thực sự đứng kẹt `>= 2` bước).
  3. **Thưởng né đạn hình học vuông góc (`use_geometric_bullet_evasion = true`)**: khi đạn địch bay vào hành lang thân xe ($d_{\perp} < 62\text{ px}$ trong bán kính `280 px`), thưởng trực tiếp `evade_step_reward = 0.035` theo thành phần vận tốc tách ngang thoát khỏi tia đạn (và không thưởng `dodge_bullet_reward` nếu đứng yên `< 55 px/s`).
  4. **Chống sập điểm âm & đầu độc Pool**:
     - Rút ngắn `dynamic_timeout` trong `level.gd` từ `35–44s` xuống **`20–28s`** (`max(20.0, bfs/95.0 + 13.0)`) để phạt Timeout `-7.0` nằm gọn trong tầm nhìn chiết khấu `gamma` của PPO.
     - Thêm **Pool Quality Gate** (`should_save_pool_snapshot`, `--pool_max_timeout 0.15 --pool_min_wr 0.35`) trong `train_rl.py` chặn lưu các snapshot `TO > 15%` hoặc `WR < 35%` vào `pool_dir` (`31/31` unit tests PASS).
* **Kiểm chứng bản `best_rl_v15_kite_v3.pt` (`Iter 2798`, `30` ván vs Stage 3 Bot)**: `4-hướng = 3/4`, `shoot_p(LOS+aim) = 0.812`, `shoot_p(no_LOS) = 0.004`, `Target Nấc 0 = True`, `WR = 50.0%` (`15W/15L/0T`), `TB bước = 29.2`.

### Lệnh Train Tiếp `SHAPED_V15` An Toàn (có Pool Quality Gate, resume từ `best_rl_v15_kite_v3.pt`)
```bash
/Users/giabao/miniforge3/bin/python AI/train_rl.py \
  --resume AI/checkpoints/best_rl_v15_kite_v3.pt \
  --save_path AI/checkpoints/best_rl_v15_kite_v3.pt \
  --self_play --pool_dir AI/checkpoints/pool_v15_kite --self_play_recent_prob 0.6 \
  --pool_max_timeout 0.15 --pool_min_wr 0.35 \
  --reward_profile SHAPED_V15 \
  --scenes all \
  --general_spawn --dynamic_timeout --launch_godot \
  --num_envs 7 --time_scale 16.0 --port 11020 --device cpu \
  --rollout_steps 2048 --lr 0.00010 --iterations 250 --gamma 0.995 \
  --heatmap_dir AI/heatmaps_v15_kite_safe --heatmap_live_interval 5 --heatmap_interval 50 \
  --metrics_path AI/checkpoints/metrics_v15_kite_safe.json \
  --godot_bin /Applications/Godot.app/Contents/MacOS/Godot
```
