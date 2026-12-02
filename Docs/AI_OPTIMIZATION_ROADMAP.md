# Lộ Trình Tối Ưu AI, Sửa Bug & Phát Triển Cơ Chế Reward — Tank Arena

> **Mục đích tài liệu:** Tài liệu kỹ thuật đầy đủ dành cho lập trình viên hoặc AI Agent tiếp theo tiếp nhận dự án **Tank Arena**, dùng làm bản thiết kế chi tiết để sửa các lỗi cảm biến/tọa độ, nâng cấp kiến trúc mô hình RL (PPO) và phát triển thế hệ cơ chế tính thưởng mới mà không làm hỏng các phiên bản hiện có.

---

## 1. Tổng Quan Hệ Thống Hiện Tại

### 1.1. Kiến trúc giao tiếp Godot ↔ Python
* **Game Engine (Godot 4.7):** Quản lý vật lý xe tăng, đạn nảy tường, quét cảm biến radar 2D và tính điểm thưởng tức thời (`step_reward`).
* **Giao thức:** TCP Socket cục bộ (`127.0.0.1:11000`), tần suất gửi mặc định `20 Hz` (`send_interval_sec = 0.05` trong `Scripts/ai_network_controller.gd`).
* **AI Backend (`AI/`):**
  * `AI/device_utils.py`: Phân chia profile phần cứng tự động hoặc tường minh (`--profile m1` cho MacBook Air M1 MPS/CPU, `--profile rtx4060ti` cho PC RTX 4060 Ti CUDA + TF32 + `pin_memory`).
  * `AI/train_imitation.py` & `AI/model.py`: Học bắt chước (`TankPolicyNet`, MLP 23 chiều) từ `Recordings/*.json`.
  * `AI/train_rl.py` & `AI/rl_model.py`: Học tăng cường PPO (`ActorCriticTank`, Actor-Critic MLP 23 chiều).
* **Tiện ích huấn luyện đã có trong Godot:**
  * Tua nhanh thời gian huấn luyện: `enable_training_speedup` & `training_time_scale` (mặc định `5.0x`) trong `Scripts/level.gd`.
  * Quân xanh tập luyện (Rule-based): `sparring_bot_mode`, `sparring_bot_shoot_enabled`, `sparring_bot_shoot_interval` trong `Scripts/player.gd` (mặc định `false`).
  * Hệ thống đa phiên bản Reward: `Scripts/reward_profiles.gd` gồm `LEGACY_V1`, `SHAPED_V2`, `SHAPED_V3`, `SHAPED_V4` (chọn qua Inspector của node `Level`).

---

## 2. Danh Sách Bug & Nút Thắt Kiến Trúc Cần Xử Lý

> **Quy tắc quan trọng khi sửa:** Luôn kiểm tra tương thích ngược với các file suy luận (`AI/play_vs_rl.py`, `AI/live_ai_server.py`, `AI/export_onnx.py`) và giữ nguyên các profile reward cũ (`LEGACY_V1` → `SHAPED_V4`), chỉ thêm profile mới (ví dụ `SHAPED_V5`).

### Bug #1 (Nghiêm trọng nhất — P0): Lệch hệ tọa độ giữa Cảm biến (Egocentric) và Điều khiển (World-space)
* **Vị trí:**
  * `Scripts/radar_sensor.gd` (dòng 33, 95, 115)
  * `AI/dataset.py` (`extract_features_from_state`, dòng 15–63)
  * `Scripts/player.gd` (`_apply_movement`, dòng 187–195)
* **Hiện tượng & Nguyên nhân gốc:**
  * Mọi cảm biến trong `radar_sensor.gd` đều xoay theo hướng mũi xe (`my_rot`): tia radar bắt đầu từ `my_rot + angle_offset`, góc địch là `to_enemy - my_rot`, góc đạn là `to_b - my_rot`.
  * Tuy nhiên, `extract_features_from_state()` trong `AI/dataset.py` **bỏ qua hoàn toàn `rotation` và `position` của xe** (dù gói tin JSON từ Godot đã gửi sẵn `"position"` và `"rotation"`!).
  * Trong khi đó, khi `tank_controls == false` (mặc định), `player._apply_movement(Vector2(move_x, move_y))` lại điều khiển vận tốc theo **hệ trục tọa độ màn hình cố định (World-space: Trái/Phải/Lên/Xuống)**.
  * **Hệ quả:** Hai tình huống xe quay mặt sang Đông (`rot = 0`) và quay mặt sang Tây (`rot = PI`) có thể sinh ra **cùng một vector 23 chiều giống hệt nhau**, nhưng để tiến về phía mục tiêu trước mặt thì một lúc phải xuất `move_x = +1`, lúc khác phải xuất `move_x = -1`. Điều này vi phạm tính chất Markov (Partial Observability), khiến mạng Actor-Critic hội tụ chậm và rất dễ kẹt tường.
* **Hướng khắc phục khuyến nghị (chọn 1 trong 2 hoặc kết hợp):**
  1. **Bổ sung góc xoay & vị trí chuẩn hóa vào Vector đặc trưng:** Thêm `cos(rotation)`, `sin(rotation)`, `pos_x / 1280.0`, `pos_y / 720.0` vào `extract_features_from_state()`.
  2. **Hoặc chuyển điều khiển AI sang hệ tọa độ gắn với thân xe / đồng bộ tia radar về hệ tọa độ thế giới (`angle = angle_offset` không cộng `my_rot`)** kèm `cos(my_rot), sin(my_rot)` để mọi vector đầu vào và đầu ra `(move_x, move_y)` nằm chung trong hệ tọa độ World-space nhất quán! *(Đồng bộ về World-space + `cos/sin(rot)` thường giúp MLP học điều hướng 2D nhanh nhất).*

---

### Bug #2 (Mức Cao — P0): Nhận nhầm mọi viên đạn thành `"enemy"` trong Radar
* **Vị trí:** `Scripts/radar_sensor.gd` (dòng 54–65) & `Scenes/bullet.tscn` (dòng 12)
* **Nguyên nhân gốc:**
  Node `Bullet` trong `Scenes/bullet.tscn` có kiểu `CharacterBody2D` và thuộc group `"bullets"`. Trong `radar_sensor.gd`:
  ```gdscript
  elif collider is CharacterBody2D and collider != player:
      hit_type_str = "enemy"
      hit_type_id = 2
  elif collider.is_in_group("bullets"):
      hit_type_str = "bullet"
      hit_type_id = 3
  ```
  Do điều kiện `collider is CharacterBody2D` đứng trước, toàn bộ đạn bay qua tia radar đều lọt vào nhánh `"enemy"` (`2`), nhánh `"bullet"` (`3`) không bao giờ chạy tới.
* **Cách sửa:** Đưa `elif collider.is_in_group("bullets"):` lên **trước** `elif collider is CharacterBody2D and collider != player:` (hoặc kiểm tra `collider is Player`).

---

### Bug #3 (Mức Cao — P1): Nhiễu tín hiệu `nearest_bullet` và thiếu hướng bay của đạn
* **Vị trí:** `Scripts/radar_sensor.gd` (dòng 101–120)
* **Nguyên nhân gốc:**
  1. Vòng lặp tìm `nearest_bullet` quét tất cả đạn trong group `"bullets"`, bao gồm cả **viên đạn do chính xe vừa bắn ra ở đầu nòng** (`b.shooter == player` và `b.bounces == 0`). Viên đạn này thực tế đang bay ra xa và chưa thể gây sát thương cho người bắn (do `collision_exception`), nhưng lại làm `nearest_bullet_dist ≈ 0.0` ngay mỗi khi bóp cò.
  2. Chỉ cung cấp khoảng cách và góc vị trí của đạn mà **không có vận tốc đạn `(vx, vy)`**, nên AI không phân biệt được đạn đang bay thẳng vào mình hay bay chệch ra xa.
* **Cách sửa:**
  * Bỏ qua các viên đạn có `b.shooter == player and b.bounces == 0`.
  * Bổ sung 2 đặc trưng vận tốc chuẩn hóa của viên đạn nguy hiểm nhất: `bullet_vx / 400.0`, `bullet_vy / 400.0` (hoặc tốc độ tiếp cận hướng tâm).

---

### Bug #4 (Mức Cao — P1): Thiếu cờ tầm nhìn thẳng (`has_los`) trong Input của mô hình
* **Vị trí:** `Scripts/radar_sensor.gd` & `AI/dataset.py`
* **Nguyên nhân gốc:**
  `SHAPED_V3` và `SHAPED_V4` thưởng/phạt trực tiếp dựa trên `_has_line_of_sight(enemy)` (có tường chắn giữa 2 xe hay không). Tuy nhiên 8 tia radar cách nhau tới `45°` và giới hạn ở `500px`, còn `nearest_enemy` nhìn xuyên tường. Khi địch ở khoảng cách `> 500px` hoặc nằm lọt giữa khe 2 tia radar, AI không có thông tin chắc chắn để quyết định bóp cò hay giữ đạn.
* **Cách sửa:**
  Tính `has_los` (`1.0` nếu raycast Layer 2 giữa `my_pos` và `enemy.global_position` không chạm tường, ngược lại `0.0`) ngay trong `radar_sensor.scan()` và đưa thẳng vào vector đặc trưng.

---

### Bug #5 (Mức Cao — P1): Không có giới hạn thời gian ván đấu (`Round Timeout`) khi train RL
* **Vị trí:** `Scripts/level.gd`
* **Nguyên nhân gốc:**
  Khi AI đã học được cách không tự bắn vào tường tự sát (nhờ `SHAPED_V4`), nếu nó chưa tìm được đường tới hạ Player 1 (đang đứng yên ở giai đoạn 1), ván đấu sẽ kéo dài vô tận (`done` không bao giờ bằng `true`). Khi đó `total_episodes` đứng yên, `recent_episode_rewards` không cập nhật và checkpoint tốt nhất không được lưu.
* **Cách sửa:**
  Thêm `@export var max_rl_round_time_sec: float = 25.0` vào `Scripts/level.gd`:
  * Đếm thời gian ván hiện tại khi `is_rl_training_active == true`.
  * Khi vượt `max_rl_round_time_sec`: phạt nhẹ timeout (ví dụ `-4.0` cho bên ít máu hơn hoặc `-3.0` cho cả hai nếu hòa máu), gọi `send_terminal_step()` và `reset_round()`.

---

### Bug #6 (Mức Trung bình — P2): Mã hóa `hit_type_id / 3.0` dạng tuyến tính và tăng số tia Radar
* **Vị trí:** `Scripts/radar_sensor.gd` (dòng 4, 77)
* **Nguyên nhân gốc:**
  * Gán `none=0.0, wall=0.33, enemy=0.67, bullet=1.0` ép mạng tuyến tính coi "kẻ địch nằm trung gian giữa tường và đạn".
  * 8 tia radar (`45°/tia`) khá thưa để phát hiện khe hở tường hẹp hoặc viên đạn nhỏ (`radius = 6px`).
* **Cách sửa:**
  * Nâng lên `16 tia radar` (mỗi tia cách `22.5°`), chỉ quét **Tường/Biên (Layer 2)** cho radar địa hình (mỗi tia chỉ cần **1 con số khoảng cách chuẩn hóa** → 16 tia chỉ tốn 16 chiều thay vì 32 chiều!), còn Kẻ địch và Đạn đã có các kênh tracking chuyên biệt chính xác hơn nhiều (vị trí tương đối + vận tốc + `has_los`, và có thể lấy Top-2 viên đạn gần nhất).

---

## 3. Đánh Giá & Đề Xuất Cơ Chế Reward Thế Hệ Mới (`SHAPED_V5`)

> **Nguyên tắc:** Giữ nguyên `LEGACY_V1`, `SHAPED_V2`, `SHAPED_V3`, `SHAPED_V4` trong `Scripts/reward_profiles.gd`. Tạo thêm `SHAPED_V5` khắc phục toàn bộ điểm yếu còn lại.

### 3.1. Các vấn đề của `SHAPED_V4` cần cải tiến lên `SHAPED_V5`
1. **Thay cột mốc tọa độ cứng (`x < 840`, `x < 380`) bằng Khoảng cách đường đi thực tế (Pathfinding Geodesic Distance):**
   * *Vấn đề ở V4:* Cột mốc `x < 840` và `x < 380` chỉ đúng khi Player 2 luôn xuất phát bên phải và Player 1 luôn ở bên trái. Nếu đảo bên hoặc random vị trí spawn, cột mốc `x` không còn đúng.
   * *Giải pháp ở V5:* Dùng `NavigationServer2D` (hoặc lưới BFS nhẹ 16×9 ô ngay trong GDScript) để tính **độ dài đường đi ngắn nhất vòng qua tường (`path_dist`)** từ AI tới địch.
   * Dùng hàm thế năng chuẩn:
     $$R_{\text{path}} = \alpha \cdot \left(\max(d^{\text{path}}_{t-1}, 250) - \max(d^{\text{path}}_{t}, 250)\right)$$
     với $\alpha = 0.005$.
   * **Ưu điểm vượt trội:** Tự động dẫn đường vòng qua **mọi bức tường ở mọi bản đồ và mọi vị trí spawn**, không bao giờ rơi vào bẫy cục bộ (Local Minimum) sau tường, hoàn toàn không thể cày điểm ảo, và vẫn miễn trừ phạt (`0.0`) khi đã vào vùng giao tranh `≤ 250px` để AI tự do lách ngang/lùi né đạn!
2. **Làm mượt phạt va chạm tường / đứng yên:**
   * Giảm chồng chéo: `time_penalty = -0.008`, `wall_collision_penalty = -0.015`, `stuck_penalty = -0.01` (tổng phạt tối đa mỗi bước kẹt tường là `-0.033` thay vì `-0.06`, giúp mạng Critic `V(s)` học ổn định hơn, giảm `V-Loss`).
3. **Thưởng Né đạn chủ động (Dodge / Survival shaping nhẹ — tùy chọn):**
   * Không cần thưởng phức tạp dễ bị farm; chỉ cần giữ phạt mất máu `-3.0` kết hợp đưa đúng vận tốc đạn `(bullet_vx, bullet_vy)` vào input là PPO tự học lách né rất tốt.
4. **Xử lý điểm khi hết giờ (`timeout_penalty`):**
   * Nếu hết `25s` chưa phân thắng bại: thưởng/phạt theo chênh lệch máu `(my_hp - enemy_hp) * 1.5 - 3.0` để khuyến khích AI dù chưa kết liễu được cũng luôn cố bắn trúng nhiều hơn đối thủ.

---

## 4. Thiết Kế Vector Đặc Trưng Đề Xuất (`FEATURE_DIM_V2 = 30`)

Nếu nâng cấp mô hình mới (nên tách thành `dataset_v2.py` / `rl_model_v2.py` hoặc thêm cờ `--obs_version v2` để không phá vỡ model 23 chiều cũ), cấu trúc **30 chiều tất cả trong hệ World-space chuẩn hóa `[-1, 1]` / `[0, 1]`** rất gọn và đầy đủ tính chất Markov:

| Nhóm đặc trưng | Số chiều | Chi tiết (Chuẩn hóa) |
| :--- | :---: | :--- |
| **1. Địa hình (16 tia tường cố định theo World-space)** | `16` | Khoảng cách chạm tường Layer 2 ở 16 góc cố định `0°, 22.5°, ..., 337.5°` chia `600.0` (`[0, 1]`) |
| **2. Trạng thái bản thân** | `6` | `pos_x / 1280`, `pos_y / 720`, `cos(rot)`, `sin(rot)`, `hp / max_hp`, `ammo / max_ammo` |
| **3. Trạng thái đối thủ** | `5` | `(enemy_x - my_x) / 1280`, `(enemy_y - my_y) / 720`, `dist / 1280`, `has_los` (`0/1`), `aim_alignment = cos(angle_to_enemy - rot)` |
| **4. Đạn nguy hiểm nhất (bỏ đạn mình `bounces==0`)** | `3` | `(bullet_x - my_x) / 600`, `(bullet_y - my_y) / 600`, `approaching_speed` (vận tốc chiếu lên hướng vào xe chia `400.0`) |
| **Tổng cộng** | **`30`** | Đồng bộ 100% với hành động `(move_x, move_y, shoot)` trong World-space |

---

## 5. Nâng Cấp Thuật Toán PPO & Lộ Trình Huấn Luyện (Curriculum + Self-Play)

### 5.1. Cải tiến thuật toán trong `AI/rl_model.py` & `AI/train_rl.py`
1. **Squashed Gaussian (`TanhNormal`) hoặc Action Scaling chuẩn:**
   * Hiện tại `actor_move_mean` dùng `Tanh` trong `[-1, 1]` với `log_std` khởi tạo `-0.5` (`std ≈ 0.61`). Nên đặt giới hạn `log_std = torch.clamp(self.actor_move_log_std, -2.0, 0.2)` để độ lệch chuẩn không bị co về `0` quá sớm hoặc phình quá lớn.
2. **Giảm dần Learning Rate & Entropy (`Annealing`):**
   * Đầu quá trình train (`iter 1 → 100`): `entropy_coef = 0.02` giúp khám phá đường vòng qua tường mạnh mẽ.
   * Giữa & cuối quá trình (`iter 100 → 500`): giảm tuyến tính `entropy_coef` về `0.003` và `lr` từ `3e-4` về `5e-5` để AI bắn chính xác và đi mượt, không bị rung tay lái.
3. **Khởi tạo trọng số Orthogonal (`nn.init.orthogonal_`):**
   * Chuẩn vàng cho PPO: khởi tạo các lớp ẩn với `gain = sqrt(2)`, lớp đầu ra Actor với `gain = 0.01`, lớp đầu ra Critic với `gain = 1.0` giúp những vòng đầu hành động cân bằng và `V-Loss` thấp ngay từ Iter 1.
4. **Observation / Advantage / Return Scaling:**
   * Thêm `Value Clipping` hoặc `SmoothL1Loss` (Huber Loss) thay cho `MSE` thuần ở Critic để khi AI bất ngờ thắng ván đầu tiên (`+22` điểm), gradient của Critic không giật mạnh.

### 5.2. Lộ trình huấn luyện 4 giai đoạn (Curriculum Learning)
Để AI đạt trình độ người chơi thật nhanh nhất trên **MacBook Air M1** (giai đoạn đầu/test) và **PC RTX 4060 Ti** (giai đoạn train sâu):

* **Giai đoạn 1 — Học điều hướng & ngắm bắn (0 → 150 iterations):**
  * Thêm tùy chọn **Random Spawn nhẹ** quanh vùng xuất phát (`±120px`) và 30% số ván spawn ở vùng giữa map (ít vướng tường) để AI sớm nếm mùi bắn trúng `+4.0` và thắng `+10.0`.
  * `Player1`: đứng yên (`sparring_bot_mode = false`).
* **Giai đoạn 2 — Săn mục tiêu di động (150 → 300 iterations):**
  * Bật `sparring_bot_mode = true`, `sparring_bot_shoot_enabled = false` trên `Player1`.
  * AI học cách đón đầu và rượt mục tiêu biết chạy trốn.
* **Giai đoạn 3 — Giao tranh & né đạn (300 → 500 iterations):**
  * Bật `sparring_bot_shoot_enabled = true` (`interval = 1.0s` rồi giảm xuống `0.7s`).
  * AI học lách ngang (strafe) trong tầm `≤ 250px` và né đạn đang bay tới.
* **Giai đoạn 4 — Self-Play (500+ iterations, khuyến nghị chạy trên RTX 4060 Ti ở `8x–10x`):**
  * Mở cổng TCP thứ 2 (ví dụ `11001`) hoặc cho Python điều khiển cả 2 xe trong cùng 1 kết nối: `Player 2` chạy policy đang học, `Player 1` nạp ngẫu nhiên một checkpoint cũ từ thư mục `checkpoints/pool/`.
  * Đây là bước giúp AI tự khám phá chiến thuật nâng cao (ép góc, bắn đạn nảy tường qua góc khuất).

---

## 6. Thứ Tự Triển Khai Đề Xuất Cho Agent Tiếp Theo (Action Checklist)

Khi bắt đầu phiên làm việc mới, hãy thực hiện tuần tự theo từng bước nhỏ, kiểm thử xong bước trước mới qua bước sau:

- [x] **Bước 1 (Hotfix Cảm biến & Timeout — Rủi ro thấp, hiệu quả tức thì):**
  1. Sửa thứ tự phân loại `"bullets"` trước `CharacterBody2D` trong `Scripts/radar_sensor.gd`.
  2. Lọc bỏ đạn của chính mình khi `bounces == 0` trong `nearest_bullet` (`Scripts/radar_sensor.gd`).
  3. Thêm `max_rl_round_time_sec = 25.0` vào `Scripts/level.gd` để tự động kết thúc ván bị treo và reset vòng mới.
- [x] **Bước 2 (Nâng cấp Không gian quan sát `v2` đồng bộ hệ tọa độ):**
  1. Bổ sung 16 tia tường World-space + `(pos_x, pos_y, cos_rot, sin_rot)` + `has_los` + vận tốc đạn vào `radar_sensor.gd` (giữ khóa mới `"flat_features_v2"` để không làm gãy code cũ dùng `"flat_features"` 20 chiều).
  2. Thêm hỗ trợ `--obs_version v1|v2` trong `AI/dataset.py`, `AI/train_rl.py` và `AI/play_vs_rl.py`.
- [x] **Bước 3 (Cơ chế Reward `SHAPED_V5` tổng quát hóa bản đồ):**
  1. Thêm lưới tính khoảng cách đường đi vòng tường (`Scripts/path_distance_grid.gd` — BFS nhẹ 32×18 ô) và định nghĩa `SHAPED_V5` trong `Scripts/reward_profiles.gd`.
  2. Thêm tùy chọn `randomize_spawn_in_rl: bool = true` trong `Scripts/level.gd`.
- [x] **Bước 4 (Tối ưu PPO & Tự động chuyển giai đoạn Curriculum):**
  1. Thêm Orthogonal Init, kẹp `log_std`, LR/Entropy Annealing và Huber Value Loss vào `AI/rl_model.py` & `AI/train_rl.py`.
  2. Thêm cơ chế tự động tăng độ khó của `Player1` (`--auto_curriculum` & `apply_curriculum_stage`) khi `mean_reward_50` vượt ngưỡng.

---

## 7. Lệnh Tham Chiếu Nhanh

```bash
# Chạy unit test kiểm tra thiết bị & profile
python3 -m unittest AI/tests/test_device_utils.py -v

# Train PPO trên MacBook Air M1 (MPS)
cd AI
python3 train_rl.py --profile m1 --iterations 150 --save_path checkpoints/best_rl_v4.pt

# Train PPO tiếp tục trên PC RTX 4060 Ti (CUDA)
cd AI
python3 train_rl.py --profile rtx4060ti --iterations 500 --resume checkpoints/best_rl_v4.pt --save_path checkpoints/best_rl_v4.pt

# Đấu thử với AI đã train (nhớ bỏ tick Enable Training Speedup trên Level nếu muốn chơi ở tốc độ 1x)
cd AI
python3 play_vs_rl.py
```
