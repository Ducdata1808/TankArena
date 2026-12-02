# Sổ Tay Phát Triển Theo Nấc & Hệ Thống Cơ Chế Reward — Tank Arena AI

> **Mục đích file này:** Tài liệu chuẩn duy nhất để đọc lại nhanh toàn bộ **6 phiên bản Reward**, **nền tảng kỹ thuật hiện tại**, và **lộ trình phát triển tiếp theo từng Nấc (Nấc 0 → Nấc 4)**. Khi bắt đầu bất kỳ phiên phát triển nào (tự làm hoặc giao cho AI Agent), chỉ cần đọc file này để chọn đúng Nấc và đúng cơ chế Reward cần mở rộng.

---

## 1. Hệ Sinh Thái 8 Cơ Chế Reward Hiện Có (`Scripts/reward_profiles.gd`)

> **Quy tắc bất biến:** **KHÔNG BAO GIỜ ghi đè** các profile cũ. Mọi thử nghiệm cơ chế thưởng mới phải tạo thêm enum mới (`SHAPED_V9`, `SHAPED_V10`...) và chọn trên Inspector của node `Level` hoặc qua cờ CLI `--reward_profile`.

| Thông số | `LEGACY_V1` | `SHAPED_V2` | `SHAPED_V3` | `SHAPED_V4` | `SHAPED_V5` | `SHAPED_V6` *(Mặc định)* | `SHAPED_V7` *(Nấc 1)* | `SHAPED_V8` *(Nấc 2/3 Self-Play)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bắn trúng thẳng / Hạ địch (Thắng)** | `+4.0 / +10.0` | `+4.0 / +10.0` | `+4.0 / +10.0` | `+4.0 / +10.0` | `+4.0 / +10.0` | `+4.0 / +10.0` | `+4.0 / +10.0` | `+4.0 / +10.0` |
| **Bắn nảy tường trúng (`bounces ≥ 1`)** | `+4.0` | `+4.0` | `+4.0` | `+4.0` | `+4.0` | `+4.0` | **`+5.5`** | **`+5.5`** |
| **Mất 1 máu / Chết (Thua)** | `-3.0 / -10.0` | `-3.0 / -10.0` | `-3.0 / -10.0` | `-3.0 / -10.0` | `-3.0 / -10.0` | `-3.0 / -10.0` | `-3.0 / -10.0` | `-3.0 / -10.0` |
| **Phạt phụ tự dính đạn** | `-3.0` *(kép)* | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` |
| **Đạn đập tường** | `+0.02` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` |
| **Phạt thời gian / bước** | `-0.005` | `-0.01` | `-0.01` | `-0.01` | `-0.008` | `-0.008` | `-0.008` | **`-0.004`** |
| **Dẫn đường (`> 250px`, miễn phạt `≤ 250px`)** | Không | Euclidean | Euclidean | Euclidean | BFS (ô 40px) | **BFS mượt (`0.005/px`)** | BFS mượt (`0.005/px`) | **BFS nhẹ (`0.002/px`, 40%)** |
| **Thưởng ngắm nòng (`≤ 20°`)** | `0.0` | `+0.01` | `+0.01` | `+0.01` | `+0.01` | `+0.02` *(có LOS)* | `+0.02` *(có LOS)* | **`+0.008`** *(có LOS)* |
| **Phạt đứng yên / Ủi tường** | `0 / 0` | `-0.02 / 0` | `-0.02 / -0.03` | `-0.02 / -0.03` | `-0.01 / -0.015` | `-0.01 / -0.015` | `-0.01 / -0.015` | `-0.01 / -0.01` |
| **Cột mốc vượt tường 1 & 2** | Không | Không | `+2.0 / +3.0` | `+2.0 / +3.0` | Bỏ *(dùng BFS)* | Bỏ *(dùng BFS)* | Bỏ | Bỏ |
| **Lần đầu thấy địch (`LOS`)** | `0.0` | `0.0` | `+1.5` | `+1.5` | `+1.5` | `+1.5` | `+1.5` | **`+0.6`** |
| **Bắn có chủ đích (`LOS+ngắm` / `mù`)** | Không | Không | Không | `+0.15 / -0.10` | `+0.15 / -0.10` | `+0.35 / -0.25` | **`+0.35` / `-0.12 (≥3 đạn)` hoặc `-0.25`** | **`+0.15` / `-0.05 (≥3 đạn)` hoặc `-0.12`** |
| **Phạt Timeout (`40–60s` hoặc động)** | `-3.0` | `-3.0` | `-3.0` | `-3.0` | `-3.0 + 1.5×ΔHP` | `-3.0 + 1.5×ΔHP` | `-3.0 + 1.5×ΔHP` | `-3.0 + 1.5×ΔHP` |

### Điểm móc mã nguồn khi thêm `SHAPED_V7+`
* Định nghĩa cấu hình: `Scripts/reward_profiles.gd` (`enum Profile` + `get_config()`).
* Thưởng/phạt sự kiện đạn (trúng thẳng vs nảy tường `bounces >= 1`): `Scripts/bullet.gd` (`_handle_player_hit`).
* Thưởng/phạt mỗi bước (`0.12s`) & khi bóp cò: `Scripts/ai_network_controller.gd` (`_compute_shaping_reward`, `_apply_shooting_reward`).
* Thưởng/phạt hết giờ & chọn profile: `Scripts/level.gd` (`_on_rl_round_timeout`, `reward_profile`).

---

## 2. Nền Tảng Kỹ Thuật Hiện Tại (Baseline Đã Hoàn Thiện)

* **Kiến trúc mạng mặc định:** `SeparateDiscreteActorCriticTank` (`AI/rl_model.py`) — tách độc lập `actor_backbone` (`30 → 256 → 256 + LayerNorm`) và `critic_backbone` (`30 → 256 → 256 + LayerNorm`), 9 hướng di chuyển rời rạc (`Categorical(9)`) + bắn (`Bernoulli`), hỗ trợ `shoot_mask` chuẩn PPO.
* **Không gian quan sát `v2` (30 chiều World-space):** 16 tia quét tường cố định (`0° → 337.5°`, tầm `600px`) + 6 trạng thái bản thân (`x, y, cos, sin, hp, ammo`) + 5 trạng thái địch (`dx/dy` tự chuyển sang hướng rẽ BFS khi `LOS=0`, `dist`, `has_los`, `aim_alignment`) + 3 trạng thái đạn nguy hiểm nhất (đã lọc đạn mình `bounces==0`, có `approaching_speed`).
* **Multi-Env PPO (`AI/train_rl.py`):** `selectors` non-blocking + `TCP_NODELAY` + **Batched Inference** + **Per-Env GAE** + KL Early Stopping (`target_kl=0.02`) + LR/Entropy Annealing + Huber Value Loss + `--launch_godot` (`--headless` / `--watch_envs`).
* **Profile phần cứng (`AI/device_utils.py`):**
  * `--profile m1` (MacBook Air M1): `4 envs @ 6.0x` (tối đa `16.0x` đạt ~370–405 st/s), `batch=64`, `rollout=1024`.
  * `--profile rtx4060ti` (PC RTX 4060 Ti + Z690): `8–16 envs @ 8.0x`, TF32 + cuDNN benchmark, `batch=128`, `rollout=2048`.

---

## 3. Lộ Trình Phát Triển Theo Từng Nấc (Stage-by-Stage Blueprint)

### Nấc 0 — Nền Tảng Vượt Tường & Bắn Thẳng *(0 → 300 vòng — Đang chạy)*
* **Mục tiêu:** AI nắm vững điều hướng qua 2 bức tường bằng la bàn BFS, hết tự sát, biết khóa mục tiêu và bắn hạ `Player 1` nhanh.
* **Cấu hình sử dụng:** `SHAPED_V6` + `discrete_sep` + `v2` + `--mask_shoot_without_los` + `--auto_curriculum`.
* **Auto-Curriculum tích hợp sẵn (`AI/train_rl.py` & `Scripts/level.gd`):**
  * Stage 0: `Player 1` đứng yên.
  * Stage 1 (`Điểm TB ≥ +12.0`): `Player 1` tự di chuyển né tường (`sparring_bot_mode=true`, chưa bắn).
  * Stage 2 (`Điểm TB ≥ +15.0`): `Player 1` di chuyển + bắn trả `1.0s/phát`.
  * Stage 3 (`Điểm TB ≥ +18.0`): `Player 1` di chuyển + bắn trả `0.7s/phát`.
* **Tiêu chí tốt nghiệp Nấc 0:** `Điểm TB` ổn định dương (khuyến nghị `≥ +8` đến `+12+`), test hành vi cho thấy AI đổi hướng linh hoạt theo 4 phía (không thiên vị 1 hướng) và `shoot_p > 0.80` khi `LOS=1, aim=1.0`.
* **Tinh chỉnh nếu kẹt dưới `+12.0`:** Có thể hạ ngưỡng trong `next_curriculum_stage()` xuống `+6.0 / +10.0 / +14.0` hoặc thêm cờ `--start_stage 1|2` để chủ động đẩy lên đấu với bot di chuyển/bắn.

---

### Nấc 1 — Mở Khóa Bắn Đạn Nảy Tường & Giao Tranh Tay Đôi *(300 → 600 vòng)*
* **Mục tiêu:** AI vẫn giữ kỹ năng bắn thẳng tốt, đồng thời học né đạn chủ động trước đối thủ biết chạy & bắn, và tự khám phá chiêu **bắn đạn nảy tường (trickshot)** qua góc khuất.
* **Thay đổi cách chạy:** Dùng `--resume checkpoints/best_rl_sep.pt` và **BỎ `--mask_shoot_without_los`**.
* **Đề xuất cơ chế Reward mới `SHAPED_V7` (xây trên `SHAPED_V6`):**
  1. **Thưởng đặc biệt cho cú bắn nảy tường trúng địch (`ricochet_hit_bonus`):** Trong `Scripts/bullet.gd`, nếu `target != shooter` và `bounces >= 1` → thưởng **`+5.5`** thay vì `+4.0` (khuyến khích AI tận dụng cơ chế đạn nảy tường khi địch nấp sau tường!).
  2. **Giảm nhẹ phạt bắn mù khi đạn còn dư:** Khi `ammo >= 3`, giảm `blind_shot_penalty` từ `-0.25` → `-0.12` để AI dám thử các góc bắn nảy tường hoặc pre-fire mép tường, nhưng vẫn phạt `-0.25` nếu cố xả khi sắp cạn đạn (`ammo <= 2`).
  3. **Thưởng sinh tồn khi né được đạn áp sát *(tùy chọn)*:** Giữ đơn giản dựa trên phạt mất máu `-3.0` + vận tốc đạn `approaching_speed` trong `v2` (tránh thêm shaping phức tạp gây farm điểm).
* **Tiêu chí tốt nghiệp Nấc 1:** Đạt Stage 3 (`Player 1` bắn `0.7s/phát`) với tỷ lệ thắng `≥ 65%` và biết lách ngang né đạn.

---

### Nấc 2 — Self-Play & Opponent Pool *(600 → 1.200+ vòng — Trình độ cao thủ)*
* **Mục tiêu:** Thoát khỏi giới hạn của Bot luật cứng (`sparring_bot_mode`) — để AI tự đấu với chính các bản sao trong quá khứ và tự phát minh chiến thuật nâng cao (ép góc, giữ cự ly, bẫy đạn nảy tường).
* **Thiết kế kỹ thuật cần bổ sung:**
  1. **Thư mục `AI/checkpoints/pool/`:** Cứ mỗi 50 iterations, tự lưu thêm 1 bản snapshot (`pool_iter_0350.pt`, `pool_iter_0400.pt`...).
  2. **Điều khiển cả 2 xe qua TCP:** Bật `ai_network_mode = true` cho cả `Player 1` và `Player 2` (trong `Scripts/ai_network_controller.gd` đã có sẵn `player_id` trong gói tin `state`).
  3. **Phía `AI/train_rl.py` (`--self_play`):**
     * `Player 2` chạy **policy hiện tại** (thu thập rollout & cập nhật PPO).
     * `Player 1` nạp ngẫu nhiên 1 checkpoint trong `pool/` (80% bản gần nhất, 20% bản cũ hơn để chống quên bài) ở chế độ `eval()` (`no_grad`), đổi đối thủ mỗi khi hết ván hoặc mỗi 5 iterations.
  4. **Theo dõi chỉ số:** Lưu tỷ lệ thắng (`win_rate`) của bản mới trước `pool/` và trước `Stage 3 Bot` làm thước đo tiến bộ khách quan (vì trong Self-Play, `Điểm TB` sẽ dao động quanh `0` khi hai bên ngang tài nhau!).
* **Gợi ý Reward cho Self-Play (`SHAPED_V8`):**
  * Giảm dần trọng số `shaping` (BFS/aim) xuống còn `30%–50%` so với V6/V7 để AI ưu tiên tuyệt đối mục tiêu thắng ván (`+4.0` trúng / `+10.0` thắng / `-3.0` trúng đạn / `-10.0` thua), tự do phát triển phong cách đánh sáng tạo (lùi dụ địch, giữ góc khuất).

---

### Nấc 3 — Trí Nhớ Ngắn Hạn (Frame Stacking) & Mở Rộng Đa Bản Đồ
* **Mục tiêu:** Nâng AI lên tầm "đọc chuyển động" (bắn đón đầu mục tiêu đang chạy, đoán quỹ đạo đạn nảy) và chơi giỏi trên **mọi kích thước/bố cục map mới**.
* **2 nâng cấp độc lập có thể triển khai ở Nấc 3:**
  1. **Frame Stacking (`--frame_stack 3`, `obs_version = v3`, `30 × 3 = 90` chiều):**
     * Giữ hàng đợi `deque(maxlen=3)` của 3 vector `v2` liên tiếp trong `EnvSlot` (và trong `play_vs_rl.py`), nối thành vector 90 chiều (hoặc dùng `GRU(hidden=128)` nhẹ sau `actor_backbone`).
     * Giúp AI nhìn thấy trực tiếp **vận tốc + hướng chạy của địch** (bắn đón đầu) và **quỹ đạo đạn sau khi đập tường**.
  2. **Mở rộng Bản đồ & Random Spawn tổng quát (`Scripts/path_distance_grid.gd` + `Scripts/level.gd`):**
     * Bỏ hằng số cứng `GRID_W = 32, GRID_H = 18` → tự tính theo `arena_size` lấy từ node `Background`.
     * Lưu danh sách ô trống `_walkable_cells` trong `PathDistanceGrid`, random `pos1` trong ô trống, chạy BFS 1 lần rồi chọn `pos2` trên các ô thông đường (`30%` khoảng cách `220–450px`, `70%` khoảng cách `500–1400px`).
     * Timeout động theo khoảng cách lúc spawn: `max(20.0, initial_path_dist / 70.0 + 12.0)`.
     * Đồng bộ `arena_size` cho `RadarSensor` để chuẩn hóa tọa độ luôn đúng trên mọi map `1920×1080`, `2560×1440`...

---

### Nấc 4 — Đóng Gói Độ Khó AI Cho Game Chính Thức
* **Mục tiêu:** Cho người chơi chọn độ khó trong menu game từ chính các checkpoint đã train qua từng nấc:
  * **Dễ (Easy):** Checkpoint Nấc 0 (~Iter 100–150) hoặc chạy stochastic với `temperature = 1.3`.
  * **Trung bình (Medium):** Checkpoint Nấc 1 (đánh thắng Stage 2–3 Bot, biết vượt tường & né đạn cơ bản).
  * **Khó (Hard):** Checkpoint Nấc 2/3 (Self-Play + Frame Stacking, biết bắn đón đầu & bắn nảy tường, chạy `deterministic=True`).

---

## 4. Chiến Lược Tự Động Chạy Sau Khi Xong Nấc 0 (300 Vòng) & Bảng Lệnh Nhanh

### Luồng điều phối tự động (`AI/run_training_pipeline.py`)
1. **Chờ Nấc 0 hoàn tất không xung đột (`--wait_for_port 11000`):** Có thể bật pipeline **ngay trong lúc Nấc 0 đang chạy** — script sẽ tự kiểm tra cổng `11000` mỗi 15s và tự động nối tiếp ngay khi tiến trình Nấc 0 kết thúc & giải phóng cổng.
2. **Hậu kiểm Nấc 0 (`0_verify`):** Chạy `eval_rl.py` kiểm tra 6 tình huống hành vi + đấu thực tế Stage 1, đồng thời sao lưu `checkpoints/difficulties/easy_n0.pt`.
3. **Nấc 1 (`300 → 600`):** Tự chuyển sang `SHAPED_V7`, **bỏ `--mask_shoot_without_los`**, ép `--start_stage 1`, hạ ngưỡng curriculum xuống `6.0 / 10.0 / 14.0`, reset Adam optimizer. Kết thúc tự đấu kiểm chuẩn 30 ván với **Stage 3 Bot (`0.7s/phát`)** — nếu `Win-Rate < 65%`, tự động chạy thêm **1 đợt luyện bổ sung `150` vòng** ở Stage 2→3 trước khi lên Nấc 2.
4. **Nấc 2 (`600 → 1.200`, Self-Play):** Tự nạp `best_rl_sep.pt` & `best_rl_stage1.pt` làm đối thủ hạt giống trong `checkpoints/pool/`, bật `--self_play` + `SHAPED_V8`, lưu snapshot mỗi 50 vòng (chọn 80% bản gần nhất / 20% bản cũ). Chia làm **2 chặng `300 + 300` vòng** và kiểm chuẩn khách quan với Stage 3 Bot sau mỗi chặng để giữ lại bản mạnh nhất (chống quên bài).
5. **Nấc 3 (`1.200 → 1.500`, Frame Stacking `v3` 90 chiều):** Tự động **Warm-Start bảo toàn hành vi** từ Nấc 2 (`v2` 30 chiều → `v3` 90 chiều bằng cách copy trọng số `v2` vào khung mới nhất `[-30:]`, đặt `0.0` cho 2 khung lịch sử), bật `--dynamic_timeout` & `--general_spawn`, tiếp tục Self-Play với toàn bộ `pool/` đa thế hệ (`v2` + `v3`).
6. **Nấc 4 (Đóng gói độ khó):** Tự chọn bản tốt nhất giữa Nấc 3 & Nấc 2 làm **Hard**, Nấc 1 làm **Medium**, Nấc 0 làm **Easy**, xuất ra `Models/ai_easy.pt`, `Models/ai_medium.pt`, `Models/ai_hard.pt` và manifest `Models/ai_difficulties.json`.
7. **Chống gián đoạn (`checkpoints/pipeline_state.json`):** Mọi bước hoàn tất đều lưu trạng thái — nếu máy ngủ hoặc bấm Ctrl+C, chạy lại đúng câu lệnh sẽ tự tiếp tục từ bước đang dở.

```bash
# --- CHẠY TỰ ĐỘNG TOÀN BỘ SAU NẤC 300 (Bật ngay bây giờ để tự nối tiếp khi Nấc 0 xong!) ---
cd AI
# Xem trước kế hoạch & câu lệnh (Dry-Run):
python3 run_training_pipeline.py --profile m1 --num_envs 4 --dry_run

# Trên MacBook Air M1 (tự chờ cổng 11000 rảnh rồi chạy Nấc 1 -> Nấc 4):
python3 run_training_pipeline.py --profile m1 --num_envs 4 --time_scale 12.0 --stage2_time_scale 10.0 --wait_for_port 11000

# Trên PC RTX 4060 Ti (8-12 env @ 10x-12x):
python run_training_pipeline.py --profile rtx4060ti --num_envs 12 --time_scale 12.0 --stage2_time_scale 10.0 \
  --godot_bin "C:\Path\To\Godot_v4.exe" --wait_for_port 11000

# --- CHẠY LẺ TỪNG NẤC NẾU MUỐN ĐIỀU KHIỂN THỦ CÔNG ---
# Nấc 1 (SHAPED_V7, bỏ mask, 300 -> 600):
python3 train_rl.py --profile m1 --launch_godot --num_envs 4 --time_scale 12.0 \
  --reward_profile SHAPED_V7 --auto_curriculum --start_stage 1 --curriculum_thresholds 6.0,10.0,14.0 \
  --reset_optimizer --iterations 300 --resume checkpoints/best_rl_sep.pt --save_path checkpoints/best_rl_stage1.pt

# Nấc 2 (SHAPED_V8, Self-Play + Opponent Pool, 600 -> 1200):
python3 train_rl.py --profile m1 --launch_godot --num_envs 4 --time_scale 10.0 \
  --reward_profile SHAPED_V8 --self_play --pool_dir checkpoints/pool --pool_save_interval 50 \
  --reset_optimizer --iterations 600 --resume checkpoints/best_rl_stage1.pt --save_path checkpoints/best_rl_stage2.pt

# Nấc 3 (Warm-Start v2 -> v3 Frame Stacking 90 chiều + Đa bản đồ):
python3 train_rl.py --profile m1 --launch_godot --num_envs 4 --time_scale 10.0 \
  --obs_version v3 --frame_stack 3 --reward_profile SHAPED_V8 --self_play --pool_dir checkpoints/pool \
  --dynamic_timeout --general_spawn --reset_optimizer --iterations 300 \
  --resume checkpoints/best_rl_stage2.pt --save_path checkpoints/best_rl_stage3.pt

# --- ĐÁNH GIÁ & KIỂM CHUẨN MODEL ---
python3 eval_rl.py --weights checkpoints/best_rl_sep.pt --probe_only
python3 eval_rl.py --weights checkpoints/best_rl_stage1.pt --stage 3 --episodes 30

# --- ĐẤU THỬ TRỰC TIẾP THEO ĐỘ KHÓ (NẤC 4) ---
python3 play_vs_rl.py --difficulty easy
python3 play_vs_rl.py --difficulty medium
python3 play_vs_rl.py --difficulty hard

# --- CHẠY UNIT TEST TRƯỚC KHI COMMIT ---
cd ..
python3 -m unittest discover -s AI/tests -v
```

---

## 5. Checklist Tiến Độ Phát Triển

- [x] **Nền tảng:** `v2` (30 chiều + BFS la bàn), `SHAPED_V1 → V6`, `SeparateDiscreteActorCriticTank (256×256)`, KL Early Stopping, Multi-Env `--launch_godot` `--headless`.
- [ ] **Hoàn tất Nấc 0:** Chạy xong 300 vòng `best_rl_sep.pt` *(đang chạy — pipeline sẽ tự hậu kiểm ngay khi hoàn tất)*.
- [x] **Mã nguồn Nấc 1:** Đã thêm `SHAPED_V7` (thưởng đạn nảy tường `+5.5`, giảm phạt bắn mù khi `ammo ≥ 3` → `-0.12`) + `--reward_profile` + `--start_stage` + `--curriculum_thresholds` + `eval_rl.py`.
- [x] **Mã nguồn Nấc 2:** Đã thêm Self-Play (`--self_play` 2 socket/env) + `OpponentPoolManager` (`checkpoints/pool/`, 80% gần / 20% cũ, hỗ trợ đối thủ đa thế hệ `v2`/`v3`) + `SHAPED_V8` + đo `Win-Rate`.
- [x] **Mã nguồn Nấc 3:** Đã thêm Frame Stacking (`v3`, 90 chiều, `FrameStacker`) + Warm-Start bảo toàn hành vi `v2 → v3` + `PathDistanceGrid` tự co giãn theo `Background` + `sample_spawn_pair()` + timeout động.
- [x] **Mã nguồn Nấc 4 & Auto-Pipeline:** Đã thêm `--difficulty easy|medium|hard` (`temperature` + `Models/ai_difficulties.json`) và `AI/run_training_pipeline.py` tự động nối tiếp sau Nấc 300.
