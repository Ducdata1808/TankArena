# Tank Arena — Game Đối Kháng Xe Tăng 2D & Hệ Thống RL Multi-Env PPO

Dự án game đối kháng xe tăng 2D xây dựng trên **Godot 4.x**, tích hợp hoàn chỉnh hệ thống huấn luyện AI bằng **Học tăng cường (Multi-Env PPO)** kết nối qua TCP Socket với **Python (PyTorch)** — hỗ trợ đầy đủ từ học nền tảng vượt tường, bắn đạn nảy tường, **Self-Play + Opponent Pool**, **Frame Stacking (`v3` 90 chiều)** đến đóng gói **3 mức độ khó (`Easy / Medium / Hard`)**.

---

## 📂 Cấu trúc dự án

```text
TankArena/
├── Assets/                          # Sprite, icon xe tăng, tim máu, đạn
├── Scenes/                          # level.tscn, player.tscn, ui.tscn, game_over.tscn, wall.tscn
├── Scripts/                         # Mã nguồn GDScript (Godot 4.x)
│   ├── level.gd                     # Quản lý trận đấu, Auto-Reset RL, CLI overrides, đa bản đồ & timeout động
│   ├── player.gd                    # Điều khiển xe tăng, bất tử 1.0s sau trúng đạn, Sparring Bot, Self-Play CLI
│   ├── radar_sensor.gd              # Cảm biến v1 (8 tia) & v2 (16 tia tường World-space + la bàn BFS + đạn áp sát)
│   ├── path_distance_grid.gd        # Lưới BFS (agent_radius=34px, chống cắt góc tường) tự co giãn & random spawn tổng quát
│   ├── reward_profiles.gd           # Hệ sinh thái 9 cơ chế thưởng (LEGACY_V1 → SHAPED_V9)
│   ├── ai_network_controller.gd     # TCP Socket hai chiều + bảo vệ bắn dội 2 lần nảy (_is_unsafe_shot) + phạt PPO
│   ├── bullet.gd                    # Đạn nảy tường, thưởng đặc biệt đạn nảy tường trúng địch (ricochet)
│   ├── state_recorder.gd            # Ghi nhận & phát lại quỹ đạo (.json)
│   └── ui.gd                        # Giao diện HUD (máu, đạn, đồng hồ)
├── Models/                          # Model đã đóng gói (ai_easy.pt, ai_medium.pt, ai_hard.pt, ai_difficulties.json)
├── Docs/                            # Tài liệu quy ước GLOBAL_* (toàn cục) vs MODEL_CHANGES_* (model/reward)
│   ├── README.md                          # Mục lục phân loại tài liệu Docs/
│   ├── GLOBAL_CHANGES.md                  # Tổng hợp thay đổi toàn cục mới nhất (7 map, Egocentric, V11-V13, sửa lỗi)
│   ├── GLOBAL_HANDOFF_V1.md               # Thay đổi toàn cục đợt bàn giao trước (tank_controls, bất tử 1s, killfield)
│   ├── MODEL_CHANGES_V1.md → V5.md        # Lịch sử nâng cấp Model, PPO & Reward qua từng đợt (Đợt 1 → Đợt 5)
│   ├── HUONG_PHAT_TRIEN.md                # Hướng phát triển dự án (MARL, Giải đấu LLM Local & phân công 2 máy)
│   ├── AI_TRAINING_STAGES_AND_REWARDS.md  # Sổ tay chuẩn về Reward Profiles & lộ trình Nấc 0 → Nấc 4
│   └── AI_OPTIMIZATION_ROADMAP.md         # Kiến trúc tối ưu thuật toán PPO & không gian quan sát
│
├── AI/                              # Hệ thống huấn luyện & suy luận Python (PyTorch)
│   ├── train_rl.py                  # Huấn luyện Multi-Env PPO (Auto-Curriculum, Self-Play Pool, v3 Frame Stacking)
│   ├── run_training_pipeline.py     # Bộ điều phối tự động chạy nối tiếp Nấc 0 → Nấc 4 (tự chờ cổng, tự resume)
│   ├── eval_rl.py                   # Kiểm tra hành vi 6 tình huống (--probe_only) & đấu kiểm chuẩn Bot Stage 0..3
│   ├── heatmap_viz.py               # Trực quan hóa Heatmap di chuyển & đường đạn nảy tường (HTML5 Canvas)
│   ├── sim_100_matches.py           # Mô phỏng nhanh 100 trận đối kháng giữa 2 xe AI qua TCP
│   ├── play_vs_rl.py                # Server đấu trực tiếp với AI theo độ khó (--difficulty easy|medium|hard)
│   ├── rl_model.py                  # SeparateDiscreteActorCriticTank (256×256 + LayerNorm), Warm-Start v2→v3, temperature
│   ├── dataset.py                   # Trích xuất đặc trưng v1 (23), v2 (30), v3 (FrameStacker 90 chiều)
│   ├── device_utils.py              # Profile tối ưu phần cứng (--profile m1 / rtx4060ti / cpu)
│   ├── train_imitation.py           # Huấn luyện phụ trợ Imitation Learning từ Recordings/
│   ├── export_onnx.py               # Xuất mô hình sang ONNX
│   ├── tests/                       # Bộ kiểm thử đơn vị (26/26 unit tests)
│   └── requirements.txt             # Thư viện Python (torch, numpy, onnx)
│
└── project.godot                    # File cấu hình dự án Godot 4.x
```

---

## 🧠 Kiến trúc & Điểm nổi bật kỹ thuật

* **Kiến trúc mạng mặc định (`discrete_sep`):** `SeparateDiscreteActorCriticTank` tách riêng hoàn toàn `actor_backbone` (`256 → 256 + LayerNorm`) và `critic_backbone` (`256 → 256 + LayerNorm`), 9 hướng di chuyển rời rạc (`Categorical(9)`) + bắn (`Bernoulli`), hỗ trợ Action Masking (`--mask_shoot_without_los`) và điều chỉnh `temperature`.
* **3 thế hệ không gian quan sát:**
  * `v1` *(23 chiều)*: Radar 8 tia xoay theo xe (giữ tương thích ngược).
  * `v2` *(30 chiều World-space — mặc định)*: 16 tia quét tường cố định + 6 trạng thái bản thân + 5 trạng thái địch *(tự đổi sang hướng rẽ BFS khi khuất tường `LOS=0`)* + 3 trạng thái đạn nguy hiểm nhất *(có `approaching_speed`)*.
  * `v3` *(90 chiều — Nấc 3)*: Xếp chồng 3 khung `v2` liên tiếp (`FrameStacker`) giúp đọc vận tốc địch & quỹ đạo đạn nảy, hỗ trợ **Warm-Start bảo toàn 100% hành vi** từ model `v2` (`expand_v2_state_dict_to_v3`).
* **Multi-Env Vectorized PPO:** Non-blocking TCP (`selectors` + `TCP_NODELAY`) + **Batched Inference** + **Per-Env GAE** + KL Early Stopping (`target_kl=0.02`) + LR/Entropy Annealing + Huber Value Loss + tự khởi chạy nhiều tiến trình Godot `--headless` (`--launch_godot`).
* **Cơ chế an toàn giao tranh & điều hướng (Đợt 4):**
  * **Chống bắn dội tự sát 2 lần nảy (`_is_unsafe_shot`):** Mô phỏng tia đạn từ `Muzzle` tối đa 2 lần nảy tường (tầm `680px`), chặn bắn khi áp sát tường `< 95px` hoặc đạn dội góc vuông/cắt vào vị trí xe + phạt PPO khi cố xả đạn vào tường.
  * **Bất tử `1.0s` sau khi trúng đạn (`is_invincible`):** Nhấp nháy bảo vệ tránh mất nhiều máu cùng lúc do đạn dội liên tiếp.
  * **BFS chống ôm tường:** Nâng `agent_radius = 34.0` khớp thân xe `50×50` và chặn nhìn trước cắt chéo qua ô tường (`_has_blocked_in_box`).
* **9 cơ chế Reward (`Scripts/reward_profiles.gd`):** Bảo tồn toàn bộ `LEGACY_V1 → SHAPED_V6` *(mặc định)* và mở rộng `SHAPED_V7` *(Nấc 1)*, `SHAPED_V8` *(Self-Play)* và **`SHAPED_V9`** *(Self-Play chống camp góc & chống tự dính đạn)*.
* **Lộ trình 5 Nấc tự động (`Nấc 0 → Nấc 4`):**
  * **Nấc 0:** Vượt tường bằng BFS + bắn thẳng (`SHAPED_V6` + mask bắn + Auto-Curriculum).
  * **Nấc 1:** Mở khóa bắn đạn nảy tường & giao tranh tay đôi (`SHAPED_V7`, bỏ mask, kiểm chuẩn Bot Stage 3).
  * **Nấc 2:** **Self-Play + Opponent Pool** (`SHAPED_V8/V9`, 2 xe cùng chạy qua TCP, kho `pool` bốc 80% bản gần / 20% bản cũ, chống quên bài bằng benchmark định kỳ).
  * **Nấc 3:** Frame Stacking `v3` (90 chiều) + lưới BFS & spawn tổng quát theo kích thước map + timeout động (`SHAPED_V9`).
  * **Nấc 4:** Tự đóng gói 3 độ khó `Easy / Medium / Hard` vào `Models/ai_difficulties.json`.

---

## 🎯 Cơ chế Thưởng & Phạt (9 Reward Profiles — `Scripts/reward_profiles.gd`)

> **Quy tắc bất biến:** Không ghi đè các profile cũ (`LEGACY_V1 → SHAPED_V8`). Có thể chọn profile trực tiếp trên Inspector của node `Level` hoặc truyền qua CLI `--reward_profile SHAPED_V6|SHAPED_V7|SHAPED_V8|SHAPED_V9`.

### Bảng đối chiếu 9 phiên bản Reward

| Hành động / Tín hiệu | `LEGACY_V1` | `SHAPED_V2` | `SHAPED_V3` | `SHAPED_V4` | `SHAPED_V5` | `SHAPED_V6` *(Mặc định — Nấc 0)* | `SHAPED_V7` *(Nấc 1)* | `SHAPED_V8` *(Self-Play)* | `SHAPED_V9` *(Self-Play chống camp)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bắn trúng thẳng địch** | `+4.0` | `+4.0` | `+4.0` | `+4.0` | `+4.0` | `+4.0` | `+4.0` | `+4.0` | `+4.0` |
| **Bắn nảy tường trúng (`bounces ≥ 1`)** | `+4.0` | `+4.0` | `+4.0` | `+4.0` | `+4.0` | `+4.0` | **`+5.5`** | **`+5.5`** | **`+5.5`** |
| **Hạ gục đối thủ (Thắng)** | `+10.0` | `+10.0` | `+10.0` | `+10.0` | `+10.0` | `+10.0` | `+10.0` | `+10.0` | `+10.0` |
| **Bị trúng đạn (mất 1 máu)** | `-3.0` | `-3.0` | `-3.0` | `-3.0` | `-3.0` | `-3.0` | `-3.0` | `-3.0` | `-3.0` |
| **Bị hạ gục (Thua)** | `-10.0` | `-10.0` | `-10.0` | `-10.0` | `-10.0` | `-10.0` | `-10.0` | `-10.0` | `-10.0` |
| **Phạt phụ tự dính đạn** | `-3.0` *(kép)* | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | **`-2.0`** |
| **Đạn đập tường** | `+0.02` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` |
| **Phạt thời gian / bước (`0.12s`)** | `-0.005` | `-0.01` | `-0.01` | `-0.01` | `-0.008` | `-0.008` | `-0.008` | `-0.004` | **`-0.005`** |
| **Dẫn đường tiếp cận (`> 250px`)** | Không | Euclidean (`0.005/px`) | Euclidean (`0.005/px`) | Euclidean (`0.005/px`) | BFS ô 40px (`0.005/px`) | **BFS mượt (`0.005/px`)** | BFS mượt (`0.005/px`) | BFS nhẹ (`0.002/px`, 40%) | BFS nhẹ (`0.002/px`, 40%) |
| **Thưởng ngắm nòng (`≤ 20°`)** | `0.0` | `+0.01` | `+0.01` | `+0.01` | `+0.01` | **`+0.02` *(có LOS)*** | `+0.02` *(có LOS)* | `+0.008` *(có LOS)* | `+0.008` *(có LOS)* |
| **Phạt đứng yên / Ủi tường** | `0 / 0` | `-0.02 / 0` | `-0.02 / -0.03` | `-0.02 / -0.03` | `-0.01 / -0.015` | `-0.01 / -0.015` | `-0.01 / -0.015` | `-0.01 / -0.01` | **`-0.03 / -0.025`** |
| **Cột mốc vượt tường 1 & 2** | Không | Không | `+2.0 / +3.0` | `+2.0 / +3.0` | Bỏ *(dùng BFS)* | Bỏ | Bỏ | Bỏ | Bỏ |
| **Lần đầu thấy địch (`LOS`)** | `0.0` | `0.0` | `+1.5` | `+1.5` | `+1.5` | `+1.5` | `+1.5` | `+0.6` | `+0.6` |
| **Bắn có chủ đích (`LOS+ngắm`)** | Không | Không | Không | `+0.15` | `+0.15` | **`+0.35`** | `+0.35` | `+0.15` | `+0.15` |
| **Phạt bắn mù (không LOS / lệch góc)** | Không | Không | Không | `-0.10` | `-0.10` | **`-0.25`** | `-0.12 (≥3 đạn)` / `-0.25` | `-0.05 (≥3 đạn)` / `-0.12` | `-0.05 (≥3 đạn)` / `-0.12` |
| **Phạt hết giờ (Timeout)** | `-3.0` | `-3.0` | `-3.0` | `-3.0` | `-3.0 + 1.5×ΔHP` | `-3.0 + 1.5×ΔHP` | `-3.0 + 1.5×ΔHP` | `-3.0 + 1.5×ΔHP` | **`-7.0 + 1.5×ΔHP`** |

### Ý nghĩa thiết kế của 4 profile chính hiện dùng
* **`SHAPED_V6` (Nấc 0 — Vượt tường & bắn thẳng):** Dẫn đường BFS mượt từng frame giúp AI rẽ vòng qua tường thay vì đâm thẳng; miễn phạt khoảng cách khi đã vào tầm giao tranh `≤ 250px`; chỉ thưởng ngắm nòng khi đang có `LOS`.
* **`SHAPED_V7` (Nấc 1 — Mở khóa đạn nảy tường):** Thưởng **`+5.5`** khi đạn nảy tường trúng địch và giảm nhẹ phạt bắn mù còn `-0.12` khi còn dư đạn (`≥ 3` viên).
* **`SHAPED_V8` (Nấc 2 — Self-Play cơ bản):** Cắt trọng số shaping phụ xuống ~40% để tập trung vào thắng/thua.
* **`SHAPED_V9` (Nấc 3 — Self-Play chống camp góc & tự dính đạn):** Tăng phạt hết giờ (`-7.0`), phạt đứng yên (`-0.03`), phạt ủi tường (`-0.025`) để ép 2 xe chủ động tìm nhau, đồng thời thêm phạt tự dính đạn (`-2.0`) kết hợp với bộ lọc `_is_unsafe_shot()` 2 lần nảy.

---

## 🛠 Yêu cầu môi trường

1. **Godot Engine:** Phiên bản `4.2+` (khuyên dùng `4.3+` / `4.6+`).
2. **Python:** Phiên bản `3.10+` với `PyTorch` và `NumPy`:
   * **macOS Apple Silicon (M1/M2/M3):** dùng `--profile m1` (tự nhận MPS/CPU, `4 envs @ 6x–12x`).
   * **PC GPU NVIDIA (RTX 4060 Ti / CUDA):** dùng `--profile rtx4060ti` (TF32 + cuDNN benchmark, `8–12 envs @ 8x–12x`).

### Cài đặt Python

```bash
cd AI
python3 -m venv .venv

# macOS / Linux:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
# Nếu dùng GPU NVIDIA trên Windows/Linux:
# pip install torch --index-url https://download.pytorch.org/whl/cu121
```

---

## 🎮 Chơi ngay với AI (3 mức độ khó — Tốc độ chuẩn `1.0x`)

Mặc định khi bấm Play `Scenes/level.tscn` trong Godot, game chạy ở tốc độ chuẩn **`1.0x`**.
> **Lưu ý:** Hiện tại `Scenes/level.tscn` đang bật `ai_network_mode = true` trên cả `Player1` và `Player2` để sẵn sàng cho chế độ 2 xe AI tự đấu (`--self_play`, `sim_100_matches.py`, `heatmap_viz.py`). Để **người chơi tự lái `Player1` (`WASD + Space`)** đấu với AI `Player2`, hãy chọn node `Player1` trong Godot Inspector và tắt `Ai Network Mode: OFF`.

1. Mở terminal trong thư mục `AI/` và chọn mức độ khó:
   ```bash
   cd AI
   python3 play_vs_rl.py --difficulty easy    # Dễ (Nấc 0, stochastic temp=1.3)
   python3 play_vs_rl.py --difficulty medium  # Trung bình (Nấc 1, biết bắn nảy tường & né đạn)
   python3 play_vs_rl.py --difficulty hard    # Khó (Nấc 2/3 Self-Play, deterministic)
   ```
   *(Hoặc truyền trực tiếp file bất kỳ: `python3 play_vs_rl.py --weights checkpoints/best_rl_stage2.pt`)*
2. Mở dự án bằng **Godot Engine**, chạy scene `Scenes/level.tscn` (`F5`) và chiến đấu!

---

## 🏋️ Huấn luyện AI (Multi-Env PPO & Pipeline tự động)

### Cách 1: Chạy Nấc 0 nền tảng (0 → 300 vòng)
```bash
cd AI
# MacBook Air M1 (4 env ngầm @ 16x — thêm --watch_one nếu muốn mở 1 cửa sổ xem trực tiếp):
python3 train_rl.py --profile m1 --launch_godot --num_envs 4 --time_scale 16.0 \
  --mask_shoot_without_los --auto_curriculum --iterations 300 \
  --save_path checkpoints/best_rl_sep.pt
```

### Cách 2: Chạy tự động toàn bộ chuỗi sau Nấc 0 (Nấc 1 → Nấc 4)
Pipeline sẽ tự hậu kiểm Nấc 0, chạy Nấc 1 (`SHAPED_V7`), Nấc 2 (`SHAPED_V8` Self-Play + Pool), Nấc 3 (`v3` 90 chiều) và tự đóng gói Nấc 4 ra `Models/ai_difficulties.json` *(có lưu trạng thái tại `AI/checkpoints/pipeline_state.json` để tự resume nếu gián đoạn)*:

```bash
cd AI
# Xem trước kế hoạch & lệnh (không chạy train):
python3 run_training_pipeline.py --profile m1 --num_envs 4 --dry_run

# Chạy tự động trên MacBook Air M1 (tự đợi cổng 11000 trống nếu Nấc 0 đang chạy):
python3 run_training_pipeline.py --profile m1 --num_envs 4 --time_scale 12.0 \
  --stage2_time_scale 10.0 --wait_for_port 11000

# Chạy tự động trên PC RTX 4060 Ti:
python run_training_pipeline.py --profile rtx4060ti --num_envs 12 --time_scale 12.0 \
  --stage2_time_scale 10.0 --godot_bin "C:\Path\To\Godot_v4.exe" --wait_for_port 11000
```

### Cách 3: Train Nấc 3 (`v3` 90 chiều) với `SHAPED_V9` & bản vá BFS/2-bounce (khuyên dùng sau Đợt 4)
Warm-Start từ `checkpoints/best_rl_stage1.pt` *(4/4 hướng khỏe mạnh)* sang `v3` với pool sạch `checkpoints/pool_v9` (chạy 100% ngầm không mở cửa sổ):

```bash
cd AI
mkdir -p checkpoints/pool_v9
cp checkpoints/best_rl_stage1.pt checkpoints/pool_v9/pool_seed_0000_s1.pt
cp checkpoints/best_rl_stage2.pt checkpoints/pool_v9/pool_seed_0300_s2.pt

# Trên MacBook Air M1 (8 nhân, 100% headless):
caffeinate -dims python3 train_rl.py --profile m1 --launch_godot \
  --num_envs 8 --time_scale 16.0 --rollout_steps 2048 --batch_size 128 \
  --obs_version v3 --frame_stack 3 --reward_profile SHAPED_V9 \
  --self_play --pool_dir checkpoints/pool_v9 --pool_save_interval 50 \
  --dynamic_timeout --general_spawn --reset_optimizer \
  --iterations 600 --lr 1.5e-4 --lr_final 3e-5 \
  --entropy_start 0.012 --entropy_end 0.003 \
  --resume checkpoints/best_rl_stage1.pt \
  --save_path checkpoints/best_rl_stage3_v9.pt \
  --metrics_path checkpoints/metrics_stage3_v9.json
```

---

## 🧪 Đánh giá Model, Heatmap & Kiểm thử đơn vị

```bash
# 1. Chạy toàn bộ 26 unit tests (từ thư mục gốc TankArena):
python3 -m unittest discover -s AI/tests -v

# 2. Kiểm tra nhanh 6 tình huống hành vi (không cần mở Godot):
cd AI
python3 eval_rl.py --weights checkpoints/best_rl_stage3_v9.pt --probe_only

# 3. Xuất báo cáo Heatmap di chuyển & đường đạn nảy tường (HTML5 Canvas tương tác, 20 trận ngầm):
python3 heatmap_viz.py --weights checkpoints/best_rl_stage3_v9.pt --matches 20 --launch_godot

# 4. Mô phỏng nhanh 100 trận giữa 2 xe AI (cần mở Godot hoặc launch kèm):
python3 sim_100_matches.py --difficulty hard --matches 100
```

---

## 📚 Tài liệu chi tiết

* [Docs/README.md](Docs/README.md) — Mục lục quy ước phân tách tài liệu `GLOBAL_*` (toàn cục) và `MODEL_CHANGES_*` (model/reward).
* [Docs/GLOBAL_CHANGES.md](Docs/GLOBAL_CHANGES.md) — Tổng hợp thay đổi toàn cục mới nhất (7 bản đồ, cảm biến Egocentric + góc chữ L, `SHAPED_V11→V13`, sửa lỗi gốc).
* [Docs/MODEL_CHANGES_V5.md](Docs/MODEL_CHANGES_V5.md) — Báo cáo Model Đợt 5 (`SHAPED_V10`, pause-during-PPO, Auto-Heatmap).
* [Docs/MODEL_CHANGES_V4.md](Docs/MODEL_CHANGES_V4.md) — Báo cáo Model Đợt 4 (`SHAPED_V9`, bảo vệ bắn dội 2 lần nảy, bất tử `1.0s`).
* [Docs/HUONG_PHAT_TRIEN.md](Docs/HUONG_PHAT_TRIEN.md) — Kế hoạch phát triển tiếp theo: MARL (League/Elo/2v2), Giải đấu LLM Local (Ollama) & phân công Mac Air M1 / PC RTX 4060 Ti.
* [Docs/AI_TRAINING_STAGES_AND_REWARDS.md](Docs/AI_TRAINING_STAGES_AND_REWARDS.md) — Sổ tay Reward Profiles, lộ trình Nấc 0 → Nấc 4 và bảng lệnh đầy đủ.
* [Docs/AI_OPTIMIZATION_ROADMAP.md](Docs/AI_OPTIMIZATION_ROADMAP.md) — Phân tích kỹ thuật không gian quan sát, Reward Shaping & PPO.

---

## 📌 Ghi chú Git

```bash
git status
git add <files>
git commit -m "feat: <mô tả ngắn gọn thay đổi>"
git push origin master
```
