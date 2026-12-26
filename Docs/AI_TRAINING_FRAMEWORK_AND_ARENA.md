# Thiết Kế Bộ Khung Train RL Đa Kiến Trúc & Giải Đấu AI Local (`Tank Arena`)

> **Mục tiêu dài hạn:** Xây dựng nền tảng **Giải đấu AI chạy 100% Local** trên đa bản đồ (`7` bản đồ `1280×720`), vừa hỗ trợ so tài giữa **nhiều kiến trúc RL khác nhau** ở thời gian thực (`12.5 Hz`), vừa mở đường cho kiến trúc lai **LLM Local (`Qwen / DeepSeek / Llama / Gemma / Mistral / Phi`) + RL Local** chạy mượt trên cả **MacBook M1 (8GB RAM)** lẫn **PC RTX 4060 Ti (24GB RAM)**.

---

## 1. Lộ Trình 2 Giai Đoạn

```text
Giai đoạn I (Trọng tâm trước mắt)          Giai đoạn II (Mở rộng giải đấu LLM Local)
─────────────────────────────────          ─────────────────────────────────────────
Bộ khung Train RL Đa Kiến Trúc             Kiến trúc Lai 2 Tầng ("Não Chậm + Não Nhanh")
 • MODEL_REGISTRY (4+ kiến trúc)            • Tầng 2 (0.3–0.5 Hz): LLM Local (Ollama/MLX)
 • Giáo án 1 lệnh (train_curriculum.py)       đọc tóm tắt trận đấu -> chọn chế độ + lý do
 • Đánh giá 7 map (eval_rl.py --scenes)     • Tầng 1 (12.5 Hz): Checkpoint RL thực thi
 • Đấu giải Elo (arena_benchmark.py)          mượt (< 1 ms), hiện suy nghĩ LLM lên HUD
```

---

## 2. Giai Đoạn I — Bộ Khung Train RL Chuẩn Hóa (4 Mảnh Ghép)

Tất cả mảnh ghép đều giữ **tương thích ngược 100%** với toàn bộ checkpoint `V1 → V15` hiện có (`obs=v2/v3`, `discrete_sep`, `discrete`, `continuous`).

### Mảnh 1: Trung tâm Kiến trúc Model (`MODEL_REGISTRY` trong `AI/rl_model.py`)
Gom toàn bộ logic khởi tạo, nhận diện `action_mode` và suy luận `hidden_dim` từ checkpoint về một nguồn chuẩn duy nhất trong `AI/rl_model.py` (dùng chung cho `train_rl.py`, `eval_rl.py`, `play_vs_rl.py`, `OpponentPoolManager` và `arena_benchmark.py`).

Các kiến trúc hỗ trợ chung chuẩn đầu vào `obs=v3` (`90` chiều = `3 × 30` chiều `ego_kinematic_self`) và đầu ra rời rạc `9` hướng lái + `1` nút bắn Bernoulli:

| Mã `--action_mode` | Lớp Model | Đặc điểm kiến trúc | Thế mạnh kỳ vọng |
| :--- | :--- | :--- | :--- |
| `discrete_sep` | `SeparateDiscreteActorCriticTank` *(Đã có)* | 2 mạng MLP tách rời `256→256 + LayerNorm` | Nhanh, nhẹ CPU, làm **Baseline #1** của giải đấu. |
| `discrete_res` | `ResidualActorCriticTank` *(Mới)* | 2–3 khối Residual `x + MLP(LN(x))` (`SiLU`) tách Actor/Critic | Truyền gradient sâu mượt, **ít quên bản đồ cũ** khi trộn 7 map. |
| `discrete_moe` | `MoEActorCriticTank` *(Mới)* | 4 chuyên gia nhỏ + **Router Gating** cho Actor | Tự phân công chuyên gia theo ngữ cảnh (*mê cung / tầm trung / cận chiến / né đạn*). |
| `discrete_radar` | `RadarConvActorCriticTank` *(Mới)* | **Circular Conv1D (360°)** trên 16 tia tường + nhánh Thực thể ghép **Gated Fusion** | Hiểu trực tiếp hình học vòng tròn quanh xe, sắc bén khi ôm cua và né đạn. |
| `discrete_gru` | *(Mở rộng sau)* | Encoder `30` chiều → `GRU(128)` → Actor/Critic | Trí nhớ dài hạn nhiều giây (đón đầu địch sau tường mê cung). |

*Nâng cấp tùy chọn dùng chung:* **Autoregressive Shoot Head** (đầu `shoot` nhìn thêm hành động `move` vừa chọn để tránh bắn lúc đang xoay gấp làm lệch nòng).

---

### Mảnh 2: Giáo Án Huấn Luyện 1 Lệnh (`AI/train_curriculum.py`)
Thay vì chạy thủ công nhiều câu lệnh dài dễ nhầm tham số, `AI/train_curriculum.py` chuẩn hóa thành **1 giáo án 4 bước dùng chung cho mọi kiến trúc** (hỗ trợ `--arch`, `--name`, `--profile m1|rtx4060ti`, `--dry_run`, lưu tiến độ JSON để tự `--resume`):

1. **Stage 1 — Foundation (`SHAPED_V15`, `--scenes all`, `--auto_curriculum --start_stage 0`):**
   - Học lái `ego_kinematic_self`, thoát góc chữ L, ngắm chuẩn và mở dần từ Bot Stage 0 → Stage 3 (`--curriculum_min_wr 0.60`).
2. **Stage 2 — Stage 3 Bot Mastery (`--start_stage 3 --scenes all`):**
   - Luyện trực diện với Stage 3 Bot trên cả 7 bản đồ (~`150` vòng) đến khi vượt cổng **`eval_rl.py` `WR >= 70%`**, `TO = 0%`.
3. **Stage 3 — Self-Play & Pool Quality Gate (`--self_play --scenes all --gamma 0.995`):**
   - Chia từng chặng **`250` vòng** (hạ `lr` theo nấc `1e-4 → 6e-5`, `entropy 0.008 → 0.004`), luôn bật **Pool Quality Gate** (`--pool_max_timeout 0.15 --pool_min_wr 0.35`) và `dynamic_timeout` gọn `20–28s` để chống vòng xoáy câu giờ.
   - Hỗ trợ nạp chung pool đa kiến trúc (Cross-Architecture Self-Play) để các model học cách khắc chế lẫn nhau.
4. **Stage 4 — Bài Thi Tốt Nghiệp (`Graduation`):**
   - Chạy `eval_rl.py --scenes all` + xuất Heatmap tổng hợp 7 map + báo cáo JSON.
   - **Tiêu chuẩn tốt nghiệp vào Giải đấu:**
     - `WR vs Stage 3 Bot >= 65%` *(Mạnh: `>= 75%`)*
     - `TO <= 4%` *(ưu tiên `0%`)*
     - `shoot_p(no_LOS) <= 3%`
     - Heatmap 7 map: `corner_pct <= 3.5%` trên mọi bản đồ.

---

### Mảnh 3: Nâng Cấp Đánh Giá Đa Bản Đồ (`AI/eval_rl.py`)
- Bổ sung cờ **`--scenes`** (mặc định `Scenes/level.tscn` giữ tương thích ngược; hỗ trợ `--scenes all` đánh giá đồng thời trên cả 7 bản đồ và báo cáo chi tiết từng map).
- Nâng cấp `run_behavioral_probe()` tự động khớp với đặc trưng **`ego_kinematic_self`** (`[v_fwd, v_lat, ang_vel, touching_wall, hp, ammo]`) khi checkpoint dùng `SHAPED_V14` / `SHAPED_V15` (giữ nguyên probe World-space cho `V1 → V13`).

---

### Mảnh 4: Đấu Đối Kháng `Model A vs Model B` & Giải Đấu Vòng Tròn
1. **Nâng cấp `AI/play_vs_rl.py`:**
   - Thêm cờ **`--weights_p1`** và **`--weights_p2`** (nếu chỉ truyền `--weights` thì cả 2 xe dùng chung như cũ).
   - Hỗ trợ 2 xe khác kiến trúc hoàn toàn (`obs_version`, `action_mode`, `hidden_dim` độc lập) đấu trực tiếp trên 1 hoặc 7 cửa sổ Godot song song.
2. **Script giải đấu tự động `AI/arena_benchmark.py`:**
   - Nhận danh sách checkpoint (vd: `mlp_v15.pt`, `res_v15.pt`, `moe_v15.pt`, `radar_v15.pt`).
   - Ghép cặp đấu vòng tròn (đảo chiều P1/P2 để loại bỏ sai lệch) chạy headless song song trên cả 7 bản đồ (`--scenes all`).
   - Tính bảng xếp hạng **Elo**, ma trận **Win-Rate đối đầu từng cặp**, tỉ lệ `TO`, thời lượng ván trung bình và xuất báo cáo Markdown + JSON.

---

## 3. Giai Đoạn II — Mở Rộng Lai Ghép `LLM Local + RL Local`

Khi Giai đoạn I đã có sẵn các checkpoint RL chuyên biệt đạt chuẩn (`WR > 70%`), ta lắp thêm **Tầng Chỉ Huy LLM Local** mà **không làm giật game `12.5 Hz`**:

### 3.1. Cơ chế bất đồng bộ 2 luồng (`AI/llm_commander.py`)
- **Luồng chính (`12.5 Hz`, `< 1 ms`):** Đọc trạng thái Godot, gọi checkpoint RL tương ứng với `current_mode` đang kích hoạt (`RUSH` / `KITE` / `SNIPE` / `EVADE`), trả `move_x, move_y, shoot` về Godot ngay lập tức.
- **Luồng nền (`0.3–0.5 Hz`, mỗi `2–3 giây`):** Tóm tắt trạng thái trận đấu (~`60` từ: HP 2 bên, đạn, khoảng cách, có LOS không, vị trí tường/góc) → gửi HTTP POST tới **Ollama** (`http://localhost:11434/api/chat`, `format: "json"`, `num_predict: 40`) → nhận `{"mode": "...", "reason": "..."}` → chuyển công tắc sang kỹ năng RL tương ứng và gửi chuỗi `reason` hiển thị trực tiếp lên HUD Godot.

### 3.2. Bộ Kỹ Năng RL dùng chung cho mọi LLM
Mọi hãng LLM dùng chung **1 bộ kỹ năng RL giống hệt nhau** để so tài công bằng khả năng đọc trận đấu:
- **`RUSH`** *(Áp sát ép góc)*: `best_rl_v14_ego_boost_v3.pt` *(đã có)*.
- **`KITE`** *(Giữ tầm `185–370 px` & xoay lách né đạn)*: `best_rl_v15_s3_v3.pt` / `best_rl_v15_kite_v3.pt` *(đã có / đang nâng `> 70%`)*.
- **`SNIPE`** *(Cấu rỉa Vòng 3 & bắn nảy tường)*: Train thêm 1 profile chuyên tầm xa/ricochet.
- **`EVADE`** *(Phòng thủ né đạn chờ hồi đạn khi còn `1 HP`)*: Train thêm 1 profile ưu tiên sinh tồn.

### 3.3. Phân bổ Model LLM Local theo Phần Cứng

| Môi trường phần cứng | Dàn LLM chạy song song mượt (2 model/trận) | Ghi chú triển khai |
| :--- | :--- | :--- |
| **MacBook M1 (8GB RAM)** | `qwen2.5:1.5b`, `deepseek-r1:1.5b`, `llama3.2:1b`, `gemma3:1b` | Tổng `~2.5 GB` RAM cho 2 model `Q4_K_M`, phản hồi `~0.2–0.3s`; mở `1–2` cửa sổ Godot. |
| **PC RTX 4060 Ti (8GB VRAM / 24GB RAM)** | `qwen2.5:3b`, `llama3.2:3b`, `gemma3:4b`, `phi4-mini` (`3.8B`) | Cả 2 model nằm trọn trong VRAM GPU, phản hồi `~0.15–0.3s`. |
| **PC RTX 4060 Ti (16GB VRAM / 24GB RAM)** | `qwen2.5:7b` / `qwen3:8b`, `deepseek-r1:7b/8b`, `llama3.1:8b`, `mistral:7b`, `gemma3:12b` | Dàn model lớn tư duy sắc bén; có thể bật `OLLAMA_HOST=0.0.0.0:11434` trên PC để Mac M1 gọi qua mạng LAN. |

---

## 4. Checklist Triển Khai Tiếp Theo

- [ ] **Bước 1:** Đẩy Baseline #1 (`SeparateMLP` — `SHAPED_V15`) vượt `WR > 70%` trước Stage 3 Bot (`best_rl_v15_s3_v3.pt` → `best_rl_v15_master_v3.pt`).
- [ ] **Bước 2:** Xây `MODEL_REGISTRY` trong `AI/rl_model.py` + 3 kiến trúc mới (`discrete_res`, `discrete_moe`, `discrete_radar`) + unit test đầy đủ.
- [ ] **Bước 3:** Nâng cấp `AI/eval_rl.py` (`--scenes all` + probe `ego_kinematic_self`) và `AI/play_vs_rl.py` (`--weights_p1` / `--weights_p2`).
- [ ] **Bước 4:** Tạo `AI/train_curriculum.py` (giáo án 1 lệnh) và `AI/arena_benchmark.py` (giải đấu vòng tròn Elo 7 map).
- [ ] **Bước 5:** *(Giai đoạn II)* Tạo `AI/llm_commander.py` nối Ollama/MLX + hiển thị `mode` & `reason` trên `Scenes/ui.tscn`.
