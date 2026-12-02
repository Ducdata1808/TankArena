# Hướng Phát Triển Dự Án — Tank Arena (MARL & Giải Đấu LLM Local)

> **Mục đích file này:** Ghi lại định hướng mở rộng tiếp theo cho nhóm **2 người** (sử dụng **MacBook Air M1** + **PC RTX 4060 Ti**), tập trung vào 2 trụ cột chính: **(1) Học tăng cường đa tác tử (MARL)** và **(2) Tái hiện giải đấu xe tăng giữa các LLM Local khác hãng** (kiểu *GPT vs Gemini vs Claude vs DeepSeek*), kết hợp với con AI RL tự train làm "Trùm cuối".

---

## 1. Nền Tảng Đã Hoàn Thành (Điểm Xuất Phát)

* **Game Engine (Godot 4.x):** 8 cơ chế Reward (`LEGACY_V1 → SHAPED_V8`), lưới dẫn đường BFS tự co giãn theo kích thước map (`PathDistanceGrid`), random spawn tổng quát, timeout động, hỗ trợ `--self-play` (2 xe TCP/sân) và tốc độ mặc định `1.0x` khi người chơi đấu trực tiếp.
* **RL Multi-Env PPO:** `SeparateDiscreteActorCriticTank (256×256 + LayerNorm)`, không gian quan sát `v1 (23)` / `v2 (30)` / `v3 (90 chiều Frame Stacking + Warm-Start v2→v3)`, Self-Play + `OpponentPoolManager` (sort chuẩn theo thứ tự thời gian, bốc 80% gần / 20% cũ).
* **Pipeline tự động & Đóng gói Nấc 4:** Đã chạy trọn bộ Nấc 0 → Nấc 4, kiểm chuẩn `26/26` unit tests PASS, đóng gói sẵn 3 mức độ khó (`Models/ai_easy.pt`, `ai_medium.pt` `76.7% WR`, `ai_hard.pt` `80.0% WR`) và chia sẻ đầy đủ cả `Models/` lẫn `AI/checkpoints/` trên `origin/master`.

---

## 2. Trụ Cột A — Mở Rộng Học Tăng Cường Đa Tác Tử (MARL)

### Giá trị cốt lõi MARL mang lại cho dự án
1. **Vượt trần kỹ năng Bot viết tay (Emergent Strategies):** AI tự phát sinh chiến thuật nâng cao (bắn nảy tường qua góc khuất, giữ cự ly, nhử đạn, ép góc).
2. **Giáo trình độ khó tự nhiên & vô hạn:** Đối thủ mạnh lên song song với tốc độ học của AI.
3. **Chống học tủ (Generalization):** Đấu với nhiều phong cách đối thủ giúp AI ứng biến tốt trước người chơi thật.
4. **Chạy 60 FPS siêu nhẹ (`< 1 ms/bước`):** Hoạt động mượt trên mọi laptop mà không tốn GPU khủng lúc chơi.
5. **Mở rộng tự nhiên sang nhiều thể thức:** `1v1` đối kháng, `3–4` xe loạn chiến (*Free-for-All*), hoặc `2v2` đồng đội (*MAPPO*).
6. **Hệ sinh thái độ khó & Elo khách quan:** Tự sinh sẵn các cấp độ chơi và thước đo sức mạnh bằng điểm Elo.

*(Thách thức cần luôn kiểm soát: môi trường không dừng gây quên bài / vòng lặp Kéo–Búa–Bao → giải bằng Opponent Pool, League và Benchmark cố định.)*

### Các hạng mục MARL tiếp theo (theo thứ tự ưu tiên)

1. **Giải đấu vòng tròn + Bảng xếp hạng Elo & Trình xem AI vs AI (`AI/arena_tournament.py`, `AI/watch_ai_vs_ai.py`):**
   * Cho toàn bộ checkpoint hiện có (`ai_easy`, `ai_medium`, `ai_hard`, `best_rl_stage3`, các bản `pool_iter_*`) đấu vòng tròn để tính điểm **Elo thật**.
   * Mở cửa sổ Godot trực tiếp xem 2 model bất kỳ tự đấu nhau kèm bảng tỷ số.
2. **Tinh chỉnh `SHAPED_V9` (chống tự bắn trúng mình ở Self-Play):**
   * Thêm phạt riêng khi tự dính đạn nảy tường (`self_hit_extra_penalty = -2.0`) và giữ `blind_shot_penalty_high_ammo = -0.10` để AI bắn nảy tường thông minh và giữ mạng tốt hơn.
3. **League Training (Kiểu DeepMind AlphaStar — `AI/train_league.py`):**
   * Nuôi đồng thời **3–4 model độc lập cùng đấu & cùng học**:
     * **Main Agent:** Đánh thắng toàn bộ quần thể.
     * **Exploiter:** Chuyên tìm điểm yếu để khắc chế *Main Agent*.
     * **Specialists:** *Rusher* (áp sát nhanh), *Ricochet Sniper* (ưu tiên đạn nảy tường), *Kiter* (giữ khoảng cách, né đạn).
   * Có thể nâng cấp thêm **PSRO** (chọn cặp đối đầu theo phân phối Nash từ ma trận tỷ lệ thắng).
4. **Nâng cấp kiến trúc & mở rộng thể thức đấu:**
   * **Nấc 3 dài hạn trên RTX 4060 Ti:** Train `v3` (Frame Stacking 90 chiều) thêm `1.000+` vòng với `--general_spawn` + `--dynamic_timeout` trên nhiều bố cục map mới.
   * **Recurrent PPO (`MLP + GRU`):** Giúp AI nhớ vị trí địch vừa khuất sau tường 2–3 giây trước và ước lượng lượng đạn địch.
   * **Chế độ nhiều xe (`4 xe Free-for-All` / `2v2`):** Dùng **IPPO** (loạn chiến) hoặc **MAPPO — Centralized Critic** (đồng đội 2v2 phối hợp kẹp góc) kết hợp **Entity Attention** để đọc nhiều xe & nhiều đạn cùng lúc.

---

## 3. Trụ Cột B — Tái Hiện Giải Đấu Xe Tăng Giữa Các LLM Local

Mục tiêu: Tái hiện các giải đấu kiểu **GPT vs Gemini vs Claude vs DeepSeek** chạy **100% local qua Ollama** (`http://localhost:11434/api/chat` + Structured Output JSON), không tốn phí API.

### Bộ 6 họ LLM Local khác hãng, năng lực tương đương

| Đại diện (Hãng phát triển) | Bản nhẹ cho **MacBook Air M1 (8GB RAM)** | Bản mạnh cho **PC RTX 4060 Ti (8–16GB VRAM)** | Cá tính nổi bật |
| :--- | :--- | :--- | :--- |
| **DeepSeek** *(DeepSeek AI)* | `deepseek-r1:1.5b` / `deepseek-r1:7b` | `deepseek-r1:8b` | Suy luận logic từng bước, tính góc nảy tường sắc |
| **Gemma** *(Google — họ Gemini)* | `gemma3:4b` *(hoặc `gemma2:2b`)* | `gemma3:12b` *(Q4)* / `gemma2:9b` | Phản xạ cân bằng, xuất JSON cực chuẩn |
| **Qwen** *(Alibaba)* | `qwen2.5:3b` / `qwen2.5-coder:3b` | `qwen3:8b` / `qwen2.5-coder:7b` | Mạnh vượt trội về toán tọa độ, hình học & viết code |
| **Llama** *(Meta)* | `llama3.2:3b` | `llama3.1:8b` | Quyết đoán, ổn định, tốc độ phản hồi nhanh |
| **Mistral** *(Mistral AI)* | `ministral:3b` | `mistral:7b` / `mistral-nemo:12b` | Lối đánh táo bạo, ít vòng vo |
| **Phi** *(Microsoft)* | `phi4-mini` (`3.8b`) | `phi4-mini` / `phi4:14b` *(16GB VRAM)* | Model nhỏ nhưng điểm suy luận & toán/code rất cao |

### 2 thể thức giải đấu LLM Local có thể triển khai

1. **Thể thức 1 — Live LLM Arena (LLM cầm lái trực tiếp + hiện "suy nghĩ"):**
   * Mỗi `0.25s–0.4s` game time, Godot gửi trạng thái tóm tắt *(vị trí, máu, đạn, hướng địch, tường chắn, đạn lao tới)* cho cả 2 LLM song song.
   * Mỗi LLM trả JSON gọn: `{"reason": "...", "move": "right_up", "shoot": true}`.
   * Dùng cơ chế **Step-Sync** (tạm dừng vật lý khi chờ cả 2 LLM trả lời xong rồi mới chạy tiếp `0.3s`) để công bằng 100% giữa model nghĩ sâu (`DeepSeek-R1`) và model nhanh (`Gemma`/`Llama`), kèm hiển thị hộp suy nghĩ trên HUD.
2. **Thể thức 2 — LLM Code-Battle (60 FPS siêu mượt):**
   * Cung cấp cùng 1 đặc tả API cảm biến (16 tia tường, hướng BFS, địch, đạn) cho 6 LLM local → mỗi model tự viết 1 script bot riêng (`AI/llm_bots/bot_<model>.py`).
   * Có thể chạy **vòng tiến hóa code (Iterative Self-Improvement)**: sau mỗi vòng thua, đưa thống kê trận thua lại cho LLM tự nâng cấp code bot của mình rồi tái đấu.
3. **Thể thức giao hữu đặc biệt — "Final Boss Challenge":**
   * Đưa chính con **RL PPO (`Models/ai_hard.pt`, 80% WR)** do nhóm tự train vào làm **"Trùm cuối"** để đấu trực tiếp với nhà vô địch của giải đấu LLM Local!

---

## 4. Phân Công Phần Cứng & Quy Trình Phối Hợp Nhóm 2 Người

| Máy | Nhiệm vụ tối ưu | Lưu ý kỹ thuật |
| :--- | :--- | :--- |
| **MacBook Air M1** | • Thiết kế map mới, UI giải đấu (tên model, bảng tỷ số/Elo, khung suy nghĩ)<br>• Train nhanh & thử nghiệm **MARL 1v1** (`--profile m1`, `4 envs`)<br>• Viết & test khung gọi Ollama bằng model nhỏ (`1.5B–3B`) | Không chạy đồng thời 2 LLM `7B+` trên Air M1 để tránh tràn RAM / nóng máy |
| **PC RTX 4060 Ti** | • **Chạy giải đấu LLM Local chính thức** qua Ollama (`7B–14B`)<br>• Chạy **MARL hạng nặng**: League 3–4 model, Nấc 3 `v3` `1.000+` vòng, chế độ 4 xe / 2v2 (`--profile rtx4060ti --num_envs 12`) | • Bản **8GB VRAM:** đấu live 2 LLM ưu tiên cặp `3B–4B` để nằm gọn cùng lúc trong VRAM (không mất thời gian swap model); dùng `7B–9B` cho Code-Battle.<br>• Bản **16GB VRAM:** giữ cùng lúc 2 model `7B–8B` trong VRAM hoặc chạy đơn lẻ tới `12B–14B`. |

* **Đồng bộ giữa 2 máy qua Git (`origin/master`):** Toàn bộ mã nguồn, `Models/` và `AI/checkpoints/` đều đã được theo dõi trên Git — máy này làm xong chỉ cần `git push origin master`, máy kia `git pull origin master` là dùng tiếp ngay.

---

## 5. Danh Mục Toàn Bộ File Tài Liệu (`.md`) Hiện Có Trong Dự Án

| # | File | Vai trò chính | Khi nào nên mở đọc? |
| :-: | :--- | :--- | :--- |
| 1 | [README.md](file:///Users/giabao/Desktop/GitHub/TankArena/README.md) | Trang giới thiệu tổng quan, cấu trúc dự án, bảng 8 cơ chế thưởng/phạt, cài đặt & lệnh chạy nhanh | Khi mới clone repo, hướng dẫn đồng đội chạy game/train |
| 2 | [Docs/HUONG_PHAT_TRIEN.md](file:///Users/giabao/Desktop/GitHub/TankArena/Docs/HUONG_PHAT_TRIEN.md) | ***(File này)*** Định hướng mở rộng MARL (League/Elo/2v2), Giải đấu LLM Local (Ollama) & phân công 2 máy | Khi lên kế hoạch tính năng tiếp theo hoặc chuẩn bị slide/báo cáo |
| 3 | [Docs/AI_TRAINING_STAGES_AND_REWARDS.md](file:///Users/giabao/Desktop/GitHub/TankArena/Docs/AI_TRAINING_STAGES_AND_REWARDS.md) | Sổ tay kỹ thuật chuẩn về 8 Reward Profiles (`V1 → V8`), lộ trình Nấc 0 → Nấc 4 & pipeline tự động | Trước khi bắt đầu bất kỳ đợt train RL mới nào hoặc thêm `SHAPED_V9+` |
| 4 | [Docs/AI_OPTIMIZATION_ROADMAP.md](file:///Users/giabao/Desktop/GitHub/TankArena/Docs/AI_OPTIMIZATION_ROADMAP.md) | Phân tích sâu nguyên lý tối ưu không gian quan sát, Reward Shaping và siêu tham số PPO | Khi cần hiểu lý do thiết kế thuật toán hoặc gỡ lỗi hội tụ PPO |
| 5 | [Docs/CHANGE_REPORT.md](file:///Users/giabao/Desktop/GitHub/TankArena/Docs/CHANGE_REPORT.md) | Báo cáo thay đổi **Đợt 1** (`v2` 30 chiều + `SHAPED_V6` + BFS + PPO annealing) | Tham chiếu lịch sử nâng cấp từ bản gốc lên `v2` |
| 6 | [Docs/CHANGE_REPORT_V2.md](file:///Users/giabao/Desktop/GitHub/TankArena/Docs/CHANGE_REPORT_V2.md) | Báo cáo thay đổi **Đợt 2** (`discrete_sep` 256×256 + Multi-Env Vectorized PPO + `--launch_godot`) | Tham chiếu bước nhảy hiệu năng & xóa rung tại chỗ |
| 7 | [Docs/CHANGE_REPORT_V3.md](file:///Users/giabao/Desktop/GitHub/TankArena/Docs/CHANGE_REPORT_V3.md) | Báo cáo thay đổi **Đợt 3** (Nấc 1–4: `SHAPED_V7/V8`, Self-Play Pool, `v3` Frame Stacking, `eval_rl.py`, pipeline tự động) | Tham chiếu toàn bộ tính năng mới nhất trước giai đoạn mở rộng |
