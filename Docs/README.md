# Mục Lục Tài Liệu & Quy Ước Đặt Tên (`Docs/`)

Thư mục `Docs/` phân tách rõ **2 nhóm tài liệu** theo tiền tố tên file để dễ tra cứu khi thay đổi **toàn cục hệ thống** vs thay đổi **mô hình / reward**:

---

## 1. Nhóm Thay Đổi Toàn Cục (`GLOBAL_*.md`)
*Ghi lại các thay đổi ảnh hưởng chung đến Game Engine (Godot), vật lý, bản đồ, cảm biến, sửa lỗi hệ thống và công cụ train/phân tích.*

| File | Nội dung chính |
| :--- | :--- |
| **[GLOBAL_CHANGES.md](GLOBAL_CHANGES.md)** *(Mới nhất)* | Tổng hợp toàn bộ thay đổi toàn cục: 6 bản đồ mới (`Scenes/Maps/`), cảm biến Egocentric + quét vai + góc chữ L, làm mượt `tank_controls`, sửa Sparring Bot & `_is_unsafe_shot()`, 3 Vòng Tròn `SHAPED_V11→V13`, Multi-Map `train_rl.py` & `heatmap_viz.py`. |
| **[GLOBAL_HANDOFF_V1.md](GLOBAL_HANDOFF_V1.md)** | Thay đổi toàn cục đợt bàn giao trước (`tank_controls = true`, va chạm 2 xe, bất tử `1.0s`, bảo vệ bắn dội ban đầu, cầu nối `killfield_adapter.py`). |

---

## 2. Nhóm Thay Đổi Mô Hình & Reward (`MODEL_CHANGES_*.md`)
*Ghi lại từng đợt nâng cấp kiến trúc mạng Neural, không gian quan sát, thuật toán PPO, hàm Reward và kết quả benchmark trọng số.*

| File | Nội dung chính |
| :--- | :--- |
| **[MODEL_CHANGES_V6.md](MODEL_CHANGES_V6.md)** *(Mới nhất)* | Đợt 6: `SHAPED_V14` — 3 vòng chuẩn 7 map (`135 / 155–380 / 560 px`), chống trượt tường lũy tiến, gỡ kẹt vai `24 px`, Shoot-and-Scoot, phễu góc trúng đạn đạo + `aim_snap_assist` 60Hz. |
| **[MODEL_CHANGES_V5.md](MODEL_CHANGES_V5.md)** | Đợt 5: Đồng bộ Pause khi PPO update, collider tròn, `SHAPED_V10`, Auto-Heatmap. |
| **[MODEL_CHANGES_V4.md](MODEL_CHANGES_V4.md)** | Đợt 4: `SHAPED_V9`, bảo vệ bắn dội 2 lần nảy, bất tử `1.0s`, BFS `agent_radius=34`. |
| **[MODEL_CHANGES_V3.md](MODEL_CHANGES_V3.md)** | Đợt 3: Lộ trình Nấc 1–4 (`SHAPED_V7/V8`, Self-Play Pool, `v3` 90 chiều, `eval_rl.py`, Pipeline tự động). |
| **[MODEL_CHANGES_V2.md](MODEL_CHANGES_V2.md)** | Đợt 2: Kiến trúc `discrete_sep` 256×256, Multi-Env Vectorized PPO, `--launch_godot`. |
| **[MODEL_CHANGES_V1.md](MODEL_CHANGES_V1.md)** | Đợt 1: Không gian quan sát `v2` (30 chiều), `SHAPED_V6`, lưới BFS & PPO annealing. |

---

## 3. Tài Liệu Kiến Trúc & Lộ Trình Dài Hạn (`AI_*.md`, `HUONG_PHAT_TRIEN.md`)
* **[AI_TRAINING_FRAMEWORK_AND_ARENA.md](AI_TRAINING_FRAMEWORK_AND_ARENA.md)** *(Mới)* — Thiết kế bộ khung train RL đa kiến trúc (`SeparateMLP`, `ResMLP`, `MoE`, `RadarConv`), giáo án 1 lệnh, giải đấu Elo 7 map & mở rộng lai ghép `LLM Local + RL Local`.
* **[AI_OPTIMIZATION_ROADMAP.md](AI_OPTIMIZATION_ROADMAP.md)** — Phân tích kỹ thuật không gian quan sát, Reward Shaping & PPO.
* **[AI_TRAINING_STAGES_AND_REWARDS.md](AI_TRAINING_STAGES_AND_REWARDS.md)** — Sổ tay chuẩn Reward Profiles và lộ trình Nấc 0 → Nấc 4.
* **[HUONG_PHAT_TRIEN.md](HUONG_PHAT_TRIEN.md)** — Định hướng mở rộng MARL, giải đấu LLM Local & phân công phần cứng.
