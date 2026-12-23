# Tổng Hợp Thay Đổi So Với Commit Gần Nhất

Tài liệu này liệt kê các thay đổi mới nhất được thực hiện trước khi bàn giao dự án.

---

## 1. Cập Nhật Cơ Chế Điều Khiển & Vật Lý Trong Game (Godot)

- **[Scripts/player.gd](file:///c:/Users/Admin/Documents/Games/tank-arena/Scripts/player.gd)**:
  - Chuyển `tank_controls` sang `true` (điều khiển kiểu xe tăng: xoay trái/phải + tiến/lùi).
  - Bật va chạm vật lý giữa các xe tăng (`set_collision_mask_value(1, true)`) để 2 tank không còn đi xuyên hoặc chồng lấn lên nhau.
  - Thêm cơ chế bất tử `1.0` giây (`invincible_duration`) khi trúng đạn kèm hiệu ứng nhấp nháy giữa màu đỏ và màu gốc.
- **[Scripts/level.gd](file:///c:/Users/Admin/Documents/Games/tank-arena/Scripts/level.gd)**:
  - Bật lại màn hình `game_over.tscn` khi chơi trực tiếp (`show_game_over_when_playing = true`), đồng thời vẫn giữ tự động reset vòng đấu khi chạy huấn luyện/đánh giá qua CLI.
- **[Scripts/ai_network_controller.gd](file:///c:/Users/Admin/Documents/Games/tank-arena/Scripts/ai_network_controller.gd)**:
  - Thêm cơ chế kiểm tra an toàn trước khi bắn (`_is_unsafe_shot()`):
    - Chặn bắn nếu tường nằm quá gần trước nòng (`min_wall_shoot_distance = 90.0`).
    - Chặn các phát bắn có đường phản xạ dội ngược trùng với đường đạn bắn ra (`block_back_reflection_cos = -0.88`).
  - Bổ sung logic tính điểm thưởng né đạn (`dodge_bullet_reward`) khi bot di chuyển ra xa khỏi viên đạn đang bay gần.

---

## 2. Cập Nhật Hệ Thống Điểm Thưởng (Rewards) & Action Space

- **[Scripts/reward_profiles.gd](file:///c:/Users/Admin/Documents/Games/tank-arena/Scripts/reward_profiles.gd)**:
  - Giảm ưu tiên lao sát vào đối thủ (`approach_reward_per_px` giảm, `approach_combat_range_px` tăng).
  - Tăng thưởng cho các phát bắn thẳng có tầm nhìn (`aimed_shot_reward`, `aim_reward`), tăng phạt tự bắn dính bản thân (`self_hit_extra_penalty`) và phạt bắn mù (`blind_shot_penalty`).
  - Thêm `dodge_bullet_reward` để khuyến khích AI né đạn.
- **[AI/rl_model.py](file:///c:/Users/Admin/Documents/Games/tank-arena/AI/rl_model.py)**:
  - Cập nhật `DISCRETE_MOVE_TABLE` cho phù hợp với `tank_controls = true` (9 tổ hợp xoay trái/phải + tiến/lùi/đứng yên).

---

## 3. Tích Hợp Cầu Nối Thử Nghiệm Với Killfield (Python)

- **[AI/killfield_adapter.py](file:///c:/Users/Admin/Documents/Games/tank-arena/AI/killfield_adapter.py)**:
  - Chuyển đổi không gian quan sát từ `state` của Godot sang vector `1290` chiều của Killfield (`godot_state_to_killfield_obs`).
  - Chuyển đổi hành động `129` hướng + bắn của Killfield sang lệnh `(move_x, move_y, shoot)` cho Godot (`killfield_action_to_godot`).
- **[AI/play_vs_killfield.py](file:///c:/Users/Admin/Documents/Games/tank-arena/AI/play_vs_killfield.py)**:
  - Socket Server cho phép chạy đấu trực tiếp **Human vs Killfield AI** trên `Player2` trong Godot.

---

## 4. Cấu Hình Git (`.gitignore`)

- Thêm các định dạng file trọng số (`*.pt`, `*.pth`, `*.onnx`, `*.safetensors`) và thư mục tham chiếu `killfield/` vào `.gitignore` để giữ repository gọn nhẹ khi push/pull.
