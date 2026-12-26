class_name RewardProfiles

enum Profile {
	LEGACY_V1,
	SHAPED_V2,
	SHAPED_V3,
	SHAPED_V4,
	SHAPED_V5,
	SHAPED_V6,
	SHAPED_V7,
	SHAPED_V8,
	SHAPED_V9,
	SHAPED_V10,
	SHAPED_V11,
	SHAPED_V12,
	SHAPED_V13,
	SHAPED_V14,
	SHAPED_V15,
}

static var active_profile: Profile = Profile.SHAPED_V6

static func parse_profile_name(profile_name: String) -> int:
	## Chuyển đổi tên cấu hình reward dạng chuỗi sang giá trị enum Profile tương ứng.
	match profile_name.strip_edges().to_upper():
		"LEGACY_V1", "V1":
			return Profile.LEGACY_V1
		"SHAPED_V2", "V2":
			return Profile.SHAPED_V2
		"SHAPED_V3", "V3":
			return Profile.SHAPED_V3
		"SHAPED_V4", "V4":
			return Profile.SHAPED_V4
		"SHAPED_V5", "V5":
			return Profile.SHAPED_V5
		"SHAPED_V6", "V6":
			return Profile.SHAPED_V6
		"SHAPED_V7", "V7":
			return Profile.SHAPED_V7
		"SHAPED_V8", "V8":
			return Profile.SHAPED_V8
		"SHAPED_V9", "V9":
			return Profile.SHAPED_V9
		"SHAPED_V10", "V10":
			return Profile.SHAPED_V10
		"SHAPED_V11", "V11":
			return Profile.SHAPED_V11
		"SHAPED_V12", "V12":
			return Profile.SHAPED_V12
		"SHAPED_V13", "V13":
			return Profile.SHAPED_V13
		"SHAPED_V14", "V14":
			return Profile.SHAPED_V14
		"SHAPED_V15", "V15":
			return Profile.SHAPED_V15
		_:
			return -1

static func get_config(profile: Profile = active_profile) -> Dictionary:
	## Trả về từ điển chứa toàn bộ thông số điểm thưởng và điểm phạt cho Profile đã chọn.
	match profile:
		Profile.LEGACY_V1:
			return {
				"name": "LEGACY_V1",
				"hit_enemy": 4.0,
				"self_hit_extra_penalty": -3.0,
				"wall_bounce": 0.02,
				"take_damage": -3.0,
				"die": -10.0,
				"win": 10.0,
				"time_penalty": -0.005,
				"use_shaping": false,
				"use_path_distance": false,
				"approach_combat_range_px": 250.0,
				"approach_reward_per_px": 0.0,
				"aim_angle_threshold_rad": 0.35,
				"aim_reward": 0.0,
				"stuck_move_threshold_px": 2.0,
				"stuck_penalty": 0.0,
				"use_wall_milestones": false,
				"wall_1_milestone_reward": 0.0,
				"wall_2_milestone_reward": 0.0,
				"first_los_reward": 0.0,
				"wall_collision_penalty": 0.0,
				"use_purposeful_shooting": false,
				"aimed_shot_reward": 0.0,
				"blind_shot_penalty": 0.0,
				"timeout_base_penalty": -3.0,
				"timeout_hp_diff_weight": 0.0,
			}
		Profile.SHAPED_V2:
			return {
				"name": "SHAPED_V2",
				"hit_enemy": 4.0,
				"self_hit_extra_penalty": -3.0,
				"wall_bounce": 0.0,
				"take_damage": -3.0,
				"die": -10.0,
				"win": 10.0,
				"time_penalty": -0.01,
				"use_shaping": true,
				"use_path_distance": false,
				"approach_combat_range_px": 250.0,
				"approach_reward_per_px": 0.005,
				"aim_angle_threshold_rad": 0.35,
				"aim_reward": 0.01,
				"stuck_move_threshold_px": 2.0,
				"stuck_penalty": -0.02,
				"use_wall_milestones": false,
				"wall_1_milestone_reward": 0.0,
				"wall_2_milestone_reward": 0.0,
				"first_los_reward": 0.0,
				"wall_collision_penalty": 0.0,
				"use_purposeful_shooting": false,
				"aimed_shot_reward": 0.0,
				"blind_shot_penalty": 0.0,
				"timeout_base_penalty": -3.0,
				"timeout_hp_diff_weight": 0.0,
			}
		Profile.SHAPED_V3:
			return {
				"name": "SHAPED_V3",
				"hit_enemy": 4.0,
				"self_hit_extra_penalty": -3.0,
				"wall_bounce": 0.0,
				"take_damage": -3.0,
				"die": -10.0,
				"win": 10.0,
				"time_penalty": -0.01,
				"use_shaping": true,
				"use_path_distance": false,
				"approach_combat_range_px": 250.0,
				"approach_reward_per_px": 0.005,
				"aim_angle_threshold_rad": 0.35,
				"aim_reward": 0.01,
				"stuck_move_threshold_px": 2.0,
				"stuck_penalty": -0.02,
				"use_wall_milestones": true,
				"wall_1_milestone_reward": 2.0,
				"wall_2_milestone_reward": 3.0,
				"first_los_reward": 1.5,
				"wall_collision_penalty": -0.03,
				"use_purposeful_shooting": false,
				"aimed_shot_reward": 0.0,
				"blind_shot_penalty": 0.0,
				"timeout_base_penalty": -3.0,
				"timeout_hp_diff_weight": 0.0,
			}
		Profile.SHAPED_V4:
			return {
				"name": "SHAPED_V4",
				"hit_enemy": 4.0,
				"self_hit_extra_penalty": -3.0,
				"wall_bounce": 0.0,
				"take_damage": -3.0,
				"die": -10.0,
				"win": 10.0,
				"time_penalty": -0.01,
				"use_shaping": true,
				"use_path_distance": false,
				"approach_combat_range_px": 250.0,
				"approach_reward_per_px": 0.005,
				"aim_angle_threshold_rad": 0.35,
				"aim_reward": 0.01,
				"stuck_move_threshold_px": 2.0,
				"stuck_penalty": -0.02,
				"use_wall_milestones": true,
				"wall_1_milestone_reward": 2.0,
				"wall_2_milestone_reward": 3.0,
				"first_los_reward": 1.5,
				"wall_collision_penalty": -0.03,
				"use_purposeful_shooting": true,
				"aimed_shot_reward": 0.15,
				"blind_shot_penalty": -0.10,
				"timeout_base_penalty": -3.0,
				"timeout_hp_diff_weight": 0.0,
			}
		Profile.SHAPED_V5:
			# SHAPED_V5: Khoảng cách đường đi vòng tường (BFS Pathfinding) tổng quát cho mọi bản đồ & random spawn,
			# giảm chồng chéo phạt chạm tường/đứng yên, giữ bắn có chủ đích + LOS + phạt timeout theo chênh lệch máu.
			return {
				"name": "SHAPED_V5",
				"hit_enemy": 4.0,
				"self_hit_extra_penalty": -3.0,
				"wall_bounce": 0.0,
				"take_damage": -3.0,
				"die": -10.0,
				"win": 10.0,
				"time_penalty": -0.008,
				"use_shaping": true,
				"use_path_distance": true,
				"smooth_path_distance": false,
				"approach_combat_range_px": 250.0,
				"approach_reward_per_px": 0.005,
				"aim_angle_threshold_rad": 0.35,
				"aim_reward": 0.01,
				"aim_requires_los": false,
				"stuck_move_threshold_px": 2.0,
				"stuck_penalty": -0.01,
				"use_wall_milestones": false,
				"wall_1_milestone_reward": 0.0,
				"wall_2_milestone_reward": 0.0,
				"first_los_reward": 1.5,
				"wall_collision_penalty": -0.015,
				"use_purposeful_shooting": true,
				"aimed_shot_reward": 0.15,
				"blind_shot_penalty": -0.10,
				"timeout_base_penalty": -3.0,
				"timeout_hp_diff_weight": 1.5,
			}
		Profile.SHAPED_V6:
			# SHAPED_V6: Tinh chỉnh từ V5:
			# 1. Tăng tương phản bắn có chủ đích (+0.35 khi có LOS + ngắm chuẩn / -0.25 khi bắn mù)
			# 2. Chỉ thưởng aim_reward (+0.02) khi ĐANG CÓ LOS (không kéo xe quay vào tường)
			# 3. Nội suy khoảng cách BFS mượt từng frame (smooth_path_distance = true)
			return {
				"name": "SHAPED_V6",
				"hit_enemy": 4.0,
				"ricochet_hit_bonus": 4.0,
				"self_hit_extra_penalty": -3.0,
				"wall_bounce": 0.0,
				"take_damage": -3.0,
				"die": -10.0,
				"win": 10.0,
				"time_penalty": -0.008,
				"use_shaping": true,
				"use_path_distance": true,
				"smooth_path_distance": true,
				"approach_combat_range_px": 420.0,
				"approach_reward_per_px": 0.001,
				"aim_angle_threshold_rad": 0.35,
				"aim_reward": 0.04,
				"aim_requires_los": true,
				"dodge_bullet_reward": 0.15,
				"stuck_move_threshold_px": 2.0,
				"stuck_penalty": -0.01,
				"use_wall_milestones": false,
				"wall_1_milestone_reward": 0.0,
				"wall_2_milestone_reward": 0.0,
				"first_los_reward": 1.5,
				"wall_collision_penalty": -0.015,
				"use_purposeful_shooting": true,
				"aimed_shot_reward": 0.65,
				"blind_shot_penalty": -0.30,
				"timeout_base_penalty": -3.0,
				"timeout_hp_diff_weight": 1.5,
			}
		Profile.SHAPED_V7:
			# SHAPED_V7 (Nấc 1 - Mở khóa bắn đạn nảy tường & giao tranh tay đôi):
			# 1. Thưởng đặc biệt +5.5 khi bắn đạn nảy tường (bounces >= 1) trúng địch (thay vì +4.0)
			# 2. Giảm nhẹ phạt bắn mù từ -0.25 -> -0.12 khi đạn còn dư (ammo >= 3) để dám thử trickshot,
			#    vẫn giữ phạt -0.25 nếu cố xả khi sắp cạn đạn (ammo <= 2)
			return {
				"name": "SHAPED_V7",
				"hit_enemy": 4.0,
				"ricochet_hit_bonus": 5.5,
				"self_hit_extra_penalty": -3.0,
				"wall_bounce": 0.0,
				"take_damage": -3.0,
				"die": -10.0,
				"win": 10.0,
				"time_penalty": -0.008,
				"use_shaping": true,
				"use_path_distance": true,
				"smooth_path_distance": true,
				"approach_combat_range_px": 420.0,
				"approach_reward_per_px": 0.001,
				"aim_angle_threshold_rad": 0.35,
				"aim_reward": 0.04,
				"aim_requires_los": true,
				"dodge_bullet_reward": 0.15,
				"stuck_move_threshold_px": 2.0,
				"stuck_penalty": -0.01,
				"use_wall_milestones": false,
				"wall_1_milestone_reward": 0.0,
				"wall_2_milestone_reward": 0.0,
				"first_los_reward": 1.5,
				"wall_collision_penalty": -0.015,
				"use_purposeful_shooting": true,
				"aimed_shot_reward": 0.65,
				"blind_shot_penalty": -0.30,
				"blind_shot_penalty_high_ammo": -0.12,
				"blind_shot_high_ammo_threshold": 3,
				"timeout_base_penalty": -3.0,
				"timeout_hp_diff_weight": 1.5,
			}
		Profile.SHAPED_V8:
			# SHAPED_V8 (Nấc 2 & Nấc 3 - Self-Play):
			# Giảm dần trọng số shaping (BFS/aim/LOS/purposeful shot) xuống ~40% so với V6/V7
			# để AI ưu tiên tuyệt đối mục tiêu thắng ván (+4.0/+5.5/+10.0 vs -3.0/-10.0) và sáng tạo chiến thuật.
			return {
				"name": "SHAPED_V8",
				"hit_enemy": 4.0,
				"ricochet_hit_bonus": 5.5,
				"self_hit_extra_penalty": -3.0,
				"wall_bounce": 0.0,
				"take_damage": -3.0,
				"die": -10.0,
				"win": 10.0,
				"time_penalty": -0.004,
				"use_shaping": true,
				"use_path_distance": true,
				"smooth_path_distance": true,
				"approach_combat_range_px": 250.0,
				"approach_reward_per_px": 0.002,
				"aim_angle_threshold_rad": 0.35,
				"aim_reward": 0.008,
				"aim_requires_los": true,
				"stuck_move_threshold_px": 2.0,
				"stuck_penalty": -0.01,
				"use_wall_milestones": false,
				"wall_1_milestone_reward": 0.0,
				"wall_2_milestone_reward": 0.0,
				"first_los_reward": 0.6,
				"wall_collision_penalty": -0.01,
				"use_purposeful_shooting": true,
				"aimed_shot_reward": 0.15,
				"blind_shot_penalty": -0.12,
				"blind_shot_penalty_high_ammo": -0.05,
				"blind_shot_high_ammo_threshold": 3,
				"timeout_base_penalty": -3.0,
				"timeout_hp_diff_weight": 1.5,
			}
		Profile.SHAPED_V9:
			# SHAPED_V9 (Self-Play chống camp góc & tự bắn trúng mình):
			# Xây trên SHAPED_V8: phạt nặng hơn khi đứng yên/ủi tường/hết giờ để ép 2 xe chủ động tìm nhau,
			# đồng thời thêm self_hit_extra_penalty (-2.0) để hạn chế tự dính đạn nảy tường.
			return {
				"name": "SHAPED_V9",
				"hit_enemy": 4.0,
				"ricochet_hit_bonus": 5.5,
				"self_hit_extra_penalty": -2.0,
				"wall_bounce": 0.0,
				"take_damage": -3.0,
				"die": -10.0,
				"win": 10.0,
				"time_penalty": -0.005,
				"use_shaping": true,
				"use_path_distance": true,
				"smooth_path_distance": true,
				"approach_combat_range_px": 250.0,
				"approach_reward_per_px": 0.002,
				"aim_angle_threshold_rad": 0.35,
				"aim_reward": 0.008,
				"aim_requires_los": true,
				"stuck_move_threshold_px": 2.0,
				"stuck_penalty": -0.03,
				"use_wall_milestones": false,
				"wall_1_milestone_reward": 0.0,
				"wall_2_milestone_reward": 0.0,
				"first_los_reward": 0.6,
				"wall_collision_penalty": -0.025,
				"use_purposeful_shooting": true,
				"aimed_shot_reward": 0.15,
				"blind_shot_penalty": -0.12,
				"blind_shot_penalty_high_ammo": -0.05,
				"blind_shot_high_ammo_threshold": 3,
				"timeout_base_penalty": -7.0,
				"timeout_hp_diff_weight": 1.5,
			}
		Profile.SHAPED_V10:
			# SHAPED_V10 (Self-Play chống bám đuôi & giữ cự ly giao tranh chuẩn):
			# 1. Chỉ thưởng tiến gần theo BFS khi KHUẤT TƯỜNG (approach_only_without_los = true) và > 340px
			# 2. Phạt áp sát quá gần (< 140px: -0.025/bước) để xóa hoàn toàn trò bám đuôi xoay vòng
			# 3. Thưởng nhẹ (+0.012/bước) khi có LOS và giữ cự ly bắn tối ưu (180px - 420px)
			# 4. Giữ đầy đủ chống camp góc (-7.0 timeout, -0.03 stuck, -0.025 wall) & chống tự dính đạn (-2.0)
			return {
				"name": "SHAPED_V10",
				"hit_enemy": 4.0,
				"ricochet_hit_bonus": 5.5,
				"self_hit_extra_penalty": -2.0,
				"wall_bounce": 0.0,
				"take_damage": -3.0,
				"die": -10.0,
				"win": 10.0,
				"time_penalty": -0.005,
				"use_shaping": true,
				"use_path_distance": true,
				"smooth_path_distance": true,
				"approach_only_without_los": true,
				"approach_combat_range_px": 340.0,
				"approach_reward_per_px": 0.0025,
				"too_close_range_px": 140.0,
				"too_close_penalty": -0.025,
				"optimal_range_min_px": 180.0,
				"optimal_range_max_px": 420.0,
				"optimal_range_los_reward": 0.012,
				"aim_angle_threshold_rad": 0.35,
				"aim_reward": 0.01,
				"aim_requires_los": true,
				"stuck_move_threshold_px": 2.0,
				"stuck_penalty": -0.03,
				"use_wall_milestones": false,
				"wall_1_milestone_reward": 0.0,
				"wall_2_milestone_reward": 0.0,
				"first_los_reward": 0.6,
				"wall_collision_penalty": -0.025,
				"use_purposeful_shooting": true,
				"aimed_shot_reward": 0.15,
				"blind_shot_penalty": -0.12,
				"blind_shot_penalty_high_ammo": -0.05,
				"blind_shot_high_ammo_threshold": 3,
				"timeout_base_penalty": -7.0,
				"timeout_hp_diff_weight": 1.5,
			}
		Profile.SHAPED_V11:
			# SHAPED_V11 (3 Vòng Tròn Chiến Thuật + Hỗ trợ Xoay Tại Chỗ):
			# - Vòng 1 (< 160px, có LOS hoặc BFS < 180px): Nguy hiểm -> phạt trượt mượt, thưởng lùi ra Vòng 2,
			#   phạt nặng bắn ẩu (-0.18), chỉ mở cửa thoát hiểm (+0.06) khi khóa tâm <= 9° hoặc lưng sát tường.
			# - Vùng đệm (160 - 180px): Trung hòa chống rung lắc trên biên.
			# - Vòng 2 (180 - 420px, có LOS): An toàn tối ưu -> thưởng giữ vị trí (+0.014) & bắn chủ lực (+0.22).
			# - Vòng 3 (420 - 720px): Giữ vị trí khi có LOS (+0.005) & nhả đạn ép góc (+0.10) khi ammo >= 3
			#   (luôn giữ lại 2 viên hộ thân; bắn lúc ammo <= 2 bị phạt -0.16).
			# - Xoay tại chỗ (tank_controls): Miễn stuck_penalty khi đang xoay nòng hướng về địch ở Vòng 2/3
			#   và không bị đạn áp sát (tối đa 12 bước liên tiếp để chống camp chết góc).
			return {
				"name": "SHAPED_V11",
				"hit_enemy": 4.0,
				"ricochet_hit_bonus": 5.5,
				"self_hit_extra_penalty": -2.0,
				"wall_bounce": 0.0,
				"take_damage": -3.0,
				"die": -10.0,
				"win": 10.0,
				"time_penalty": -0.005,
				"use_shaping": true,
				"use_path_distance": true,
				"smooth_path_distance": true,
				"use_tactical_rings": true,
				# Vòng 1: Nguy hiểm (Inner Danger Ring)
				"ring1_danger_px": 160.0,
				"ring1_bfs_trigger_px": 180.0,
				"ring1_max_penalty": -0.040,
				"ring1_retreat_reward_per_px": 0.0035,
				"ring1_retreat_reward_cap": 0.045,
				"ring1_advance_penalty": -0.015,
				"ring1_emergency_aim_rad": 0.16,
				"ring1_back_wall_clearance_px": 55.0,
				"ring1_emergency_shot_reward": 0.06,
				"ring1_reckless_shot_penalty": -0.18,
				# Vòng 2: An toàn tối ưu (Middle Safe Combat Ring; 160-180px là vùng đệm)
				"ring2_safe_min_px": 180.0,
				"ring2_safe_max_px": 420.0,
				"ring2_position_reward": 0.014,
				"ring2_aim_angle_rad": 0.32,
				"ring2_aimed_shot_reward": 0.22,
				"ring2_blind_shot_high_ammo_penalty": -0.04,
				"ring2_blind_shot_low_ammo_penalty": -0.15,
				# Vòng 3: Thấy mục tiêu & Giữ vị trí / Ép góc (Outer Zoning Ring)
				"ring3_outer_max_px": 720.0,
				"ring3_hold_position_reward": 0.005,
				"ring3_aim_angle_rad": 0.24,
				"ring3_reserve_ammo": 3,
				"ring3_zoning_shot_reward": 0.10,
				"ring3_ricochet_ammo_threshold": 4,
				"ring3_ricochet_shot_penalty": -0.03,
				"ring3_low_ammo_shot_penalty": -0.16,
				# Dẫn đường BFS khi khuất tường hoặc ngoài Vòng 3
				"approach_only_without_los": true,
				"approach_combat_range_px": 420.0,
				"approach_reward_per_px": 0.0025,
				# Ngắm nòng & né đạn
				"aim_angle_threshold_rad": 0.32,
				"aim_reward": 0.012,
				"aim_requires_los": true,
				"dodge_bullet_reward": 0.10,
				# Hỗ trợ xoay tại chỗ không bị phạt oan stuck_penalty
				"stuck_move_threshold_px": 2.0,
				"stuck_penalty": -0.025,
				"pivot_turn_min_rad": 0.05,
				"pivot_turn_max_stationary_ticks": 12,
				"pivot_danger_bullet_px": 220.0,
				"use_wall_milestones": false,
				"wall_1_milestone_reward": 0.0,
				"wall_2_milestone_reward": 0.0,
				"first_los_reward": 0.6,
				"wall_collision_penalty": -0.025,
				"use_purposeful_shooting": true,
				"aimed_shot_reward": 0.22,
				"blind_shot_penalty": -0.15,
				"blind_shot_penalty_high_ammo": -0.04,
				"blind_shot_high_ammo_threshold": 3,
				"timeout_base_penalty": -7.0,
				"timeout_hp_diff_weight": 1.5,
			}
		Profile.SHAPED_V12:
			# SHAPED_V12 (3 Vòng Tròn Cân Bằng cho nhịp 0.08s + Egocentric + Chống bẫy cài số Lùi):
			# 1. Cắt sạch thưởng đứng yên thụ động (ring2/ring3_position = 0.0, aim_reward = 0.002 < |time_penalty| = 0.003)
			# 2. Giảm nửa phạt tĩnh khớp nhịp 0.08s (12.5 Hz) để Critic V(s) ổn định & dương khi đánh tốt
			# 3. Xóa bẫy cài số Lùi vĩnh viễn: bỏ throttle_flip_penalty, thêm phạt nhẹ đi lùi vô cớ khi xa (>260px)
			#    hoặc khuất tường (-0.004), bật lại lực kéo tiến vào tầm khi > 520px (kể cả có LOS), và thưởng nhẹ
			#    (+0.003) khi chạy số Tiến đúng hướng la bàn BFS lúc khuất tường.
			return {
				"name": "SHAPED_V12",
				"hit_enemy": 4.0,
				"ricochet_hit_bonus": 5.5,
				"self_hit_extra_penalty": -2.0,
				"wall_bounce": 0.0,
				"take_damage": -3.0,
				"die": -10.0,
				"win": 10.0,
				"time_penalty": -0.003,
				"use_shaping": true,
				"use_path_distance": true,
				"smooth_path_distance": true,
				"use_tactical_rings": true,
				# Vòng 1: Nguy hiểm (Inner Danger Ring)
				"ring1_danger_px": 160.0,
				"ring1_bfs_trigger_px": 180.0,
				"ring1_max_penalty": -0.015,
				"ring1_retreat_reward_per_px": 0.0025,
				"ring1_retreat_reward_cap": 0.025,
				"ring1_advance_penalty": -0.008,
				"ring1_emergency_aim_rad": 0.21,
				"ring1_back_wall_clearance_px": 55.0,
				"ring1_emergency_shot_reward": 0.08,
				"ring1_reckless_shot_penalty": -0.14,
				# Vòng 2: An toàn tối ưu (0 thưởng đứng đơ, thưởng cao nhất khi BẮN)
				"ring2_safe_min_px": 180.0,
				"ring2_safe_max_px": 420.0,
				"ring2_position_reward": 0.0,
				"ring2_aim_angle_rad": 0.30,
				"ring2_aimed_shot_reward": 0.28,
				"ring2_blind_shot_high_ammo_penalty": -0.03,
				"ring2_blind_shot_low_ammo_penalty": -0.14,
				# Vòng 3: Thấy mục tiêu & Ép góc (giữ ít nhất 2 viên hộ thân)
				"ring3_outer_max_px": 720.0,
				"ring3_hold_position_reward": 0.0,
				"ring3_aim_angle_rad": 0.24,
				"ring3_reserve_ammo": 3,
				"ring3_zoning_shot_reward": 0.12,
				"ring3_ricochet_ammo_threshold": 4,
				"ring3_ricochet_shot_penalty": -0.02,
				"ring3_low_ammo_shot_penalty": -0.14,
				# Dẫn đường BFS: kéo về tầm khi khuất tường HOẶC bị lùi quá xa > 520px (chống trôi ra góc)
				"approach_only_without_los": true,
				"approach_pull_dist_px": 520.0,
				"approach_combat_range_px": 380.0,
				"approach_reward_per_px": 0.003,
				"nav_heading_reward": 0.003,
				# Chống bẫy cài số Lùi vĩnh viễn & chống ôm tường/góc ở mức vừa phải cho nhịp 0.08s
				"unnecessary_reverse_penalty": -0.004,
				"reverse_allowed_max_px": 260.0,
				"throttle_flip_penalty": 0.0,
				"wall_proximity_px": 40.0,
				"wall_proximity_penalty": -0.003,
				"corner_camp_margin_px": 100.0,
				"corner_camp_penalty": -0.004,
				# Ngắm nòng & né đạn địch (tăng thưởng né đạn & phạt đứng im khi bị bắn hoặc ở Vòng 1)
				"aim_angle_threshold_rad": 0.30,
				"aim_reward": 0.002,
				"aim_requires_los": true,
				"dodge_bullet_reward": 0.12,
				"stuck_move_threshold_px": 1.5,
				"stuck_penalty": -0.014,
				"stationary_under_fire_penalty": -0.025,
				"ring1_stationary_penalty": -0.020,
				"pivot_turn_min_rad": 0.04,
				"pivot_turn_max_stationary_ticks": 5,
				"pivot_danger_bullet_px": 220.0,
				"use_wall_milestones": false,
				"wall_1_milestone_reward": 0.0,
				"wall_2_milestone_reward": 0.0,
				"first_los_reward": 0.5,
				"wall_collision_penalty": -0.010,
				"use_purposeful_shooting": true,
				"aimed_shot_reward": 0.28,
				"blind_shot_penalty": -0.14,
				"blind_shot_penalty_high_ammo": -0.03,
				"blind_shot_high_ammo_threshold": 3,
				"timeout_base_penalty": -6.0,
				"timeout_hp_diff_weight": 1.5,
			}
		Profile.SHAPED_V13:
			# SHAPED_V13 (3 Vòng Thu Gọn Khớp 7 Map + Chủ Động Tấn Công & Phá Cố Thủ):
			# 1. Thu gọn 3 vòng khớp map 1280x720 & hành lang mê cung 140-180px:
			#    - Vòng 1 (Nguy hiểm): < 115px (dám lao qua cửa mê cung, chỉ lùi khi thực sự dí sát mặt)
			#    - Vòng 2 (Tấn công chủ lực): 130 - 300px (thưởng bắn +0.30 + thưởng di chuyển giao tranh +0.004)
			#    - Vòng 3 (Răn đe / ép góc): 300 - 500px (giữ lại 2 viên hộ thân)
			# 2. Kéo tấn công chủ động: hễ địch xa > 320px (kể cả có LOS) lập tức kích hoạt lực kéo BFS (+0.004/px)
			#    về tầm giao tranh 240px thay vì đứng cố thủ ở 450-500px.
			# 3. Phá cố thủ vùng (Anti-Camp Anchor): phạt -0.015/bước nếu loanh quanh trong bán kính 65px quá 22 bước (~1.75s).
			return {
				"name": "SHAPED_V13",
				"hit_enemy": 4.0,
				"ricochet_hit_bonus": 5.5,
				"self_hit_extra_penalty": -2.0,
				"wall_bounce": 0.0,
				"take_damage": -3.0,
				"die": -10.0,
				"win": 10.0,
				"time_penalty": -0.004,
				"use_shaping": true,
				"use_path_distance": true,
				"smooth_path_distance": true,
				"use_tactical_rings": true,
				# Vòng 1 thu gọn: < 115px (chỉ lùi khi thực sự áp sát mặt, không cản lao qua cửa mê cung)
				"ring1_danger_px": 115.0,
				"ring1_bfs_trigger_px": 135.0,
				"ring1_max_penalty": -0.015,
				"ring1_retreat_reward_per_px": 0.0025,
				"ring1_retreat_reward_cap": 0.025,
				"ring1_advance_penalty": -0.006,
				"ring1_emergency_aim_rad": 0.24,
				"ring1_back_wall_clearance_px": 55.0,
				"ring1_emergency_shot_reward": 0.12,
				"ring1_reckless_shot_penalty": -0.14,
				# Vòng 2 chủ lực tấn công: 130 - 300px (vùng đệm 115 - 130px)
				"ring2_safe_min_px": 130.0,
				"ring2_safe_max_px": 300.0,
				"ring2_position_reward": 0.0,
				"ring2_aim_angle_rad": 0.32,
				"ring2_aimed_shot_reward": 0.30,
				"ring2_blind_shot_high_ammo_penalty": -0.03,
				"ring2_blind_shot_low_ammo_penalty": -0.14,
				# Vòng 3 cấu rỉa tầm trung-xa: 300 - 500px (giữ 2 viên hộ thân)
				"ring3_outer_max_px": 500.0,
				"ring3_hold_position_reward": 0.0,
				"ring3_aim_angle_rad": 0.24,
				"ring3_reserve_ammo": 3,
				"ring3_zoning_shot_reward": 0.10,
				"ring3_ricochet_ammo_threshold": 4,
				"ring3_ricochet_shot_penalty": -0.02,
				"ring3_low_ammo_shot_penalty": -0.14,
				# Chủ động tiến công: kéo về tầm 240px ngay khi > 320px (kể cả có LOS) hoặc khuất tường
				"approach_only_without_los": true,
				"approach_pull_dist_px": 320.0,
				"approach_combat_range_px": 240.0,
				"approach_reward_per_px": 0.004,
				"nav_heading_reward": 0.0035,
				# Thưởng chủ động di chuyển khi đang giao tranh Vòng 2 (vừa chạy/lách vừa bắn thay vì đứng cố thủ)
				"combat_strafe_min_speed_px": 90.0,
				"combat_strafe_reward": 0.004,
				# Chống cố thủ vùng (loanh quanh trong bán kính 65px quá 22 bước ~1.75s)
				"camp_anchor_radius_px": 65.0,
				"camp_anchor_max_ticks": 22,
				"camp_anchor_penalty": -0.015,
				# Chống lùi vô cớ & bám tường/góc
				"unnecessary_reverse_penalty": -0.005,
				"reverse_allowed_max_px": 180.0,
				"throttle_flip_penalty": 0.0,
				"wall_proximity_px": 40.0,
				"wall_proximity_penalty": -0.003,
				"corner_camp_margin_px": 100.0,
				"corner_camp_penalty": -0.006,
				# Ngắm nòng & né đạn địch
				"aim_angle_threshold_rad": 0.30,
				"aim_reward": 0.002,
				"aim_requires_los": true,
				"dodge_bullet_reward": 0.12,
				"stuck_move_threshold_px": 1.5,
				"stuck_penalty": -0.016,
				"stationary_under_fire_penalty": -0.025,
				"ring1_stationary_penalty": -0.020,
				"pivot_turn_min_rad": 0.04,
				"pivot_turn_max_stationary_ticks": 4,
				"pivot_danger_bullet_px": 220.0,
				"use_wall_milestones": false,
				"wall_1_milestone_reward": 0.0,
				"wall_2_milestone_reward": 0.0,
				"first_los_reward": 0.5,
				"wall_collision_penalty": -0.012,
				"use_purposeful_shooting": true,
				"aimed_shot_reward": 0.30,
				"blind_shot_penalty": -0.14,
				"blind_shot_penalty_high_ammo": -0.03,
				"blind_shot_high_ammo_threshold": 3,
				"timeout_base_penalty": -7.0,
				"timeout_hp_diff_weight": 1.5,
			}
		Profile.SHAPED_V14:
			# SHAPED_V14 (Bản tối giản sạch lỗi: 3 Vòng Chuẩn 7 Map + Chống Trượt Tường + Cấm Xả Đạn Mù + Mở Xoay Tại Chỗ):
			# 1. Kích thước 3 vòng khớp phân vị LOS thực đo trên 7 map (p20=178, p50=346, p70=470, p85=620):
			#    - Vòng 1 (Nguy hiểm): < 135px (BFS < 145px), vùng đệm 135 - 155px
			#    - Vòng 2 (Giao tranh chủ lực): 155 - 380px
			#    - Vòng 3 (Cấu rỉa & ép góc): 380 - 560px
			#    - Kéo áp sát khi có LOS chỉ kích hoạt khi > 460px (kéo về 320px), bảo toàn thế năng BFS tuyệt đối.
			# 2. Chống trượt tường & mở góc cua mê cung: tia vai radar ±24px, chỉ thưởng strafe khi không chạm tường
			#    (>= 36px), phạt chạm tường tăng lũy tiến sau 2 bước; trả lại quyền xoay tại chỗ (cả khi khuất tường
			#    điều hướng BFS lẫn khi ngắm địch) tối đa 8 bước (~0.64s) để xe không buộc phải cua rộng đâm tường.
			# 3. Đóng cửa xả đạn mù cày ricochet: phạt bắn không có LOS (-0.14/-0.18 kể cả khi đầy đạn),
			#    cân bằng ricochet_hit_bonus = 4.0 ngang bắn thẳng; giữ thưởng bắn có LOS rõ ràng (+0.25)
			#    với phễu trúng thực tế arcsin(34/d) (min 0.12 rad ~7°), không phạt âm khi bắn có LOS, kèm aim_snap_assist 60Hz.
			return {
				"name": "SHAPED_V14",
				"hit_enemy": 4.0,
				"ricochet_hit_bonus": 4.0,
				"self_hit_extra_penalty": -2.0,
				"wall_bounce": 0.0,
				"take_damage": -3.0,
				"die": -10.0,
				"win": 10.0,
				"time_penalty": -0.004,
				"use_shaping": true,
				"use_path_distance": true,
				"smooth_path_distance": true,
				"use_tactical_rings": true,
				# Vòng 1: < 135px (đệm 135 - 155px)
				"ring1_danger_px": 135.0,
				"ring1_bfs_trigger_px": 145.0,
				"ring1_max_penalty": -0.015,
				"ring1_retreat_reward_per_px": 0.0025,
				"ring1_retreat_reward_cap": 0.025,
				"ring1_advance_penalty": -0.006,
				"ring1_emergency_aim_rad": 0.24,
				"ring1_back_wall_clearance_px": 55.0,
				"ring1_emergency_shot_reward": 0.12,
				"ring1_reckless_shot_penalty": -0.16,
				# Vòng 2: 155 - 360px
				"ring2_safe_min_px": 155.0,
				"ring2_safe_max_px": 360.0,
				"ring2_position_reward": 0.0,
				"ring2_aim_angle_rad": 0.32,
				"ring2_aimed_shot_reward": 0.28,
				"ring2_blind_shot_high_ammo_penalty": -0.05,
				"ring2_blind_shot_low_ammo_penalty": -0.14,
				# Vòng 3: 360 - 540px (giữ 2 viên hộ thân)
				"ring3_outer_max_px": 540.0,
				"ring3_hold_position_reward": 0.0,
				"ring3_aim_angle_rad": 0.24,
				"ring3_reserve_ammo": 3,
				"ring3_zoning_shot_reward": 0.12,
				"ring3_ricochet_ammo_threshold": 4,
				"ring3_ricochet_shot_penalty": -0.04,
				"ring3_low_ammo_shot_penalty": -0.14,
				# Kéo áp sát thuần thế năng, khép kín vùng chết (approach_pull == ring2_safe_max = 360px)
				"approach_only_without_los": true,
				"approach_pull_dist_px": 360.0,
				"approach_combat_range_px": 260.0,
				"approach_reward_per_px": 0.004,
				"nav_heading_reward": 0.0035,
				# Cảm biến bản thân bất biến vị trí 100% Egocentric ([v_fwd, v_lat, ang_vel, touching_wall])
				"ego_kinematic_self": true,
				# Di chuyển thoáng giữa lòng đường & chống cố thủ nhẹ (không bóp nghẹt xoay tại chỗ)
				"combat_strafe_min_speed_px": 90.0,
				"combat_strafe_reward": 0.005,
				"combat_strafe_requires_wall_free": true,
				"combat_strafe_min_wall_px": 36.0,
				"camp_anchor_radius_px": 70.0,
				"camp_anchor_max_ticks": 18,
				"camp_anchor_penalty": -0.015,
				# Chống lùi vô cớ (miễn khi chạm tường/kẹt) & phạt cọ tường lũy tiến
				"unnecessary_reverse_penalty": -0.005,
				"reverse_allowed_max_px": 180.0,
				"reverse_exempt_when_stuck": true,
				"throttle_flip_penalty": 0.0,
				"wall_proximity_px": 40.0,
				"wall_proximity_penalty": -0.003,
				"wall_contact_grace_ticks": 2,
				"wall_contact_progressive_penalty": -0.005,
				"wall_contact_penalty_cap": -0.030,
				"corner_camp_margin_px": 100.0,
				"corner_camp_penalty": -0.006,
				# Phễu ngắm đạn đạo sắc nét ở tâm + hỗ trợ xoay khít tâm 60Hz (giữ shoot_prob > 0.85 khi deterministic)
				"aim_angle_threshold_rad": 0.28,
				"aim_reward": 0.002,
				"aim_requires_los": true,
				"aim_hit_cone_mode": true,
				"aim_hit_radius_px": 45.0,
				"aim_hit_cone_min_rad": 0.20,
				"near_miss_shot_penalty": 0.0,
				"aim_reward_uses_hit_cone": true,
				"aim_improve_reward": 0.004,
				"radar_shoulder_offset_px": 24.0,
				"aim_snap_assist": true,
				# Né đạn & cho phép xoay tại chỗ (cả khi đi mê cung BFS lẫn ngắm địch)
				"dodge_bullet_reward": 0.12,
				"stuck_move_threshold_px": 1.5,
				"stuck_penalty": -0.015,
				"stuck_progressive_after_ticks": 4,
				"stuck_progressive_penalty": -0.003,
				"stuck_progressive_cap": -0.025,
				"stationary_under_fire_penalty": -0.025,
				"ring1_stationary_penalty": -0.020,
				"pivot_turn_min_rad": 0.04,
				"pivot_turn_max_stationary_ticks": 8,
				"pivot_turn_allow_nav": true,
				"pivot_danger_bullet_px": 220.0,
				"use_wall_milestones": false,
				"wall_1_milestone_reward": 0.0,
				"wall_2_milestone_reward": 0.0,
				"first_los_reward": 0.5,
				"wall_collision_penalty": -0.014,
				"use_purposeful_shooting": true,
				"aimed_shot_reward": 0.28,
				"blind_shot_penalty": -0.14,
				"blind_shot_penalty_high_ammo": -0.05,
				"blind_shot_high_ammo_threshold": 3,
				"timeout_base_penalty": -7.0,
				"timeout_hp_diff_weight": 1.5,
			}
		Profile.SHAPED_V15:
			# SHAPED_V15 (Giữ Tầm Kiting + Mở Khóa Số Lùi + Xoay Lách Né Đạn Hình Học Vuông Góc):
			# 1. Tách Vòng 1 trực diện (có LOS: < 185px, đệm 185-205px, phạt mạnh -0.055 & advance -0.025)
			#    khỏi ngưỡng đi mê cung khuất tường (no_LOS: < 130px, BFS < 140px) để xe không ủi mặt cận chiến
			#    nhưng vẫn băng mượt qua cửa mê cung hẹp.
			# 2. Mở khóa hoàn toàn Số Lùi trong Vòng 1 & Vòng 2 khi có LOS (reverse_allowed_max_px = 380px)
			#    để xe tự do Lùi & Xoay+Lùi giữ cự ly đấu pháo (205 - 380px); tắt thưởng strafe nếu lao thẳng < 230px.
			# 3. Thưởng né đạn hình học vuông góc (use_geometric_bullet_evasion = true): khi đạn địch nhắm vào
			#    hành lang thân xe (d_perp < 62px trong bán kính 280px), thưởng trực tiếp mỗi nhịp xe xoay/lùi/lách
			#    tách ngang thoát khỏi tia đạn (evade_step_reward = 0.035) và không thưởng oan khi đứng im.
			return {
				"name": "SHAPED_V15",
				"hit_enemy": 4.0,
				"ricochet_hit_bonus": 4.0,
				"self_hit_extra_penalty": -2.0,
				"wall_bounce": 0.0,
				"take_damage": -3.0,
				"die": -10.0,
				"win": 10.0,
				"time_penalty": -0.004,
				"use_shaping": true,
				"use_path_distance": true,
				"smooth_path_distance": true,
				"use_tactical_rings": true,
				# Vòng 1 tách biệt: có LOS < 165px (giữ cự ly vừa phải, không làm xe sợ giao tranh bỏ chạy), khuất tường < 130px
				"ring1_danger_px": 165.0,
				"ring1_no_los_danger_px": 130.0,
				"ring1_bfs_trigger_px": 140.0,
				"ring1_max_penalty": -0.025,
				"ring1_retreat_reward_per_px": 0.003,
				"ring1_retreat_reward_cap": 0.030,
				"ring1_advance_penalty": -0.012,
				"ring1_emergency_aim_rad": 0.22,
				"ring1_back_wall_clearance_px": 60.0,
				"ring1_emergency_shot_reward": 0.12,
				"ring1_reckless_shot_penalty": -0.16,
				# Vòng 2 đấu pháo & kiting: 185 - 370px (đệm 165 - 185px)
				"ring2_safe_min_px": 185.0,
				"ring2_safe_max_px": 370.0,
				"ring2_position_reward": 0.0,
				"ring2_aim_angle_rad": 0.32,
				"ring2_aimed_shot_reward": 0.28,
				"ring2_blind_shot_high_ammo_penalty": -0.05,
				"ring2_blind_shot_low_ammo_penalty": -0.14,
				# Vòng 3: 370 - 550px (giữ 2 viên hộ thân)
				"ring3_outer_max_px": 550.0,
				"ring3_hold_position_reward": 0.0,
				"ring3_aim_angle_rad": 0.24,
				"ring3_reserve_ammo": 3,
				"ring3_zoning_shot_reward": 0.14,
				"ring3_ricochet_ammo_threshold": 4,
				"ring3_ricochet_shot_penalty": -0.04,
				"ring3_low_ammo_shot_penalty": -0.14,
				# Kéo áp sát khép kín vùng chết (approach_pull == ring2_safe_max = 370px, kéo về 260px)
				"approach_only_without_los": true,
				"approach_pull_dist_px": 370.0,
				"approach_combat_range_px": 260.0,
				"approach_reward_per_px": 0.004,
				"nav_heading_reward": 0.0035,
				"ego_kinematic_self": true,
				# Kiting & Strafe: không thưởng lao thẳng thu hẹp < 210px, ưu tiên lách ngang / lùi giữ tầm
				"combat_strafe_min_speed_px": 95.0,
				"combat_strafe_reward": 0.006,
				"combat_strafe_requires_wall_free": true,
				"combat_strafe_min_wall_px": 36.0,
				"combat_strafe_no_rush_px": 210.0,
				"camp_anchor_radius_px": 70.0,
				"camp_anchor_max_ticks": 18,
				"camp_anchor_penalty": -0.015,
				# Mở khóa hoàn toàn Số Lùi khi có LOS (<= 370px), nhưng phạt nghiêm đi lùi mù khi khuất tường (-0.014)
				"unnecessary_reverse_penalty": -0.014,
				"reverse_allowed_max_px": 370.0,
				"reverse_exempt_when_stuck": true,
				"reverse_exempt_only_when_stationary": true,
				"throttle_flip_penalty": 0.0,
				"wall_proximity_px": 40.0,
				"wall_proximity_penalty": -0.003,
				"wall_contact_grace_ticks": 2,
				"wall_contact_progressive_penalty": -0.005,
				"wall_contact_penalty_cap": -0.030,
				"corner_camp_margin_px": 100.0,
				"corner_camp_penalty": -0.006,
				# Phễu ngắm đạn đạo sắc nét + hỗ trợ xoay khít tâm 60Hz
				"aim_angle_threshold_rad": 0.28,
				"aim_reward": 0.002,
				"aim_requires_los": true,
				"aim_hit_cone_mode": true,
				"aim_hit_radius_px": 45.0,
				"aim_hit_cone_min_rad": 0.20,
				"near_miss_shot_penalty": 0.0,
				"aim_reward_uses_hit_cone": true,
				"aim_improve_reward": 0.004,
				"radar_shoulder_offset_px": 24.0,
				"aim_snap_assist": true,
				# Né đạn hình học vuông góc (xoay + lùi/tiến tách ngang khỏi đường đạn)
				"use_geometric_bullet_evasion": true,
				"evade_detect_radius_px": 280.0,
				"evade_corridor_px": 62.0,
				"evade_step_reward": 0.035,
				"dodge_bullet_reward": 0.10,
				"stuck_move_threshold_px": 1.5,
				"stuck_penalty": -0.015,
				"stuck_progressive_after_ticks": 4,
				"stuck_progressive_penalty": -0.003,
				"stuck_progressive_cap": -0.025,
				"stationary_under_fire_penalty": -0.030,
				"ring1_stationary_penalty": -0.025,
				"pivot_turn_min_rad": 0.04,
				"pivot_turn_max_stationary_ticks": 8,
				"pivot_turn_allow_nav": true,
				"pivot_danger_bullet_px": 240.0,
				"use_wall_milestones": false,
				"wall_1_milestone_reward": 0.0,
				"wall_2_milestone_reward": 0.0,
				"first_los_reward": 0.5,
				"wall_collision_penalty": -0.014,
				"use_purposeful_shooting": true,
				"aimed_shot_reward": 0.28,
				"blind_shot_penalty": -0.14,
				"blind_shot_penalty_high_ammo": -0.05,
				"blind_shot_high_ammo_threshold": 3,
				"timeout_base_penalty": -7.0,
				"timeout_hp_diff_weight": 1.5,
			}
		_:
			return get_config(Profile.SHAPED_V6)
