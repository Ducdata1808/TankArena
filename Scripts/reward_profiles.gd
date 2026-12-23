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
		_:
			return get_config(Profile.SHAPED_V6)
