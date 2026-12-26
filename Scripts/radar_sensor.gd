extends Node2D
class_name RadarSensor

@export var ray_count: int = 8
@export var max_range: float = 500.0
@export var v2_wall_ray_count: int = 16
@export var v2_wall_max_range: float = 600.0
@export var arena_size: Vector2 = Vector2(1280.0, 720.0)
@export var debug_draw: bool = false
@export var draw_tactical_rings: bool = true

var last_scan_results: Array[Dictionary] = []
var last_enemy_dist_px: float = -1.0
var last_enemy_has_los: bool = false
var last_min_wall_dist_px: float = 600.0
var last_corner_enclosed: bool = false
var owner_player: CharacterBody2D = null
var _prev_rot: float = 0.0
var _has_prev_rot: bool = false

func _ready() -> void:
	## Lấy tham chiếu tới Player cha khi khởi tạo.
	if get_parent() is CharacterBody2D:
		owner_player = get_parent() as CharacterBody2D

func _physics_process(_delta: float) -> void:
	## Quét và vẽ lại các tia radar nếu chế độ debug_draw đang bật.
	if debug_draw and DisplayServer.get_name() != "headless" and owner_player and not owner_player.is_dead:
		scan(owner_player)
		queue_redraw()

func scan(player: CharacterBody2D) -> Dictionary:
	## Quét môi trường xung quanh bằng tia radar, định vị kẻ địch và đạn bay tới.
	owner_player = player
	last_scan_results.clear()
	
	var space_state = player.get_world_2d().direct_space_state
	var my_pos = player.global_position
	var my_rot = player.rotation
	
	var ray_data: Array[Dictionary] = []
	var flat_features: Array[float] = []
	
	# 1. 8-Ray Omnidirectional Radar (v1 - giữ tương thích ngược hoàn toàn)
	for i in range(ray_count):
		var angle_offset = i * (TAU / float(ray_count))
		var angle = my_rot + angle_offset
		var ray_dir = Vector2.from_angle(angle)
		var ray_end = my_pos + ray_dir * max_range
		
		var query = PhysicsRayQueryParameters2D.create(my_pos, ray_end)
		query.exclude = [player]
		query.collision_mask = 1 | 2 | 4 # Layer 1: Player, Layer 2: Wall, Layer 3: Bullet
		query.collide_with_areas = true
		query.collide_with_bodies = true
		
		var hit = space_state.intersect_ray(query)
		
		var norm_dist: float = 1.0
		var hit_type_str: String = "none"
		var hit_type_id: int = 0
		var hit_pos: Vector2 = ray_end
		
		if hit:
			hit_pos = hit.position
			norm_dist = my_pos.distance_to(hit_pos) / max_range
			var collider = hit.collider
			# Kiểm tra đạn TRƯỚC CharacterBody2D vì Bullet cũng kế thừa CharacterBody2D
			if collider is Node and collider.is_in_group("bullets"):
				hit_type_str = "bullet"
				hit_type_id = 3
			elif collider is StaticBody2D or (collider is Node and collider.is_in_group("walls")):
				hit_type_str = "wall"
				hit_type_id = 1
			elif collider is Player and collider != player:
				hit_type_str = "enemy"
				hit_type_id = 2
			elif collider is CharacterBody2D and collider != player:
				hit_type_str = "enemy"
				hit_type_id = 2
			else:
				hit_type_str = "obstacle"
				hit_type_id = 1
				
		var ray_info = {
			"ray_index": i,
			"angle_deg": rad_to_deg(angle_offset),
			"distance_normalized": snapped(norm_dist, 0.001),
			"hit_type": hit_type_str,
			"hit_type_id": hit_type_id,
			"hit_pos": hit_pos
		}
		ray_data.append(ray_info)
		flat_features.append(norm_dist)
		flat_features.append(float(hit_type_id) / 3.0)
	
	last_scan_results = ray_data
	
	# 2. Nearest Enemy Tracking
	var nearest_enemy_dist: float = 1.0
	var nearest_enemy_rel_angle: float = 0.0
	var found_enemy: bool = false
	var enemy_node: CharacterBody2D = null
	var min_e_dist: float = INF
	var enemy_world_angle: float = 0.0
	var has_enemy_los: bool = false
	
	var players = player.get_tree().get_nodes_in_group("players")
	for other in players:
		if other != player and other is CharacterBody2D and not other.is_dead:
			var d = my_pos.distance_to(other.global_position)
			if d < min_e_dist:
				min_e_dist = d
				enemy_node = other
				nearest_enemy_dist = min(1.0, d / 1000.0)
				enemy_world_angle = (other.global_position - my_pos).angle()
				nearest_enemy_rel_angle = wrapf(enemy_world_angle - my_rot, -PI, PI)
				found_enemy = true

	if found_enemy and enemy_node:
		var los_query = PhysicsRayQueryParameters2D.create(my_pos, enemy_node.global_position)
		los_query.collision_mask = 2 # Layer 2: Wall and Border
		los_query.exclude = [player.get_rid(), enemy_node.get_rid()]
		has_enemy_los = space_state.intersect_ray(los_query).is_empty()
		last_enemy_dist_px = min_e_dist
		last_enemy_has_los = has_enemy_los
	else:
		last_enemy_dist_px = -1.0
		last_enemy_has_los = false
				
	flat_features.append(nearest_enemy_dist if found_enemy else 1.0)
	flat_features.append(nearest_enemy_rel_angle / PI if found_enemy else 0.0)
	
	# 3. Nearest Bullet Danger Tracking (bỏ qua đạn do chính mình bắn khi bounces == 0)
	var nearest_bullet_dist: float = 1.0
	var nearest_bullet_rel_angle: float = 0.0
	var found_bullet: bool = false
	var nearest_bullet_node: Node2D = null
	var min_b_dist: float = INF
	
	var bullets = player.get_tree().get_nodes_in_group("bullets")
	for b in bullets:
		if b is Node2D and is_instance_valid(b):
			if "shooter" in b and "bounces" in b:
				if b.shooter == player and int(b.bounces) == 0:
					continue
			var d = my_pos.distance_to(b.global_position)
			if d < min_b_dist:
				min_b_dist = d
				nearest_bullet_node = b
				nearest_bullet_dist = min(1.0, d / 600.0)
				var to_b = (b.global_position - my_pos).angle()
				nearest_bullet_rel_angle = wrapf(to_b - my_rot, -PI, PI)
				found_bullet = true
				
	flat_features.append(nearest_bullet_dist if found_bullet else 1.0)
	flat_features.append(nearest_bullet_rel_angle / PI if found_bullet else 0.0)

	# 4. Vector đặc trưng thế hệ 2 (30 chiều, đồng bộ hoàn toàn trong hệ tọa độ World-space)
	var flat_features_v2 = _build_v2_features(
		player,
		space_state,
		my_pos,
		my_rot,
		enemy_node,
		min_e_dist,
		enemy_world_angle,
		has_enemy_los,
		nearest_bullet_node
	)
	
	return {
		"rays": ray_data,
		"nearest_enemy": {
			"found": found_enemy,
			"distance_normalized": snapped(nearest_enemy_dist, 0.001),
			"relative_angle_rad": snapped(nearest_enemy_rel_angle, 0.001),
			"has_los": has_enemy_los
		},
		"nearest_bullet": {
			"found": found_bullet,
			"distance_normalized": snapped(nearest_bullet_dist, 0.001),
			"relative_angle_rad": snapped(nearest_bullet_rel_angle, 0.001)
		},
		"flat_features": flat_features,
		"flat_features_v2": flat_features_v2
	}

func _build_v2_features(
	player: CharacterBody2D,
	space_state: PhysicsDirectSpaceState2D,
	my_pos: Vector2,
	my_rot: float,
	enemy_node: CharacterBody2D,
	enemy_dist_px: float,
	enemy_world_angle: float,
	has_enemy_los: bool,
	bullet_node: Node2D
) -> Array[float]:
	## Xây dựng vector đặc trưng v2 (30 chiều):
	## Khi player.tank_controls == true, đồng bộ hoàn toàn sang hệ tọa độ gắn mũi xe (Egocentric)
	## để mạng MLP đọc trực tiếp tường trước/trái/phải và hướng xoay trái/phải không cần tự xoay ma trận.
	var feats: Array[float] = []
	var is_egocentric: bool = bool(player.get("tank_controls"))
	var rcfg: Dictionary = RewardProfiles.get_config()
	var shoulder_offset_px: float = float(rcfg.get("radar_shoulder_offset_px", 19.0))
	var min_wall_px: float = v2_wall_max_range
	var raw_wall_px: Array[float] = []

	# (16 dims) 16 tia quét Tường/Biên (Egocentric theo mũi xe khi tank_controls=true).
	# Riêng tia tiến thẳng (i=0) và lùi thẳng (i=8) quét kèm 2 vai xe (±19px) lấy min khoảng cách
	# để xe cảm nhận đúng bề rộng thân tròn r=25px, không bị mắc vai vào đầu tường mỏng 20px trong mê cung.
	for i in range(v2_wall_ray_count):
		var angle_offset = i * (TAU / float(v2_wall_ray_count))
		var ray_angle = (my_rot + angle_offset) if is_egocentric else angle_offset
		var dir_vec = Vector2.from_angle(ray_angle)
		var hit_px: float = v2_wall_max_range

		var wall_query = PhysicsRayQueryParameters2D.create(my_pos, my_pos + dir_vec * v2_wall_max_range)
		wall_query.exclude = [player.get_rid()]
		wall_query.collision_mask = 2 # Layer 2: Wall and Border
		wall_query.collide_with_areas = false
		wall_query.collide_with_bodies = true
		var wall_hit = space_state.intersect_ray(wall_query)
		if wall_hit:
			hit_px = my_pos.distance_to(wall_hit.position)

		if is_egocentric and (i == 0 or i == 8):
			var side_perp = Vector2(-dir_vec.y, dir_vec.x) * shoulder_offset_px
			for sgn in [-1.0, 1.0]:
				var shoulder_origin = my_pos + side_perp * sgn
				# Kiểm tra điểm vai không nằm xuyên bên kia tường
				var check_q = PhysicsRayQueryParameters2D.create(my_pos, shoulder_origin, 2, [player.get_rid()])
				if not space_state.intersect_ray(check_q).is_empty():
					hit_px = min(hit_px, 25.0)
					continue
				var sq = PhysicsRayQueryParameters2D.create(shoulder_origin, shoulder_origin + dir_vec * min(hit_px, 220.0), 2, [player.get_rid()])
				sq.collide_with_areas = false
				sq.collide_with_bodies = true
				var s_hit = space_state.intersect_ray(sq)
				if s_hit:
					hit_px = min(hit_px, shoulder_origin.distance_to(s_hit.position))

		if hit_px < min_wall_px:
			min_wall_px = hit_px
		raw_wall_px.append(hit_px)
		var wall_dist_norm = clamp(hit_px / v2_wall_max_range, 0.0, 1.0)
		feats.append(snapped(wall_dist_norm, 0.001))
	last_min_wall_dist_px = min_wall_px

	# Phát hiện góc hẹp / hốc chữ L tổng quát trên MỌI bản đồ:
	# Chia 16 tia thành 4 hướng vuông góc (Trước, Phải, Sau, Trái). Nếu 2 hướng vuông góc liền kề
	# cùng bị tường khóa sát < 72px -> xe đang lọt trong góc chữ L (dù ở biên hay giữa mê cung).
	if raw_wall_px.size() >= 16:
		const CORNER_CLOSE_PX: float = 72.0
		var d_front = min(raw_wall_px[0], min(raw_wall_px[1], raw_wall_px[15]))
		var d_right = min(raw_wall_px[4], min(raw_wall_px[3], raw_wall_px[5]))
		var d_back = min(raw_wall_px[8], min(raw_wall_px[7], raw_wall_px[9]))
		var d_left = min(raw_wall_px[12], min(raw_wall_px[11], raw_wall_px[13]))
		var f_blk = d_front < CORNER_CLOSE_PX
		var r_blk = d_right < CORNER_CLOSE_PX
		var b_blk = d_back < CORNER_CLOSE_PX
		var l_blk = d_left < CORNER_CLOSE_PX
		last_corner_enclosed = (f_blk and r_blk) or (r_blk and b_blk) or (b_blk and l_blk) or (l_blk and f_blk)
	else:
		last_corner_enclosed = false

	# (6 dims) Trạng thái bản thân:
	# - V14+ (ego_kinematic_self=true & tank_controls=true): [v_fwd, v_lat, ang_vel, touching_wall, hp, ammo]
	#   bất biến 100% theo vị trí sân (xóa học vẹt góc P1/P2) và có cảm giác chạm tường/trượt tường trực tiếp.
	# - Profile cũ: giữ nguyên [pos_x/W, pos_y/H, cos(rot), sin(rot), hp, ammo] để tương thích ngược.
	var hp_ratio = 1.0
	var ammo_ratio = 1.0
	if "current_health" in player and "max_health" in player:
		hp_ratio = float(player.current_health) / max(1.0, float(player.max_health))
	if "current_ammo" in player and "max_ammo" in player:
		ammo_ratio = float(player.current_ammo) / max(1.0, float(player.max_ammo))

	if is_egocentric and bool(rcfg.get("ego_kinematic_self", false)):
		var max_spd: float = max(1.0, float(player.get("speed")) if player.get("speed") != null else 220.0)
		var local_vel: Vector2 = player.velocity.rotated(-my_rot)
		var v_fwd_norm: float = clamp(local_vel.x / max_spd, -1.0, 1.0)
		var v_lat_norm: float = clamp(local_vel.y / max_spd, -1.0, 1.0)
		var ang_vel_norm: float = 0.0
		if _has_prev_rot:
			ang_vel_norm = clamp(angle_difference(_prev_rot, my_rot) / 0.36, -1.0, 1.0)
		_prev_rot = my_rot
		_has_prev_rot = true
		var touching_wall_f: float = 0.0
		for ci in range(player.get_slide_collision_count()):
			var col = player.get_slide_collision(ci)
			if col:
				var collider = col.get_collider()
				if collider and not collider.has_method("take_damage"):
					touching_wall_f = 1.0
					break
		feats.append(snapped(v_fwd_norm, 0.001))
		feats.append(snapped(v_lat_norm, 0.001))
		feats.append(snapped(ang_vel_norm, 0.001))
		feats.append(touching_wall_f)
	else:
		feats.append(snapped(clamp(my_pos.x / arena_size.x, 0.0, 1.0), 0.001))
		feats.append(snapped(clamp(my_pos.y / arena_size.y, 0.0, 1.0), 0.001))
		feats.append(snapped(cos(my_rot), 0.001))
		feats.append(snapped(sin(my_rot), 0.001))
	feats.append(snapped(clamp(hp_ratio, 0.0, 1.0), 0.001))
	feats.append(snapped(clamp(ammo_ratio, 0.0, 1.0), 0.001))

	# (5 dims) Trạng thái đối thủ / hướng rẽ BFS:
	# - Khi tank_controls=true (Egocentric): (cos Δθ, sin Δθ) đơn vị đồng nhất [-1, +1] cho CẢ LOS và BFS,
	#   dist_norm, has_los, và ring_signal (-1=Vòng 1, 0=Vòng 2, +0.5=Vòng 3, +1=Ngoài tầm/khuất tường).
	var max_arena_dim = max(arena_size.x, arena_size.y)
	if enemy_node:
		var aim_align = cos(angle_difference(my_rot, enemy_world_angle))
		var level = player.get_tree().current_scene
		var r1_px = float(rcfg.get("ring1_danger_px", 160.0))
		var r2_px = float(rcfg.get("ring2_safe_max_px", 420.0))
		var r3_px = float(rcfg.get("ring3_outer_max_px", 720.0))

		if has_enemy_los:
			var delta_e = enemy_node.global_position - my_pos
			if is_egocentric:
				var local_dir = delta_e.normalized().rotated(-my_rot) if delta_e.length_squared() > 1e-4 else Vector2.RIGHT
				var ring_sig: float = 1.0
				if enemy_dist_px < r1_px:
					ring_sig = -1.0
				elif enemy_dist_px <= r2_px:
					ring_sig = 0.0
				elif enemy_dist_px <= r3_px:
					ring_sig = 0.5
				feats.append(snapped(clamp(local_dir.x, -1.0, 1.0), 0.001))
				feats.append(snapped(clamp(local_dir.y, -1.0, 1.0), 0.001))
				feats.append(snapped(clamp(enemy_dist_px / max_arena_dim, 0.0, 1.0), 0.001))
				feats.append(1.0)
				feats.append(ring_sig)
			else:
				feats.append(snapped(clamp(delta_e.x / arena_size.x, -1.0, 1.0), 0.001))
				feats.append(snapped(clamp(delta_e.y / arena_size.y, -1.0, 1.0), 0.001))
				feats.append(snapped(clamp(enemy_dist_px / arena_size.x, 0.0, 1.0), 0.001))
				feats.append(1.0)
				feats.append(snapped(aim_align, 0.001))
		else:
			var nav_dir = (enemy_node.global_position - my_pos).normalized()
			var nav_dist = enemy_dist_px
			if level and level.has_method("get_next_path_direction"):
				nav_dir = level.get_next_path_direction(my_pos, enemy_node.global_position)
			if level and level.has_method("get_path_distance_px"):
				nav_dist = level.get_path_distance_px(my_pos, enemy_node.global_position, true)
			var max_nav_norm = max(1800.0, max_arena_dim * 1.4)
			if is_egocentric:
				var local_nav = nav_dir.normalized().rotated(-my_rot) if nav_dir.length_squared() > 1e-4 else Vector2.RIGHT
				feats.append(snapped(clamp(local_nav.x, -1.0, 1.0), 0.001))
				feats.append(snapped(clamp(local_nav.y, -1.0, 1.0), 0.001))
				feats.append(snapped(clamp(nav_dist / max_nav_norm, 0.0, 1.0), 0.001))
				feats.append(0.0)
				feats.append(1.0) # Khuất tường -> tiến theo BFS
			else:
				feats.append(snapped(clamp(nav_dir.x, -1.0, 1.0), 0.001))
				feats.append(snapped(clamp(nav_dir.y, -1.0, 1.0), 0.001))
				feats.append(snapped(clamp(nav_dist / max_nav_norm, 0.0, 1.0), 0.001))
				feats.append(0.0)
				feats.append(snapped(aim_align, 0.001))
	else:
		feats.append(0.0)
		feats.append(0.0)
		feats.append(1.0)
		feats.append(0.0)
		feats.append(1.0)

	# (3 dims) Đạn nguy hiểm nhất (Egocentric: local_fwd, local_right, approaching_speed)
	if bullet_node and is_instance_valid(bullet_node):
		var delta_b = bullet_node.global_position - my_pos
		var approaching = 0.0
		if "velocity" in bullet_node:
			var b_vel: Vector2 = bullet_node.velocity
			var to_me = -delta_b
			if to_me.length_squared() > 1e-4:
				approaching = clamp(b_vel.dot(to_me.normalized()) / 400.0, -1.0, 1.0)
		var b_vec = delta_b.rotated(-my_rot) if is_egocentric else delta_b
		feats.append(snapped(clamp(b_vec.x / 600.0, -1.0, 1.0), 0.001))
		feats.append(snapped(clamp(b_vec.y / 600.0, -1.0, 1.0), 0.001))
		feats.append(snapped(approaching, 0.001))
	else:
		feats.append(0.0)
		feats.append(0.0)
		feats.append(0.0)

	return feats

func _draw() -> void:
	## Vẽ trực quan các tia radar và điểm va chạm lên màn hình để debug.
	if not debug_draw or not owner_player or last_scan_results.is_empty():
		return
		
	# Draw rays relative to player center
	for r in last_scan_results:
		var hit_world_pos: Vector2 = r.get("hit_pos", Vector2.ZERO)
		var local_end = to_local(hit_world_pos)
		var type_id = r.get("hit_type_id", 0)
		var col = Color(0.2, 0.8, 0.2, 0.3) # Green = clear
		if type_id == 1:
			col = Color(0.8, 0.8, 0.2, 0.6) # Yellow = wall
		elif type_id == 2:
			col = Color(0.9, 0.2, 0.2, 0.8) # Red = enemy
		elif type_id == 3:
			col = Color(0.2, 0.4, 1.0, 0.8) # Blue = bullet
			
		draw_line(Vector2.ZERO, local_end, col, 1.5)
		draw_circle(local_end, 3.0, col)

	if draw_tactical_rings:
		var cfg = RewardProfiles.get_config()
		var r1 = float(cfg.get("ring1_danger_px", 160.0))
		var r2 = float(cfg.get("ring2_safe_max_px", 420.0))
		var r3 = float(cfg.get("ring3_outer_max_px", 720.0))
		var in_r1 = last_enemy_dist_px >= 0.0 and last_enemy_dist_px < r1 and last_enemy_has_los
		var in_r2 = last_enemy_dist_px >= r1 and last_enemy_dist_px <= r2 and last_enemy_has_los
		var in_r3 = last_enemy_dist_px > r2 and last_enemy_dist_px <= r3 and last_enemy_has_los

		draw_arc(Vector2.ZERO, r1, 0.0, TAU, 64, Color(1.0, 0.25, 0.25, 0.85 if in_r1 else 0.30), 2.5 if in_r1 else 1.2, true)
		draw_arc(Vector2.ZERO, r2, 0.0, TAU, 80, Color(0.20, 0.90, 0.35, 0.80 if in_r2 else 0.25), 2.5 if in_r2 else 1.2, true)
		draw_arc(Vector2.ZERO, r3, 0.0, TAU, 96, Color(0.25, 0.65, 1.0, 0.75 if in_r3 else 0.20), 2.5 if in_r3 else 1.2, true)
