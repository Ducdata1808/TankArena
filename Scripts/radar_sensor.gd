extends Node2D
class_name RadarSensor

@export var ray_count: int = 8
@export var max_range: float = 500.0
@export var v2_wall_ray_count: int = 16
@export var v2_wall_max_range: float = 600.0
@export var arena_size: Vector2 = Vector2(1280.0, 720.0)
@export var debug_draw: bool = false

var last_scan_results: Array[Dictionary] = []
var owner_player: CharacterBody2D = null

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
	## Xây dựng vector đặc trưng v2 (tường, kẻ địch, đường nhìn, đạn nguy hiểm).
	var feats: Array[float] = []

	# (16 dims) 16 tia quét Tường/Biên cố định theo World-space (0°, 22.5°, ..., 337.5°)
	for i in range(v2_wall_ray_count):
		var world_angle = i * (TAU / float(v2_wall_ray_count))
		var ray_end = my_pos + Vector2.from_angle(world_angle) * v2_wall_max_range
		var wall_query = PhysicsRayQueryParameters2D.create(my_pos, ray_end)
		wall_query.exclude = [player.get_rid()]
		wall_query.collision_mask = 2 # Layer 2: Wall and Border
		wall_query.collide_with_areas = false
		wall_query.collide_with_bodies = true
		var wall_hit = space_state.intersect_ray(wall_query)
		var wall_dist_norm = 1.0
		if wall_hit:
			wall_dist_norm = clamp(my_pos.distance_to(wall_hit.position) / v2_wall_max_range, 0.0, 1.0)
		feats.append(snapped(wall_dist_norm, 0.001))

	# (6 dims) Trạng thái bản thân (World-space position + orientation + HP/Ammo)
	var hp_ratio = 1.0
	var ammo_ratio = 1.0
	if "current_health" in player and "max_health" in player:
		hp_ratio = float(player.current_health) / max(1.0, float(player.max_health))
	if "current_ammo" in player and "max_ammo" in player:
		ammo_ratio = float(player.current_ammo) / max(1.0, float(player.max_ammo))

	feats.append(snapped(clamp(my_pos.x / arena_size.x, 0.0, 1.0), 0.001))
	feats.append(snapped(clamp(my_pos.y / arena_size.y, 0.0, 1.0), 0.001))
	feats.append(snapped(cos(my_rot), 0.001))
	feats.append(snapped(sin(my_rot), 0.001))
	feats.append(snapped(clamp(hp_ratio, 0.0, 1.0), 0.001))
	feats.append(snapped(clamp(ammo_ratio, 0.0, 1.0), 0.001))

	# (5 dims) Trạng thái đối thủ (World-space dx, dy, dist, has_los, aim_alignment)
	# Khi khuất tường (has_los=false), (dx, dy) tự chuyển thành hướng rẽ vòng tường theo BFS
	# để AI biết đi theo đường ngắn nhất qua khe tường thay vì đâm thẳng vào tường.
	if enemy_node:
		var aim_align = cos(angle_difference(my_rot, enemy_world_angle))
		var level = player.get_tree().current_scene
		if has_enemy_los:
			var delta_e = enemy_node.global_position - my_pos
			feats.append(snapped(clamp(delta_e.x / arena_size.x, -1.0, 1.0), 0.001))
			feats.append(snapped(clamp(delta_e.y / arena_size.y, -1.0, 1.0), 0.001))
			feats.append(snapped(clamp(enemy_dist_px / arena_size.x, 0.0, 1.0), 0.001))
		else:
			var nav_dir = (enemy_node.global_position - my_pos).normalized()
			var nav_dist = enemy_dist_px
			if level and level.has_method("get_next_path_direction"):
				nav_dir = level.get_next_path_direction(my_pos, enemy_node.global_position)
			if level and level.has_method("get_path_distance_px"):
				nav_dist = level.get_path_distance_px(my_pos, enemy_node.global_position, true)
			var max_nav_norm = max(1800.0, max(arena_size.x, arena_size.y) * 1.4)
			feats.append(snapped(clamp(nav_dir.x, -1.0, 1.0), 0.001))
			feats.append(snapped(clamp(nav_dir.y, -1.0, 1.0), 0.001))
			feats.append(snapped(clamp(nav_dist / max_nav_norm, 0.0, 1.0), 0.001))
		feats.append(1.0 if has_enemy_los else 0.0)
		feats.append(snapped(aim_align, 0.001))
	else:
		feats.append(0.0)
		feats.append(0.0)
		feats.append(1.0)
		feats.append(0.0)
		feats.append(0.0)

	# (3 dims) Đạn nguy hiểm nhất (World-space dx, dy, approaching_speed)
	if bullet_node and is_instance_valid(bullet_node):
		var delta_b = bullet_node.global_position - my_pos
		var approaching = 0.0
		if "velocity" in bullet_node:
			var b_vel: Vector2 = bullet_node.velocity
			var to_me = -delta_b
			if to_me.length_squared() > 1e-4:
				approaching = clamp(b_vel.dot(to_me.normalized()) / 400.0, -1.0, 1.0)
		feats.append(snapped(clamp(delta_b.x / 600.0, -1.0, 1.0), 0.001))
		feats.append(snapped(clamp(delta_b.y / 600.0, -1.0, 1.0), 0.001))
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
