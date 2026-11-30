extends Node2D
class_name RadarSensor

@export var ray_count: int = 8
@export var max_range: float = 500.0
@export var debug_draw: bool = false

var last_scan_results: Array[Dictionary] = []
var owner_player: CharacterBody2D = null

func _ready() -> void:
	if get_parent() is CharacterBody2D:
		owner_player = get_parent() as CharacterBody2D

func _process(_delta: float) -> void:
	if debug_draw:
		queue_redraw()

func scan(player: CharacterBody2D) -> Dictionary:
	owner_player = player
	last_scan_results.clear()
	
	var space_state = player.get_world_2d().direct_space_state
	var my_pos = player.global_position
	var my_rot = player.rotation
	
	var ray_data: Array[Dictionary] = []
	var flat_features: Array[float] = []
	
	# 1. 8-Ray Omnidirectional Radar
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
			if collider is StaticBody2D or (collider is Node and collider.is_in_group("walls")):
				hit_type_str = "wall"
				hit_type_id = 1
			elif collider is CharacterBody2D and collider != player:
				hit_type_str = "enemy"
				hit_type_id = 2
			elif collider.is_in_group("bullets"):
				hit_type_str = "bullet"
				hit_type_id = 3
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
	
	var players = player.get_tree().get_nodes_in_group("players")
	var min_e_dist = INF
	for other in players:
		if other != player and other is CharacterBody2D and not other.is_dead:
			var d = my_pos.distance_to(other.global_position)
			if d < min_e_dist:
				min_e_dist = d
				nearest_enemy_dist = min(1.0, d / 1000.0)
				var to_enemy = (other.global_position - my_pos).angle()
				nearest_enemy_rel_angle = wrapf(to_enemy - my_rot, -PI, PI)
				found_enemy = true
				
	flat_features.append(nearest_enemy_dist if found_enemy else 1.0)
	flat_features.append(nearest_enemy_rel_angle / PI if found_enemy else 0.0)
	
	# 3. Nearest Bullet Danger Tracking
	var nearest_bullet_dist: float = 1.0
	var nearest_bullet_rel_angle: float = 0.0
	var found_bullet: bool = false
	
	var bullets = player.get_tree().get_nodes_in_group("bullets")
	var min_b_dist = INF
	for b in bullets:
		if b is Node2D and is_instance_valid(b):
			var d = my_pos.distance_to(b.global_position)
			if d < min_b_dist:
				min_b_dist = d
				nearest_bullet_dist = min(1.0, d / 600.0)
				var to_b = (b.global_position - my_pos).angle()
				nearest_bullet_rel_angle = wrapf(to_b - my_rot, -PI, PI)
				found_bullet = true
				
	flat_features.append(nearest_bullet_dist if found_bullet else 1.0)
	flat_features.append(nearest_bullet_rel_angle / PI if found_bullet else 0.0)
	
	return {
		"rays": ray_data,
		"nearest_enemy": {
			"found": found_enemy,
			"distance_normalized": snapped(nearest_enemy_dist, 0.001),
			"relative_angle_rad": snapped(nearest_enemy_rel_angle, 0.001)
		},
		"nearest_bullet": {
			"found": found_bullet,
			"distance_normalized": snapped(nearest_bullet_dist, 0.001),
			"relative_angle_rad": snapped(nearest_bullet_rel_angle, 0.001)
		},
		"flat_features": flat_features
	}

func _draw() -> void:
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
