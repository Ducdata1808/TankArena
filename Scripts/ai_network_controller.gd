extends Node
class_name AINetworkController

signal connected_to_ai()
signal disconnected_from_ai()

@export var enabled: bool = false # Tick chọn để AI qua Socket điều khiển Player này
@export var host: String = "127.0.0.1"
@export var port: int = 11000
@export var send_interval_sec: float = 0.12 # ~8.3 Hz (mỗi 0.12 giây gửi 1 lần để xe di chuyển & xoay nòng dứt khoát)
@export var min_wall_shoot_distance: float = 95.0 # Khoảng cách tối thiểu từ đầu nòng tới tường để cho phép AI bắn
@export var block_back_reflection_cos: float = -0.82 # Chặn bắn nếu đạn dội ngược trùng đường bắn
@export var self_ricochet_danger_radius: float = 54.0 # Bán kính nguy hiểm quanh thân xe (50x50 + đạn + dự phòng) khi kiểm tra đạn nảy
@export var unsafe_shot_check_max_dist: float = 680.0 # Tầm mô phỏng tối đa (px) cho kiểm tra đạn nảy 2 lần (~1.7s bay)

var env_id: int = -1
var player: Player = null
var tcp: StreamPeerTCP = StreamPeerTCP.new()
var is_connected_to_server: bool = false

var send_timer: float = 0.0
var reconnect_timer: float = 0.0
var rx_buffer: String = ""
var _prev_effective_dist: float = -1.0
var _prev_pos: Vector2 = Vector2.ZERO
var _has_prev_pos: bool = false
var _passed_wall_1: bool = false
var _passed_wall_2: bool = false
var _saw_enemy_los: bool = false
var _prev_bullet_dist: float = -1.0

# Lưu hành động mới nhất nhận được từ Python
var current_action: Dictionary = {"move_x": 0.0, "move_y": 0.0, "shoot": false}

func reset_shaping_state() -> void:
	## Đặt lại các biến theo dõi phục vụ tính điểm thưởng định hình (shaping reward).
	_prev_effective_dist = -1.0
	_has_prev_pos = false
	_passed_wall_1 = false
	_passed_wall_2 = false
	_saw_enemy_los = false
	_prev_bullet_dist = -1.0

func _ready() -> void:
	## Đọc tham số CLI (--port, --env-id) và khởi tạo kết nối TCP Socket nếu được bật.
	process_mode = Node.PROCESS_MODE_ALWAYS
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--port="):
			var p = int(arg.get_slice("=", 1))
			if p > 0:
				port = p
		elif arg.begins_with("--env-id="):
			env_id = int(arg.get_slice("=", 1))
	if get_parent() is Player:
		player = get_parent() as Player
		
	if enabled:
		connect_to_server()

func connect_to_server() -> void:
	## Thiết lập kết nối TCP tới địa chỉ host và port của Python Server.
	tcp.disconnect_from_host()
	rx_buffer = ""
	is_connected_to_server = false
	var err = tcp.connect_to_host(host, port)
	if err == OK:
		print("[%s] Đang kết nối tới Python AI Server tại %s:%d..." % [player.player_name if player else "AI", host, port])
	else:
		push_warning("[%s] Không thể bắt đầu kết nối tới %s:%d (Lỗi: %d)" % [player.player_name if player else "AI", host, port, err])

func _physics_process(delta: float) -> void:
	## Duy trì kết nối socket, gửi state/reward định kỳ và thực thi lệnh từ Python.
	if not enabled or not player:
		return
		
	tcp.poll()
	var status = tcp.get_status()
	
	if status == StreamPeerTCP.STATUS_CONNECTED:
		if not is_connected_to_server:
			is_connected_to_server = true
			print("[%s] ĐÃ KẾT NỐI THÀNH CÔNG TỚI PYTHON AI SERVER!" % player.player_name)
			connected_to_ai.emit()
			
		# Luôn đọc gói tin từ Python trước (kể cả khi đang tạm dừng PPO update)
		_receive_actions_from_python()
		if get_tree().paused:
			return

		if not player.is_dead:
			# 1. Gửi State & Reward sang Python định kỳ
			send_timer += delta
			if send_timer >= send_interval_sec:
				send_timer = 0.0
				_send_state_to_python(false)
				
			# 2. Áp dụng Action nhận được vào xe tăng
			_apply_ai_action(delta)
		
	elif status == StreamPeerTCP.STATUS_CONNECTING:
		pass
	else:
		if get_tree().paused:
			get_tree().paused = false
		if is_connected_to_server:
			is_connected_to_server = false
			print("[%s] Đã mất kết nối tới Python AI Server." % player.player_name)
			disconnected_from_ai.emit()
			
		# Thử kết nối lại mỗi 3 giây nếu server chưa bật
		reconnect_timer += delta
		if reconnect_timer >= 3.0:
			reconnect_timer = 0.0
			connect_to_server()

func _send_state_to_python(is_terminal: bool, round_result: String = "") -> void:
	## Đóng gói trạng thái radar, điểm thưởng và cờ kết thúc ván gửi sang Python.
	if not player:
		return
		
	var radar_info = player.radar_sensor.scan(player) if player.radar_sensor else {}
	
	# Thu thập điểm thưởng tích lũy trong tick này
	var cfg = RewardProfiles.get_config()
	var step_reward: float = player.get_and_reset_reward()
	if not is_terminal:
		step_reward += cfg.time_penalty
		if cfg.use_shaping:
			step_reward += _compute_shaping_reward(cfg)
	else:
		reset_shaping_state()
		
	var packet = {
		"env_id": env_id,
		"state": {
			"player_id": player.player_id,
			"player_name": player.player_name,
			"health": player.current_health,
			"max_health": player.max_health,
			"ammo": player.current_ammo,
			"max_ammo": player.max_ammo,
			"ammo_cooldown": snapped(player.ammo_regen_timer, 0.01),
			"position": [snapped(player.global_position.x, 0.1), snapped(player.global_position.y, 0.1)],
			"rotation": snapped(player.rotation, 0.001),
			"radar": radar_info
		},
		"reward": snapped(step_reward, 0.001),
		"done": is_terminal,
		"round_result": round_result
	}
	
	# Gói tin kết thúc bằng \n
	var json_line = JSON.stringify(packet) + "\n"
	tcp.put_data(json_line.to_utf8_buffer())

func send_terminal_step(round_result: String = "") -> void:
	## Gửi gói tin kết thúc ván đấu (win/loss/draw) sang Python Server.
	if is_connected_to_server and player:
		_send_state_to_python(true, round_result)

func _compute_shaping_reward(cfg: Dictionary) -> float:
	## Tính toán điểm thưởng/phạt phụ trợ dựa trên tiến trình tiếp cận địch, né đạn và chạm tường.
	var shaping: float = 0.0

	# Tìm kẻ địch gần nhất còn sống
	var enemy: Player = null
	var min_dist: float = INF
	for node in get_tree().get_nodes_in_group("players"):
		if node is Player and node != player and not node.is_dead:
			var d = player.global_position.distance_to(node.global_position)
			if d < min_dist:
				min_dist = d
				enemy = node

	# 1. Potential-based approach reward (chỉ tính ngoài tầm giao tranh > combat_range_px)
	# Ở V10: khi đã có LOS (approach_only_without_los=true), tắt kéo sát để tránh bám đuôi,
	# thay bằng phạt quá gần (< 140px) và thưởng giữ cự ly giao tranh tối ưu (180 - 420px).
	var enemy_has_los: bool = false
	var checked_los: bool = false
	if enemy:
		var need_los_early: bool = bool(cfg.get("approach_only_without_los", false)) or float(cfg.get("optimal_range_los_reward", 0.0)) != 0.0
		if need_los_early:
			enemy_has_los = _has_line_of_sight(enemy)
			checked_los = true

		var dist_for_shaping = min_dist
		if cfg.get("use_path_distance", false):
			var level = get_tree().current_scene
			if level and level.has_method("get_path_distance_px"):
				var use_smooth = bool(cfg.get("smooth_path_distance", false))
				dist_for_shaping = level.get_path_distance_px(player.global_position, enemy.global_position, use_smooth)

		var effective_dist = max(dist_for_shaping, float(cfg.approach_combat_range_px))
		var allow_approach: bool = not (bool(cfg.get("approach_only_without_los", false)) and enemy_has_los)
		if allow_approach and _prev_effective_dist >= 0.0:
			shaping += (_prev_effective_dist - effective_dist) * float(cfg.approach_reward_per_px)
		_prev_effective_dist = effective_dist

		# 1b. Phạt áp sát quá gần (< too_close_range_px) để dẹp trò bám đuôi xoay vòng (V10+)
		var too_close_px = float(cfg.get("too_close_range_px", 0.0))
		if too_close_px > 0.0 and min_dist < too_close_px:
			shaping += float(cfg.get("too_close_penalty", 0.0))

		# 1c. Thưởng nhẹ khi đang có LOS và giữ cự ly giao tranh đẹp [min, max] (V10+)
		var opt_rew = float(cfg.get("optimal_range_los_reward", 0.0))
		if opt_rew != 0.0 and enemy_has_los:
			var opt_min = float(cfg.get("optimal_range_min_px", 180.0))
			var opt_max = float(cfg.get("optimal_range_max_px", 420.0))
			if min_dist >= opt_min and min_dist <= opt_max:
				shaping += opt_rew

		# 2. Thưởng nhẹ khi nòng súng ngắm hướng về phía kẻ địch (V6+: chỉ thưởng khi đang có LOS)
		var angle_to_enemy = (enemy.global_position - player.global_position).angle()
		if abs(angle_difference(player.rotation, angle_to_enemy)) <= float(cfg.aim_angle_threshold_rad):
			var allow_aim = true
			if cfg.get("aim_requires_los", false):
				if not checked_los:
					enemy_has_los = _has_line_of_sight(enemy)
					checked_los = true
				allow_aim = enemy_has_los
			if allow_aim:
				shaping += float(cfg.aim_reward)

	# 3. Phạt nhẹ khi đứng yên / kẹt tường
	if _has_prev_pos:
		if player.global_position.distance_to(_prev_pos) < float(cfg.stuck_move_threshold_px):
			shaping += float(cfg.stuck_penalty)
	_prev_pos = player.global_position
	_has_prev_pos = true

	# 4. Cột mốc vượt tường 1 lần/ván (SHAPED_V3 / V4)
	if cfg.get("use_wall_milestones", false):
		if player.player_id == 2:
			if not _passed_wall_1 and player.global_position.x < 840.0:
				_passed_wall_1 = true
				shaping += float(cfg.wall_1_milestone_reward)
			if not _passed_wall_2 and player.global_position.x < 380.0:
				_passed_wall_2 = true
				shaping += float(cfg.wall_2_milestone_reward)
		else:
			if not _passed_wall_1 and player.global_position.x > 420.0:
				_passed_wall_1 = true
				shaping += float(cfg.wall_1_milestone_reward)
			if not _passed_wall_2 and player.global_position.x > 880.0:
				_passed_wall_2 = true
				shaping += float(cfg.wall_2_milestone_reward)

	# 5. Thưởng 1 lần/ván khi lần đầu có tầm nhìn thẳng tới địch (LOS - V3/V4/V5/V6)
	var los_bonus = float(cfg.get("first_los_reward", 0.0))
	if los_bonus != 0.0 and enemy and not _saw_enemy_los:
		if not checked_los:
			enemy_has_los = _has_line_of_sight(enemy)
		if enemy_has_los:
			_saw_enemy_los = true
			shaping += los_bonus

	# 6. Phạt mỗi bước đang ủi sát vào tường (V3/V4/V5)
	var wall_pen = float(cfg.get("wall_collision_penalty", 0.0))
	if wall_pen != 0.0 and _is_touching_wall():
		shaping += wall_pen

	# 7. Thưởng mạnh khi né được đạn đang bay gần (< 220 px và khoảng cách tăng lên)
	var dodge_bonus = float(cfg.get("dodge_bullet_reward", 0.0))
	if dodge_bonus > 0.0:
		var min_b_dist: float = INF
		for b in get_tree().get_nodes_in_group("bullets"):
			if b is Node2D and is_instance_valid(b):
				var bd = player.global_position.distance_to(b.global_position)
				if bd < min_b_dist:
					min_b_dist = bd
		if min_b_dist < 220.0:
			if _prev_bullet_dist > 0.0 and min_b_dist > _prev_bullet_dist + 4.0:
				shaping += dodge_bonus
			_prev_bullet_dist = min_b_dist
		else:
			_prev_bullet_dist = -1.0

	return shaping

func _has_line_of_sight(enemy: Player) -> bool:
	## Kiểm tra xem có đường nhìn thẳng (không bị tường chắn) tới kẻ địch hay không.
	var space_state = player.get_world_2d().direct_space_state
	var query = PhysicsRayQueryParameters2D.create(player.global_position, enemy.global_position)
	query.collision_mask = 2 # Layer 2: Wall and Border
	query.exclude = [player.get_rid(), enemy.get_rid()]
	var hit = space_state.intersect_ray(query)
	return hit.is_empty()

func _is_touching_wall() -> bool:
	## Kiểm tra xem xe tăng có đang va chạm với tường hay không.
	for i in range(player.get_slide_collision_count()):
		var col = player.get_slide_collision(i)
		if col:
			var collider = col.get_collider()
			if collider and not collider.has_method("take_damage"):
				return true
	return false

func _receive_actions_from_python() -> void:
	## Đọc dữ liệu JSON hành động từ Python trả về qua TCP Socket.
	var available_bytes = tcp.get_available_bytes()
	if available_bytes <= 0:
		return
		
	var data = tcp.get_data(available_bytes)
	if data[0] != OK:
		return
		
	var chunk: PackedByteArray = data[1]
	rx_buffer += chunk.get_string_from_utf8()
	
	# Đọc từng dòng kết thúc bằng \n
	while "\n" in rx_buffer:
		var newline_pos = rx_buffer.find("\n")
		var line = rx_buffer.substr(0, newline_pos).strip_edges()
		rx_buffer = rx_buffer.substr(newline_pos + 1)
		
		if line.is_empty():
			continue
			
		var json = JSON.new()
		if json.parse(line) == OK and json.data is Dictionary:
			if json.data.has("pause"):
				get_tree().paused = bool(json.data["pause"])
				continue
			current_action = json.data
			if current_action.has("curriculum_stage"):
				var level = get_tree().current_scene
				if level and level.has_method("apply_curriculum_stage"):
					level.apply_curriculum_stage(int(current_action["curriculum_stage"]))
			if current_action.get("shoot", false):
				var ammo_before_shot = player.current_ammo
				if not _is_unsafe_shot():
					var had_ammo = ammo_before_shot > 0
					player.shoot()
					if had_ammo:
						_apply_shooting_reward(ammo_before_shot)
				elif ammo_before_shot > 0:
					_apply_blocked_unsafe_shot_penalty()

func _dist_point_to_segment(pt: Vector2, a: Vector2, b: Vector2) -> float:
	## Khoảng cách ngắn nhất từ điểm pt đến đoạn thẳng [a, b].
	var ab = b - a
	var len_sq = ab.length_squared()
	if len_sq <= 1e-6:
		return pt.distance_to(a)
	var t = clamp((pt - a).dot(ab) / len_sq, 0.0, 1.0)
	return pt.distance_to(a + ab * t)

func _is_unsafe_shot() -> bool:
	## Mô phỏng tối đa 2 lần nảy tường từ đầu nòng để chặn bắn gần tường, dội ngược 1 lần,
	## phản xạ góc vuông 90° (2 lần nảy) hoặc cắt ngang hướng di chuyển sắp tới của chính xe.
	if not player:
		return false
	var space_state = player.get_world_2d().direct_space_state
	var center_pos = player.global_position
	var shoot_dir = Vector2.from_angle(player.rotation)
	var muzzle_pos = player.muzzle.global_position if player.muzzle else (center_pos + shoot_dir * 38.0)

	# 0. Nếu đầu nòng đang áp sát/chui vào mặt tường -> chặn ngay
	var muzzle_q = PhysicsRayQueryParameters2D.create(center_pos, muzzle_pos, 2, [player])
	if not space_state.intersect_ray(muzzle_q).is_empty():
		return true

	var seg_start = muzzle_pos
	var ray_dir = shoot_dir
	var traveled: float = 0.0
	var max_dist: float = max(unsafe_shot_check_max_dist, min_wall_shoot_distance + 100.0)
	const BULLET_SPEED: float = 400.0

	for bounce_idx in range(3):
		var rem_dist = max_dist - traveled
		if rem_dist <= 1.0:
			break
		var seg_end_target = seg_start + ray_dir * rem_dist
		var exclude_list = [player] if bounce_idx == 0 else []
		var query = PhysicsRayQueryParameters2D.create(seg_start, seg_end_target, 1 | 2, exclude_list)
		var hit = space_state.intersect_ray(query)
		var seg_end = hit.position if not hit.is_empty() else seg_end_target
		var collider = hit.get("collider") if not hit.is_empty() else null

		# Sau lần nảy 1 hoặc 2: kiểm tra tia phản xạ có cắt vào vị trí hiện tại hoặc vị trí dự đoán của chính xe không
		if bounce_idx >= 1:
			if collider == player:
				return true
			if _dist_point_to_segment(center_pos, seg_start, seg_end) < self_ricochet_danger_radius:
				return true
			var seg_vec = seg_end - seg_start
			var seg_len = seg_vec.length()
			if seg_len > 1e-4:
				var proj_t = clamp((center_pos - seg_start).dot(seg_vec) / (seg_len * seg_len), 0.0, 1.0)
				var t_arrive = clamp((traveled + proj_t * seg_len) / BULLET_SPEED, 0.0, 0.7)
				var pred_pos = center_pos + player.velocity * t_arrive
				if _dist_point_to_segment(pred_pos, seg_start, seg_end) < self_ricochet_danger_radius:
					return true

		if hit.is_empty():
			break

		# Nếu tia chạm trực tiếp kẻ địch trước khi quay lại đe dọa bản thân -> an toàn, cho phép bắn
		if collider and collider.has_method("take_damage") and collider != player:
			return false

		var hit_dist = seg_start.distance_to(hit.position)
		var normal: Vector2 = hit.normal
		var reflected_dir = ray_dir.bounce(normal).normalized()

		if bounce_idx == 0:
			# 1. Tường quá gần ngay trước đầu nòng
			if min_wall_shoot_distance > 0.0 and hit_dist < min_wall_shoot_distance:
				return true
			# 2. Đạn dội ngược gần vuông góc ngay lần nảy đầu
			if ray_dir.dot(reflected_dir) <= block_back_reflection_cos:
				return true

		traveled += hit_dist
		ray_dir = reflected_dir
		seg_start = hit.position + normal * 2.0

	return false

func _apply_blocked_unsafe_shot_penalty() -> void:
	## Phạt nhẹ khi AI ra lệnh bắn nguy hiểm bị chặn để PPO học bỏ thói quen xả đạn vào tường
	## mà không làm AI sợ bấm nút bắn ở trạng thái an toàn.
	var cfg = RewardProfiles.get_config()
	if not cfg.get("use_purposeful_shooting", false):
		return
	var pen = float(cfg.get("blind_shot_penalty", 0.0))
	if pen != 0.0:
		player.add_reward(max(-0.05, pen * 0.5))

func _apply_shooting_reward(ammo_before_shot: int = 0) -> void:
	## Tính điểm thưởng/phạt cho hành động bắn đạn (phạt nếu bắn mù khi khuất tường).
	var cfg = RewardProfiles.get_config()
	if not cfg.get("use_purposeful_shooting", false):
		return

	var enemy: Player = null
	var min_dist: float = INF
	for node in get_tree().get_nodes_in_group("players"):
		if node is Player and node != player and not node.is_dead:
			var d = player.global_position.distance_to(node.global_position)
			if d < min_dist:
				min_dist = d
				enemy = node

	if enemy and _has_line_of_sight(enemy):
		var angle_to_enemy = (enemy.global_position - player.global_position).angle()
		if abs(angle_difference(player.rotation, angle_to_enemy)) <= float(cfg.aim_angle_threshold_rad):
			player.add_reward(float(cfg.aimed_shot_reward))
			return

	var high_ammo_thresh = int(cfg.get("blind_shot_high_ammo_threshold", 999))
	if ammo_before_shot >= high_ammo_thresh and cfg.has("blind_shot_penalty_high_ammo"):
		player.add_reward(float(cfg.blind_shot_penalty_high_ammo))
	else:
		player.add_reward(float(cfg.blind_shot_penalty))

func _apply_ai_action(delta: float) -> void:
	## Áp dụng vector di chuyển nhận từ Python vào xe tăng.
	var move_x = float(current_action.get("move_x", 0.0))
	var move_y = float(current_action.get("move_y", 0.0))
	var dir = Vector2(move_x, move_y)
	
	player._apply_movement(dir, delta)
