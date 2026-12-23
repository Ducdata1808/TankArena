extends Node
class_name AINetworkController

signal connected_to_ai()
signal disconnected_from_ai()

@export var enabled: bool = false # Tick chọn để AI qua Socket điều khiển Player này
@export var host: String = "127.0.0.1"
@export var port: int = 11000
@export var send_interval_sec: float = 0.12 # ~8.3 Hz (mỗi 0.12 giây gửi 1 lần để xe di chuyển & xoay nòng dứt khoát)
@export var min_wall_shoot_distance: float = 90.0 # Khoảng cách tối thiểu tới tường trước nòng để cho phép AI bắn
@export var block_back_reflection_cos: float = -0.88 # Chặn bắn nếu đạn dội ngược trùng đường bắn (cos góc <= -0.88 ~ bắn gần vuông góc vào tường)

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
			
		if not player.is_dead:
			# 1. Gửi State & Reward sang Python định kỳ
			send_timer += delta
			if send_timer >= send_interval_sec:
				send_timer = 0.0
				_send_state_to_python(false)
				
			# 2. Đọc Action trả về từ Python
			_receive_actions_from_python()
			
			# 3. Áp dụng Action nhận được vào xe tăng
			_apply_ai_action(delta)
		
	elif status == StreamPeerTCP.STATUS_CONNECTING:
		pass
	else:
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
	# Khi đã ở trong tầm <= 250px, AI tự do lách ngang hoặc lùi né đạn mà không bị trừ điểm
	var enemy_has_los: bool = false
	var checked_los: bool = false
	if enemy:
		var dist_for_shaping = min_dist
		if cfg.get("use_path_distance", false):
			var level = get_tree().current_scene
			if level and level.has_method("get_path_distance_px"):
				var use_smooth = bool(cfg.get("smooth_path_distance", false))
				dist_for_shaping = level.get_path_distance_px(player.global_position, enemy.global_position, use_smooth)

		var effective_dist = max(dist_for_shaping, float(cfg.approach_combat_range_px))
		if _prev_effective_dist >= 0.0:
			shaping += (_prev_effective_dist - effective_dist) * float(cfg.approach_reward_per_px)
		_prev_effective_dist = effective_dist

		# 2. Thưởng nhẹ khi nòng súng ngắm hướng về phía kẻ địch (V6: chỉ thưởng khi đang có LOS)
		var angle_to_enemy = (enemy.global_position - player.global_position).angle()
		if abs(angle_difference(player.rotation, angle_to_enemy)) <= float(cfg.aim_angle_threshold_rad):
			var allow_aim = true
			if cfg.get("aim_requires_los", false):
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
			current_action = json.data
			if current_action.has("curriculum_stage"):
				var level = get_tree().current_scene
				if level and level.has_method("apply_curriculum_stage"):
					level.apply_curriculum_stage(int(current_action["curriculum_stage"]))
			if current_action.get("shoot", false):
				if not _is_unsafe_shot():
					var ammo_before_shot = player.current_ammo
					var had_ammo = ammo_before_shot > 0
					player.shoot()
					if had_ammo:
						_apply_shooting_reward(ammo_before_shot)

func _is_unsafe_shot() -> bool:
	## Kiểm tra phát bắn có nguy hiểm (tường quá gần hoặc đạn phản xạ dội ngược trùng đường bắn) hay không.
	if not player:
		return false
	var space_state = player.get_world_2d().direct_space_state
	var start_pos = player.global_position
	var shoot_dir = Vector2.from_angle(player.rotation)
	
	# Quét tia trên cả Layer 1 (Player) và Layer 2 (Wall) để biết đạn chạm địch trước hay chạm tường trước
	var max_check_dist = max(min_wall_shoot_distance, 500.0)
	var query = PhysicsRayQueryParameters2D.create(start_pos, start_pos + shoot_dir * max_check_dist, 1 | 2, [player])
	var hit = space_state.intersect_ray(query)
	if hit.is_empty():
		return false
		
	var collider = hit.get("collider")
	# Nếu chạm trực tiếp kẻ địch trước khi chạm tường -> an toàn, cho phép bắn
	if collider and collider.has_method("take_damage"):
		return false
		
	var dist = start_pos.distance_to(hit.position)
	# 1. Tường quá gần ngay trước nòng
	if min_wall_shoot_distance > 0.0 and dist < min_wall_shoot_distance:
		return true
		
	# 2. Đường đi phản xạ trùng ngược lại với đường đạn bắn ra (bắn gần vuông góc vào tường)
	var normal: Vector2 = hit.normal
	var reflected_dir = shoot_dir.bounce(normal).normalized()
	if shoot_dir.dot(reflected_dir) <= block_back_reflection_cos:
		return true
		
	return false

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
