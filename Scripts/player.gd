extends CharacterBody2D
class_name Player

signal health_changed(player: Player, new_health: int, max_health: int)
signal ammo_changed(player: Player, new_ammo: int, max_ammo: int, regen_progress: float)
signal survival_time_updated(time_seconds: float)

@export var player_id: int = 1
@export var player_name: String = "Player 1"

@export var body_color: Color = Color(0.18, 0.72, 1.0)
@export var barrel_color: Color = Color(0.18, 0.29, 1.0)
@export var bullet_color: Color = Color(0.15, 0.15, 0.8)

@export var max_health: int = 3
@export var invincible_duration: float = 1.0
var current_health: int = 3
var is_invincible: bool = false
var _invincible_tween: Tween = null

@export var max_ammo: int = 5
var current_ammo: int = 5
@export var ammo_regen_interval: float = 2.0
var ammo_regen_timer: float = 0.0

@export var speed: float = 245.0
@export_range(0.4, 1.0, 0.02) var reverse_speed_ratio: float = 0.72
@export var rotation_speed: float = 4.6
@export var move_accel: float = 1250.0
@export var move_decel: float = 1550.0
@export var tank_controls: bool = true # false: 8-way directional, true: tank controls (tiến/lùi + xoay)

@export var bullet_scene: PackedScene = preload("res://Scenes/bullet.tscn")

# ---- AI, RADAR & IMITATION RECORDING ----
@export_group("AI & Imitation Mode")
@export var imitation_mode: bool = false # Enable to replay movements from JSON file
@export var imitation_file_path: String = "" # Path to replay file (leave empty for default)
@export var ai_network_mode: bool = false # Enable to connect to local Python AI server via TCP Socket
@export var sparring_bot_mode: bool = false # Bot luật cứng (quân xanh) để train RL giai đoạn 2 (mặc định TẮT)
@export var sparring_bot_shoot_enabled: bool = true # Cho phép bot quân xanh bắn trả
@export_range(0.3, 3.0, 0.1) var sparring_bot_shoot_interval: float = 0.9 # Chu kỳ bắn của bot quân xanh (giây)
@export var recording_enabled: bool = false # Auto-record trajectory when not in imitation mode (tắt mặc định tránh ghi đè rác)
@export var auto_save_on_game_over: bool = true
@export var show_radar_debug: bool = false # Draw radar rays on screen

var radar_sensor: RadarSensor = null
var state_recorder: StateRecorder = null
var network_controller: AINetworkController = null
var _wants_to_shoot_this_tick: bool = false
var accumulated_reward: float = 0.0
var _bot_move_dir: Vector2 = Vector2.RIGHT
var _bot_dir_timer: float = 0.0
var _bot_shoot_timer: float = 0.0

func add_reward(amount: float) -> void:
	## Cộng thêm điểm thưởng/phạt RL tích lũy cho bước hiện tại.
	accumulated_reward += amount

func get_and_reset_reward() -> float:
	## Lấy tổng điểm thưởng tích lũy trong bước và đặt lại về 0.
	var r = accumulated_reward
	accumulated_reward = 0.0
	return r

var survival_time: float = 0.0
var is_dead: bool = false

@onready var muzzle: Marker2D = $Muzzle
@onready var body_rect: ColorRect = $ColorRect
@onready var barrel_rect: ColorRect = $ColorRect2

func _ready() -> void:
	## Khởi tạo thông số máu, đạn, màu sắc và thiết lập radar/recorder cho Player.
	_ensure_input_actions()
	set_collision_mask_value(1, true) # Va chạm với Player khác (không chồng lấn)
	set_collision_mask_value(2, true) # Va chạm với Tường và Biên
	current_health = max_health
	current_ammo = max_ammo
	add_to_group("players")
	
	if player_id == 2 and bullet_color == Color(0.15, 0.15, 0.8):
		bullet_color = Color(1.0, 0.42, 0.08)
		
	if body_rect:
		body_rect.color = body_color
	if barrel_rect:
		barrel_rect.color = barrel_color
		
	health_changed.emit(self, current_health, max_health)
	ammo_changed.emit(self, current_ammo, max_ammo, 0.0)
	
	# Cho phép CLI --self-play bật AI Network Mode cho cả Player 1 (Nấc 2 Self-Play)
	if player_id == 1:
		for arg in OS.get_cmdline_user_args():
			if arg == "--self-play":
				ai_network_mode = true
				sparring_bot_mode = false
				imitation_mode = false
				break

	# Setup Radar Sensor & State Recorder
	_setup_radar_and_recorder()

func _setup_radar_and_recorder() -> void:
	## Tạo và cấu hình RadarSensor, StateRecorder hoặc AINetworkController.
	radar_sensor = RadarSensor.new()
	radar_sensor.name = "RadarSensor"
	radar_sensor.debug_draw = show_radar_debug
	add_child(radar_sensor)
	
	state_recorder = StateRecorder.new()
	state_recorder.name = "StateRecorder"
	add_child(state_recorder)
	state_recorder.setup(self, radar_sensor)
	
	if ai_network_mode:
		network_controller = AINetworkController.new()
		network_controller.name = "AINetworkController"
		network_controller.enabled = true
		add_child(network_controller)
		print("[%s] AI Network Mode ENABLED. Attempting socket connection..." % player_name)
	elif imitation_mode:
		var target_file = imitation_file_path
		if target_file == "":
			var p_key = player_name.to_lower().replace(" ", "_")
			target_file = "res://Recordings/%s_trajectory.json" % p_key
			
		var loaded = state_recorder.load_imitation_file(target_file)
		if loaded:
			print("[%s] Imitation Mode ENABLED. Replaying from: %s" % [player_name, target_file])
		else:
			push_warning("[%s] Could not load imitation file '%s'. Falling back to normal input." % [player_name, target_file])
			imitation_mode = false
			if recording_enabled:
				state_recorder.start_recording()
	elif sparring_bot_mode:
		print("[%s] Sparring Bot Mode ENABLED (shoot=%s, interval=%.1fs)." % [player_name, str(sparring_bot_shoot_enabled), sparring_bot_shoot_interval])
	elif recording_enabled and DisplayServer.get_name() != "headless":
		state_recorder.start_recording()

func _process(delta: float) -> void:
	## Cập nhật thời gian sống sót và hồi đạn định kỳ mỗi 2 giây.
	if is_dead:
		return
		
	# Update survival time
	survival_time += delta
	survival_time_updated.emit(survival_time)
	
	# Ammo regeneration: 1 bullet every 2 seconds up to max_ammo
	if current_ammo < max_ammo:
		ammo_regen_timer += delta
		if ammo_regen_timer >= ammo_regen_interval:
			current_ammo += 1
			ammo_regen_timer = 0.0
			ammo_changed.emit(self, current_ammo, max_ammo, 0.0)
		else:
			ammo_changed.emit(self, current_ammo, max_ammo, ammo_regen_timer / ammo_regen_interval)
	else:
		ammo_regen_timer = 0.0

func _physics_process(delta: float) -> void:
	## Xử lý di chuyển theo chế độ điều khiển (người chơi, bot tập, imitation hoặc socket AI).
	if is_dead:
		return
		
	# If network AI is connected and controlling this player, let it handle physics
	if ai_network_mode and network_controller and network_controller.is_connected_to_server:
		return
		
	var input_dir: Vector2 = Vector2.ZERO
	
	if imitation_mode and state_recorder and state_recorder.is_replaying:
		# REPLAY / IMITATION MODE: Read action from recorded file
		var action = state_recorder.get_next_imitation_action(delta)
		input_dir = action.input_dir
		if action.shoot:
			shoot()
	elif sparring_bot_mode:
		# SPARRING BOT MODE: Bot luật cứng di chuyển & bắn trả để train RL giai đoạn 2
		input_dir = _get_sparring_bot_dir(delta)
	else:
		# NORMAL HUMAN INPUT MODE
		input_dir = _get_human_input_dir()
		
		# Record state and action for this tick
		if recording_enabled and state_recorder and state_recorder.is_recording:
			state_recorder.record_tick(delta, input_dir, _wants_to_shoot_this_tick)
			_wants_to_shoot_this_tick = false
			
	_apply_movement(input_dir, delta)

func _get_sparring_bot_dir(delta: float) -> Vector2:
	## Tính hướng di chuyển cho bot tập (sparring bot) dùng để huấn luyện AI.
	var enemy: Player = null
	var min_dist: float = INF
	for node in get_tree().get_nodes_in_group("players"):
		if node is Player and node != self and not node.is_dead:
			var d = global_position.distance_to(node.global_position)
			if d < min_dist:
				min_dist = d
				enemy = node

	_bot_dir_timer -= delta
	_bot_shoot_timer = max(0.0, _bot_shoot_timer - delta)

	# Đổi hướng định kỳ hoặc khi chạm tường để tránh kẹt
	var has_los_enemy: bool = false
	if enemy:
		var space_state = get_world_2d().direct_space_state
		var los_q = PhysicsRayQueryParameters2D.create(global_position, enemy.global_position, 2, [get_rid(), enemy.get_rid()])
		has_los_enemy = space_state.intersect_ray(los_q).is_empty()

	if _bot_dir_timer <= 0.0 or get_slide_collision_count() > 0:
		_bot_dir_timer = randf_range(0.5, 1.2)
		if enemy:
			var level = get_tree().current_scene
			if not has_los_enemy and level and level.has_method("get_next_path_direction"):
				_bot_move_dir = level.get_next_path_direction(global_position, enemy.global_position)
			else:
				var to_enemy = (enemy.global_position - global_position).normalized()
				if min_dist > 340.0:
					_bot_move_dir = to_enemy.rotated(randf_range(-0.45, 0.45))
				elif min_dist < 170.0:
					# Lùi/lách khỏi tầm quá gần
					var side = -1.0 if randf() < 0.5 else 1.0
					_bot_move_dir = to_enemy.rotated(side * randf_range(1.4, 2.2))
				else:
					var side = -1.0 if randf() < 0.5 else 1.0
					_bot_move_dir = to_enemy.rotated(side * randf_range(0.6, 1.3))
		else:
			_bot_move_dir = Vector2.from_angle(randf_range(-PI, PI))

	# Bắn trả khi có tầm nhìn thẳng và nòng đang hướng tương đối về phía địch
	if enemy and has_los_enemy and sparring_bot_shoot_enabled and _bot_shoot_timer <= 0.0 and current_ammo > 0:
		var angle_to_enemy = (enemy.global_position - global_position).angle()
		var angle_diff = abs(angle_difference(rotation, angle_to_enemy))
		if angle_diff <= 0.35:
			shoot()
			_bot_shoot_timer = sparring_bot_shoot_interval

	if tank_controls:
		# Quy đổi vector hướng World-space sang lệnh lái tank_controls (x: xoay trái/phải, y: tiến/lùi)
		var desired_dir = _bot_move_dir
		if enemy and has_los_enemy and min_dist >= 180.0 and min_dist <= 440.0 and _bot_shoot_timer <= 0.25:
			# Ưu tiên xoay nòng nhắm địch khi sắp sẵn sàng bắn ở cự ly đẹp
			desired_dir = (enemy.global_position - global_position).normalized()
		var err = angle_difference(rotation, desired_dir.angle())
		var steer_x: float = 0.0
		if err < -0.12:
			steer_x = -1.0
		elif err > 0.12:
			steer_x = 1.0
		var throttle_y: float = 0.0
		if abs(err) < 1.05:
			throttle_y = -1.0 # Tiến tới khi mũi xe đã gần hướng đích
		elif enemy and has_los_enemy and min_dist < 160.0 and abs(err) > 2.0:
			throttle_y = 1.0 # Cài số lùi nếu địch đang ở ngay trước mặt
		return Vector2(steer_x, throttle_y)

	return _bot_move_dir

func _get_human_input_dir() -> Vector2:
	## Đọc hướng di chuyển từ bàn phím của người chơi.
	var dir: Vector2 = Vector2.ZERO
	if _is_right_pressed():
		dir.x += 1.0
	if _is_left_pressed():
		dir.x -= 1.0
	if _is_down_pressed():
		dir.y += 1.0
	if _is_up_pressed():
		dir.y -= 1.0
	return dir

func _apply_movement(input_dir: Vector2, delta: float) -> void:
	## Áp dụng vector hướng di chuyển và xoay thân xe tăng mượt mà.
	if tank_controls:
		if input_dir.x < 0:
			rotation -= rotation_speed * delta
		elif input_dir.x > 0:
			rotation += rotation_speed * delta
			
		var forward: Vector2 = Vector2.from_angle(rotation)
		var target_vel: Vector2 = Vector2.ZERO
		if input_dir.y < 0:
			target_vel = forward * speed
		elif input_dir.y > 0:
			target_vel = -forward * (speed * reverse_speed_ratio)
		var rate: float = move_accel if target_vel.length_squared() > 1.0 else move_decel
		velocity = velocity.move_toward(target_vel, rate * delta)
	else:
		if input_dir != Vector2.ZERO:
			var normalized_dir = input_dir.normalized()
			velocity = normalized_dir * speed
			var target_angle = normalized_dir.angle()
			rotation = rotate_toward(rotation, target_angle, rotation_speed * delta * 2.5)
		else:
			velocity = Vector2.ZERO
			
	move_and_slide()

func _is_up_pressed() -> bool:
	## Kiểm tra phím đi lên của Player tương ứng.
	if player_id == 1:
		return Input.is_action_pressed("p1_up") or Input.is_action_pressed("move_up") or Input.is_key_pressed(KEY_W)
	else:
		return Input.is_action_pressed("p2_up") or Input.is_key_pressed(KEY_UP)

func _is_down_pressed() -> bool:
	## Kiểm tra phím đi xuống của Player tương ứng.
	if player_id == 1:
		return Input.is_action_pressed("p1_down") or Input.is_action_pressed("move_down") or Input.is_key_pressed(KEY_S)
	else:
		return Input.is_action_pressed("p2_down") or Input.is_key_pressed(KEY_DOWN)

func _is_left_pressed() -> bool:
	## Kiểm tra phím sang trái của Player tương ứng.
	if player_id == 1:
		return Input.is_action_pressed("p1_left") or Input.is_action_pressed("move_left") or Input.is_key_pressed(KEY_A)
	else:
		return Input.is_action_pressed("p2_left") or Input.is_key_pressed(KEY_LEFT)

func _is_right_pressed() -> bool:
	## Kiểm tra phím sang phải của Player tương ứng.
	if player_id == 1:
		return Input.is_action_pressed("p1_right") or Input.is_action_pressed("move_right") or Input.is_key_pressed(KEY_D)
	else:
		return Input.is_action_pressed("p2_right") or Input.is_key_pressed(KEY_RIGHT)

func _unhandled_input(event: InputEvent) -> void:
	## Lắng nghe phím bắn đạn từ người chơi.
	if is_dead or imitation_mode or (ai_network_mode and network_controller and network_controller.is_connected_to_server):
		return
		
	var is_shoot_pressed: bool = false
	if player_id == 1:
		if event.is_action_pressed("p1_shoot") or event.is_action_pressed("shoot"):
			is_shoot_pressed = true
		elif event is InputEventKey:
			var key_event = event as InputEventKey
			if key_event.pressed and not key_event.echo and key_event.keycode == KEY_SPACE:
				is_shoot_pressed = true
	else:
		if event.is_action_pressed("p2_shoot"):
			is_shoot_pressed = true
		elif event is InputEventKey:
			var key_event = event as InputEventKey
			if key_event.pressed and not key_event.echo and (key_event.keycode == KEY_P or key_event.physical_keycode == KEY_P):
				is_shoot_pressed = true
				
	if is_shoot_pressed:
		_wants_to_shoot_this_tick = true
		shoot()

func shoot() -> void:
	## Bắn một viên đạn từ nòng súng nếu còn đạn, không bị đầu nòng chui xuyên tường và cập nhật HUD.
	if current_ammo <= 0 or is_dead:
		return

	var spawn_pos = muzzle.global_position if muzzle else (global_position + Vector2.from_angle(rotation) * 35.0)
	# Chống lỗi đầu nòng (38px) thò xuyên qua tường mỏng 20px khi xe áp sát mặt tường
	var space_state = get_world_2d().direct_space_state
	var barrel_query = PhysicsRayQueryParameters2D.create(global_position, spawn_pos, 2, [get_rid()])
	if not space_state.intersect_ray(barrel_query).is_empty():
		return
		
	current_ammo -= 1
	var progress = (ammo_regen_timer / ammo_regen_interval) if current_ammo < max_ammo else 0.0
	ammo_changed.emit(self, current_ammo, max_ammo, progress)
	
	if bullet_scene:
		var bullet = bullet_scene.instantiate()
		bullet.global_position = spawn_pos
		bullet.direction = Vector2.from_angle(rotation)
		bullet.shooter = self
		bullet.bullet_color = bullet_color
		get_parent().add_child(bullet)

func take_damage(amount: int = 1) -> void:
	## Trừ máu khi trúng đạn, kích hoạt bất tử 1s và kiểm tra điều kiện tử vong.
	if is_dead or is_invincible:
		return
		
	current_health = max(0, current_health - amount)
	add_reward(-3.0 * amount) # Penalty for taking damage
	health_changed.emit(self, current_health, max_health)
	
	if current_health <= 0:
		die()
	else:
		_start_invincibility()

func _start_invincibility() -> void:
	## Kích hoạt trạng thái bất tử trong 1s kèm hiệu ứng nhấp nháy giữa đỏ và màu gốc.
	is_invincible = true
	if _invincible_tween and _invincible_tween.is_valid():
		_invincible_tween.kill()
		
	var flash_cycles: int = 5
	var half_step: float = invincible_duration / float(flash_cycles * 2)
	_invincible_tween = create_tween()
	for _i in range(flash_cycles):
		_invincible_tween.tween_property(self, "modulate", Color(1.0, 0.25, 0.25, 1.0), half_step)
		_invincible_tween.tween_property(self, "modulate", Color.WHITE, half_step)
	_invincible_tween.finished.connect(func():
		is_invincible = false
		modulate = Color.WHITE
	)

func reset_invincibility() -> void:
	## Hủy trạng thái bất tử và khôi phục màu sắc gốc của Player.
	is_invincible = false
	if _invincible_tween and _invincible_tween.is_valid():
		_invincible_tween.kill()
	modulate = Color.WHITE

func die() -> void:
	## Xử lý khi Player hết máu: cộng điểm cho đối thủ, lưu recording và báo về Level.
	if is_dead:
		return
	is_dead = true
	GameManager.final_survival_time = survival_time
	add_reward(-10.0) # Penalty for dying
	
	# Reward opponent for winning
	var all_players = get_tree().get_nodes_in_group("players")
	for p in all_players:
		if p != self and p is Player and p.has_method("add_reward"):
			p.add_reward(10.0)
	
	# Save recording if recording mode is active
	if recording_enabled and state_recorder and not imitation_mode and auto_save_on_game_over:
		var saved_path = state_recorder.stop_and_save()
		if saved_path != "":
			print("[%s] Trajectory successfully saved to: %s" % [player_name, saved_path])
			
	# Check if level has automatic RL round reset active
	var level = get_tree().current_scene
	if level and level.has_method("on_player_died"):
		level.on_player_died(self)
		return
			
	# Normal Human Play: The surviving player wins and transition to game_over scene!
	if player_id == 1:
		GameManager.winner_name = "Player 2"
	else:
		GameManager.winner_name = "Player 1"
		
	get_tree().change_scene_to_file("res://Scenes/game_over.tscn")

func _exit_tree() -> void:
	## Lưu dữ liệu quỹ đạo dự phòng khi scene bị đóng trước lúc Player chết.
	# Fallback save in case level was closed/reloaded before player died
	if recording_enabled and state_recorder and not imitation_mode and auto_save_on_game_over and not is_dead:
		state_recorder.stop_and_save()

func _ensure_input_actions() -> void:
	## Đảm bảo các phím điều khiển cho Player 1 và Player 2 đã được đăng ký trong InputMap.
	# P1: WASD + Space
	_register_action("p1_left", KEY_A)
	_register_action("p1_right", KEY_D)
	_register_action("p1_up", KEY_W)
	_register_action("p1_down", KEY_S)
	_register_action("p1_shoot", KEY_SPACE)
	
	# P2: Arrow keys + P
	_register_action("p2_left", KEY_LEFT)
	_register_action("p2_right", KEY_RIGHT)
	_register_action("p2_up", KEY_UP)
	_register_action("p2_down", KEY_DOWN)
	_register_action("p2_shoot", KEY_P)

func _register_action(action_name: String, keycode: Key) -> void:
	## Đăng ký một phím bấm vào InputMap nếu chưa tồn tại.
	if not InputMap.has_action(action_name):
		InputMap.add_action(action_name)
		var ev = InputEventKey.new()
		ev.physical_keycode = keycode
		InputMap.action_add_event(action_name, ev)
