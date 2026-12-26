extends Node2D
class_name Level

@onready var p1: Player = $Player1
@onready var p2: Player = $Player2
@onready var ui: CanvasLayer = $UI

@export var enable_training_speedup: bool = false
@export_range(1.0, 12.0, 0.5) var training_time_scale: float = 1.0
@export var reward_profile: RewardProfiles.Profile = RewardProfiles.Profile.SHAPED_V6
@export_range(0.0, 120.0, 1.0) var max_rl_round_time_sec: float = 60.0
@export var randomize_spawn_in_rl: bool = true
@export var use_general_random_spawn: bool = true
@export var use_dynamic_round_timeout: bool = false
@export var auto_curriculum_enabled: bool = false
@export var show_game_over_when_playing: bool = true

var p1_spawn_pos = Vector2(120, 120)
var p1_spawn_rot = 0.785398

var p2_spawn_pos = Vector2(1160, 600)
var p2_spawn_rot = -2.35619

var arena_size: Vector2 = Vector2(1280.0, 720.0)
var is_resetting: bool = false
var total_rounds_played: int = 0
var current_round_time: float = 0.0
var _active_round_time_limit: float = 60.0
var _path_grid: PathDistanceGrid = PathDistanceGrid.new()
var _path_grid_ready: bool = false
var _current_curriculum_stage: int = -1
var _self_play_mode: bool = false

func _ready() -> void:
	## Khởi tạo bản đồ, đọc tham số CLI, lưu vị trí spawn và áp dụng tốc độ huấn luyện.
	_apply_cli_overrides()
	arena_size = _detect_arena_size()
	_active_round_time_limit = max_rl_round_time_sec

	if p1:
		p1_spawn_pos = p1.global_position
		p1_spawn_rot = p1.rotation
		if p1.radar_sensor:
			p1.radar_sensor.arena_size = arena_size
	if p2:
		p2_spawn_pos = p2.global_position
		p2_spawn_rot = p2.rotation
		if p2.radar_sensor:
			p2.radar_sensor.arena_size = arena_size

	RewardProfiles.active_profile = reward_profile
	var reward_cfg = RewardProfiles.get_config()
	print("[Level] Reward Profile đang dùng: %s | Arena: %.0fx%.0f | Self-Play: %s" % [
		reward_cfg.name, arena_size.x, arena_size.y, str(_self_play_mode)
	])

	_apply_training_speedup()

func _detect_arena_size() -> Vector2:
	## Tự động phát hiện kích thước sân đấu dựa trên node Background.
	var bg = get_node_or_null("Background")
	if bg and bg is Control:
		var sz = Vector2(bg.size.x * abs(bg.scale.x), bg.size.y * abs(bg.scale.y))
		if sz.x >= 320.0 and sz.y >= 240.0:
			return sz
	return Vector2(1280.0, 720.0)

func _apply_cli_overrides() -> void:
	## Đọc và áp dụng các cờ cấu hình truyền từ dòng lệnh (--time-scale, --self-play, --seed...).
	var user_args = OS.get_cmdline_user_args()
	for arg in user_args:
		if arg.begins_with("--time-scale="):
			var val = float(arg.get_slice("=", 1))
			if val > 1.0:
				enable_training_speedup = true
				training_time_scale = clamp(val, 1.0, 16.0)
			else:
				enable_training_speedup = false
				training_time_scale = 1.0
		elif arg.begins_with("--seed="):
			var s = int(arg.get_slice("=", 1))
			seed(s)
		elif arg.begins_with("--max-round-time="):
			var mt = float(arg.get_slice("=", 1))
			if mt >= 0.0:
				max_rl_round_time_sec = mt
		elif arg.begins_with("--reward-profile="):
			var prof_name = arg.get_slice("=", 1)
			var parsed = RewardProfiles.parse_profile_name(prof_name)
			if parsed >= 0:
				reward_profile = parsed as RewardProfiles.Profile
		elif arg == "--self-play":
			_self_play_mode = true
		elif arg == "--dynamic-timeout":
			use_dynamic_round_timeout = true
		elif arg == "--general-spawn":
			use_general_random_spawn = true

func _exit_tree() -> void:
	## Khôi phục tốc độ thời gian mặc định (1.0) khi thoát khỏi scene.
	Engine.time_scale = 1.0
	Engine.max_physics_steps_per_frame = 8

func _physics_process(delta: float) -> void:
	## Đếm thời gian ván đấu RL và xử lý hết giờ (timeout).
	# Xây lưới BFS trên physics tick đầu tiên (thân xe tròn r=25px + lề an toàn 5px = 30px)
	if not _path_grid_ready:
		_path_grid.build_from_world(get_world_2d().direct_space_state, 30.0, arena_size)
		_path_grid_ready = true
		if use_general_random_spawn and randomize_spawn_in_rl and (_self_play_mode or OS.get_cmdline_user_args().size() > 0):
			reset_round()

	if is_resetting or _active_round_time_limit <= 0.0:
		return

	if not _is_rl_socket_connected():
		return

	current_round_time += delta
	if current_round_time >= _active_round_time_limit:
		_on_rl_round_timeout()

func get_path_distance_px(from_pos: Vector2, to_pos: Vector2, smooth: bool = false) -> float:
	## Tính khoảng cách đường đi ngắn nhất (BFS) giữa hai điểm trên bản đồ.
	if not _path_grid_ready:
		return from_pos.distance_to(to_pos)
	return _path_grid.get_path_distance_px(from_pos, to_pos, smooth)

func get_next_path_direction(from_pos: Vector2, to_pos: Vector2) -> Vector2:
	## Lấy hướng di chuyển tiếp theo theo lưới đường đi BFS từ điểm xuất phát tới đích.
	if not _path_grid_ready:
		return (to_pos - from_pos).normalized()
	return _path_grid.get_next_path_direction(from_pos, to_pos)

func apply_curriculum_stage(stage: int) -> void:
	## Áp dụng cấu hình độ khó/kịch bản tương ứng với từng nấc huấn luyện (Curriculum Stage).
	if not p1 or stage == _current_curriculum_stage:
		return
	if p1.ai_network_mode or _self_play_mode:
		return
	if not auto_curriculum_enabled and stage < 0:
		return
	_current_curriculum_stage = stage
	match stage:
		0:
			p1.sparring_bot_mode = false
			p1.sparring_bot_shoot_enabled = false
		1:
			p1.sparring_bot_mode = true
			p1.sparring_bot_shoot_enabled = false
		2:
			p1.sparring_bot_mode = true
			p1.sparring_bot_shoot_enabled = true
			p1.sparring_bot_shoot_interval = 1.0
		_:
			p1.sparring_bot_mode = true
			p1.sparring_bot_shoot_enabled = true
			p1.sparring_bot_shoot_interval = 0.7
	print("[Level] Auto-Curriculum chuyển sang Stage %d (P1 bot=%s, shoot=%s)" % [
		stage, str(p1.sparring_bot_mode), str(p1.sparring_bot_shoot_enabled)
	])

func _is_rl_training_active() -> bool:
	## Kiểm tra xem trận đấu hiện tại có đang bật chế độ AI Network hay không.
	return (p1 and p1.ai_network_mode) or (p2 and p2.ai_network_mode)

func _is_rl_socket_connected() -> bool:
	## Kiểm tra xem có ít nhất một Player đã kết nối thành công tới Python Server chưa.
	var p1_conn = p1 and p1.ai_network_mode and p1.network_controller and p1.network_controller.is_connected_to_server
	var p2_conn = p2 and p2.ai_network_mode and p2.network_controller and p2.network_controller.is_connected_to_server
	return bool(p1_conn or p2_conn)

func _apply_training_speedup() -> void:
	## Tăng tốc độ mô phỏng (Engine.time_scale) khi chạy huấn luyện RL.
	if enable_training_speedup and _is_rl_training_active() and training_time_scale > 1.0:
		Engine.time_scale = training_time_scale
		Engine.max_physics_steps_per_frame = max(8, int(ceil(training_time_scale * 2.0)))
		print("[Level] Bật tua nhanh train RL: %.1fx (max_physics_steps=%d)" % [Engine.time_scale, Engine.max_physics_steps_per_frame])
	else:
		Engine.time_scale = 1.0
		Engine.max_physics_steps_per_frame = 8

func _on_rl_round_timeout() -> void:
	## Xử lý khi hết thời gian ván đấu RL: gửi tín hiệu hòa và reset ván mới.
	if is_resetting:
		return
	is_resetting = true
	total_rounds_played += 1

	var cfg = RewardProfiles.get_config()
	var base_pen = float(cfg.get("timeout_base_penalty", -3.0))
	var hp_w = float(cfg.get("timeout_hp_diff_weight", 0.0))

	if p1 and p2:
		if p1.ai_network_mode:
			p1.add_reward(base_pen + float(p1.current_health - p2.current_health) * hp_w)
		if p2.ai_network_mode:
			p2.add_reward(base_pen + float(p2.current_health - p1.current_health) * hp_w)

	if p1 and p1.network_controller:
		p1.network_controller.send_terminal_step("timeout")
	if p2 and p2.network_controller:
		p2.network_controller.send_terminal_step("timeout")

	await get_tree().create_timer(0.05).timeout
	reset_round()
	is_resetting = false

func on_player_died(dead_player: Player) -> void:
	## Xử lý khi có Player tử vong: reset ván (nếu đang train RL) hoặc chuyển sang Game Over.
	if is_resetting:
		return
		
	var is_cli_rl = OS.get_cmdline_user_args().size() > 0 or enable_training_speedup or _self_play_mode
	if _is_rl_training_active() and (is_cli_rl or not show_game_over_when_playing):
		# Trong chế độ RL training/eval tự động, thông báo terminal step cho AI và tự động reset ván đấu
		is_resetting = true
		total_rounds_played += 1
		
		# Gửi terminal step kèm kết quả thắng/thua cho các controller đang kết nối
		if p1 and p1.network_controller:
			p1.network_controller.send_terminal_step("loss" if dead_player == p1 else "win")
		if p2 and p2.network_controller:
			p2.network_controller.send_terminal_step("loss" if dead_player == p2 else "win")
			
		await get_tree().create_timer(0.05).timeout
		reset_round()
		is_resetting = false
	else:
		# Chơi đối kháng bình thường (Người vs Người hoặc Người vs AI): Gửi terminal step nếu có AI rồi chuyển sang GameOver
		if p1 and p1.network_controller:
			p1.network_controller.send_terminal_step("loss" if dead_player == p1 else "win")
		if p2 and p2.network_controller:
			p2.network_controller.send_terminal_step("loss" if dead_player == p2 else "win")
			
		if dead_player.player_id == 1:
			GameManager.winner_name = "Player 2"
		else:
			GameManager.winner_name = "Player 1"
		get_tree().change_scene_to_file("res://Scenes/game_over.tscn")

func reset_round() -> void:
	## Đặt lại vị trí, máu, đạn của hai Player, xóa đạn cũ và bắt đầu ván mới.
	current_round_time = 0.0

	# Xóa toàn bộ đạn còn tồn tại trên bản đồ
	get_tree().call_group("bullets", "queue_free")

	var spawns = _resolve_round_spawns()
	var p1_pos: Vector2 = spawns[0]
	var p1_rot: float = spawns[1]
	var p2_pos: Vector2 = spawns[2]
	var p2_rot: float = spawns[3]

	# Cập nhật timeout động theo khoảng cách đường đi BFS (gọn ~20-28s khớp tầm nhìn gamma PPO, chống câu giờ)
	if (use_dynamic_round_timeout or arena_size.x > 1300.0 or arena_size.y > 740.0) and max_rl_round_time_sec > 0.0:
		var init_path_dist = get_path_distance_px(p1_pos, p2_pos, false)
		_active_round_time_limit = max(20.0, init_path_dist / 95.0 + 13.0)
	else:
		_active_round_time_limit = max_rl_round_time_sec
	
	# Reset Player 1
	if p1:
		p1.global_position = p1_pos
		p1.rotation = p1_rot
		p1.velocity = Vector2.ZERO
		p1.current_health = p1.max_health
		p1.current_ammo = p1.max_ammo
		p1.ammo_regen_timer = 0.0
		p1.survival_time = 0.0
		p1.accumulated_reward = 0.0
		p1.is_dead = false
		p1.reset_invincibility()
		p1.health_changed.emit(p1, p1.current_health, p1.max_health)
		p1.ammo_changed.emit(p1, p1.current_ammo, p1.max_ammo, 0.0)
		if p1.network_controller:
			p1.network_controller.reset_shaping_state()
		
	# Reset Player 2
	if p2:
		p2.global_position = p2_pos
		p2.rotation = p2_rot
		p2.velocity = Vector2.ZERO
		p2.current_health = p2.max_health
		p2.current_ammo = p2.max_ammo
		p2.ammo_regen_timer = 0.0
		p2.survival_time = 0.0
		p2.accumulated_reward = 0.0
		p2.is_dead = false
		p2.reset_invincibility()
		p2.health_changed.emit(p2, p2.current_health, p2.max_health)
		p2.ammo_changed.emit(p2, p2.current_ammo, p2.max_ammo, 0.0)
		if p2.network_controller:
			p2.network_controller.reset_shaping_state()
		
	# Reset đồng hồ trận đấu trên UI
	if ui and "match_time" in ui:
		ui.match_time = 0.0

func _resolve_round_spawns() -> Array:
	## Xác định vị trí và góc xoay xuất phát cho Player 1 và Player 2 ở mỗi ván.
	if not (randomize_spawn_in_rl and _is_rl_training_active() and _path_grid_ready):
		return [p1_spawn_pos, p1_spawn_rot, p2_spawn_pos, p2_spawn_rot]

	var cfg = RewardProfiles.get_config()
	# Nếu dùng profile cột mốc x cố định (V3/V4), không đảo bên trái/phải để giữ đúng ý nghĩa cột mốc
	var allow_side_swap = not cfg.get("use_wall_milestones", false)

	var pos1 = p1_spawn_pos
	var pos2 = p2_spawn_pos

	# Nấc 3: Random spawn tổng quát theo danh sách ô trống _walkable_cells trên mọi kích thước map
	var is_non_default_map = (arena_size.x > 1300.0 or arena_size.y > 740.0)
	if allow_side_swap and (use_general_random_spawn or is_non_default_map) and _path_grid.get_walkable_cell_count() >= 2:
		var pair = _path_grid.sample_spawn_pair(p1_spawn_pos, p2_spawn_pos, 0.30, 220.0, 450.0, 500.0, 1400.0)
		pos1 = pair[0]
		pos2 = pair[1]
		return [pos1, randf_range(-PI, PI), pos2, randf_range(-PI, PI)]

	# 30% số ván spawn vùng giữa map (ít vướng tường) để AI sớm học ngắm bắn & giao tranh
	if randf() < 0.30:
		pos1 = _sample_walkable_in_rect(Rect2(450, 90, 350, 540), p1_spawn_pos)
		pos2 = _sample_walkable_in_rect(Rect2(450, 90, 350, 540), p2_spawn_pos, pos1, 220.0)
	else:
		pos1 = _sample_walkable_in_rect(Rect2(80, 80, 260, 560), p1_spawn_pos)
		pos2 = _sample_walkable_in_rect(Rect2(930, 80, 260, 560), p2_spawn_pos)
		if allow_side_swap and randf() < 0.5:
			var tmp = pos1
			pos1 = pos2
			pos2 = tmp

	var rot1 = randf_range(-PI, PI)
	var rot2 = randf_range(-PI, PI)
	return [pos1, rot1, pos2, rot2]

func _sample_walkable_in_rect(rect: Rect2, fallback: Vector2, avoid_pos: Vector2 = Vector2(-1, -1), min_sep: float = 0.0) -> Vector2:
	## Chọn ngẫu nhiên một vị trí hợp lệ (không kẹt tường) trong vùng chỉ định.
	for _attempt in range(25):
		var cand = Vector2(
			randf_range(rect.position.x, rect.position.x + rect.size.x),
			randf_range(rect.position.y, rect.position.y + rect.size.y)
		)
		if not _path_grid.is_position_walkable(cand):
			continue
		if min_sep > 0.0 and cand.distance_to(avoid_pos) < min_sep:
			continue
		return cand
	return fallback
