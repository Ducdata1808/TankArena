extends Node
class_name AINetworkController

signal connected_to_ai()
signal disconnected_from_ai()

@export var enabled: bool = false # Tick chọn để AI qua Socket điều khiển Player này
@export var host: String = "127.0.0.1"
@export var port: int = 11000
@export var send_interval_sec: float = 0.08 # ~12.5 Hz (xoay ~20°/nhịp mượt mà, đi đủ 17.6px/bước & giữ tầm nhìn gamma tốt)
@export var min_wall_shoot_distance: float = 85.0 # Khoảng cách tối thiểu từ đầu nòng tới tường để cho phép AI bắn
@export var back_reflection_max_dist: float = 190.0 # Chỉ chặn dội ngược vuông góc khi tường thực sự gần (<190px), không chặn trong hành lang dài
@export var block_back_reflection_cos: float = -0.82 # Chặn bắn nếu đạn dội ngược trùng đường bắn ở tầm gần
@export var self_ricochet_danger_radius: float = 48.0 # Bán kính nguy hiểm quanh thân xe khi kiểm tra đạn nảy gần
@export var unsafe_shot_check_max_dist: float = 340.0 # Tầm mô phỏng tối đa (px) cho kiểm tra tự dính đạn nảy (~0.85s bay)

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
var _prev_enemy_dist: float = -1.0
var _prev_rot: float = 0.0
var _has_prev_rot: bool = false
var _prev_aim_error: float = -1.0
var _prev_nav_error: float = -1.0
var _stationary_ticks: int = 0
var _wall_contact_ticks: int = 0
var _prev_move_y: float = 0.0
var _camp_anchor_pos: Vector2 = Vector2.ZERO
var _has_camp_anchor: bool = false
var _camp_anchor_ticks: int = 0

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
	_prev_enemy_dist = -1.0
	_has_prev_rot = false
	_prev_aim_error = -1.0
	_prev_nav_error = -1.0
	_stationary_ticks = 0
	_wall_contact_ticks = 0
	_prev_move_y = 0.0
	_has_camp_anchor = false
	_camp_anchor_ticks = 0
	current_action = {"move_x": 0.0, "move_y": 0.0, "shoot": false}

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
	var touching_wall: bool = _is_touching_wall()
	if touching_wall:
		_wall_contact_ticks += 1
	else:
		_wall_contact_ticks = 0
	var unsticking: bool = false
	if bool(cfg.get("reverse_exempt_when_stuck", false)):
		if bool(cfg.get("reverse_exempt_only_when_stationary", false)):
			unsticking = _stationary_ticks >= 2 or (player.radar_sensor != null and player.radar_sensor.last_corner_enclosed)
		else:
			unsticking = (
				touching_wall
				or _wall_contact_ticks > 0
				or _stationary_ticks >= 2
				or (player.radar_sensor != null and player.radar_sensor.last_corner_enclosed)
			)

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
	# Ở V11 (use_tactical_rings=true): hệ thống 3 vòng tròn đồng tâm (Nguy hiểm / An toàn / Giữ vị trí).
	var enemy_has_los: bool = false
	var checked_los: bool = false
	var use_rings: bool = bool(cfg.get("use_tactical_rings", false))
	var current_ring: int = -1
	var cur_aim_error: float = -1.0
	var cur_nav_error: float = -1.0

	if enemy:
		var need_los_early: bool = use_rings or bool(cfg.get("approach_only_without_los", false)) or float(cfg.get("optimal_range_los_reward", 0.0)) != 0.0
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

		if use_rings:
			current_ring = _get_tactical_ring(min_dist, dist_for_shaping, enemy_has_los, cfg)
			# Với 3 vòng tròn: kéo về tầm bằng BFS khi khuất tường, ngoài Vòng 3, hoặc lùi quá ngưỡng approach_pull_dist_px
			var pull_dist = float(cfg.get("approach_pull_dist_px", float(cfg.get("ring3_outer_max_px", 720.0))))
			allow_approach = (not enemy_has_los) or (current_ring == 4) or (min_dist > pull_dist)

		if allow_approach and _prev_effective_dist >= 0.0:
			shaping += (_prev_effective_dist - effective_dist) * float(cfg.approach_reward_per_px)
		_prev_effective_dist = effective_dist

		# Thưởng dẫn hướng nhẹ khi khuất tường và xe đang chạy số Tiến đúng hướng la bàn BFS (V12+)
		var nav_head_rew = float(cfg.get("nav_heading_reward", 0.0))
		var need_nav_dir: bool = (not enemy_has_los) and (nav_head_rew != 0.0 or bool(cfg.get("pivot_turn_allow_nav", false)))
		if need_nav_dir:
			var level_nav = get_tree().current_scene
			var nav_d = (enemy.global_position - player.global_position).normalized()
			if level_nav and level_nav.has_method("get_next_path_direction"):
				nav_d = level_nav.get_next_path_direction(player.global_position, enemy.global_position)
			cur_nav_error = abs(angle_difference(player.rotation, nav_d.angle()))
			if nav_head_rew != 0.0 and float(current_action.get("move_y", 0.0)) < -0.1 and cos(cur_nav_error) >= 0.70:
				shaping += nav_head_rew

		# Phạt nhẹ đi lùi vô cớ khi khuất tường hoặc địch còn xa (> reverse_allowed_max_px) và không né đạn sát (V12+)
		var rev_pen = float(cfg.get("unnecessary_reverse_penalty", 0.0))
		if rev_pen != 0.0 and not unsticking and float(current_action.get("move_y", 0.0)) > 0.1:
			var rev_max = float(cfg.get("reverse_allowed_max_px", 260.0))
			if (not enemy_has_los or min_dist > rev_max) and not _has_incoming_danger_bullet(220.0):
				shaping += rev_pen

		if use_rings:
			if current_ring == 1:
				# Vòng 1 (Nguy hiểm): phạt trượt tuyến tính theo độ áp sát + thưởng chủ động lùi ra Vòng 2.
				# QUAN TRỌNG: Nếu xe đang kẹt trong góc chữ L hoặc sát tường sau lưng (< 75px), TẮT thưởng lùi
				# & phạt tiến để xe không tự rúc sâu thêm vào đáy góc mà được phép lách chéo vượt thoát ra ngoài!
				var r1_px = max(1.0, float(cfg.get("ring1_danger_px", 160.0)))
				var danger_ratio = clamp(1.0 - (min_dist / r1_px), 0.0, 1.0)
				shaping += float(cfg.get("ring1_max_penalty", -0.040)) * danger_ratio
				var corner_trapped: bool = (player.radar_sensor != null and player.radar_sensor.last_corner_enclosed) or _is_backed_against_wall(75.0)
				if _prev_enemy_dist >= 0.0 and not corner_trapped:
					var delta_d = min_dist - _prev_enemy_dist
					if delta_d > 0.5:
						shaping += clamp(
							delta_d * float(cfg.get("ring1_retreat_reward_per_px", 0.0035)),
							0.0,
							float(cfg.get("ring1_retreat_reward_cap", 0.045))
						)
					elif delta_d < -0.5:
						shaping += float(cfg.get("ring1_advance_penalty", -0.015))
			elif current_ring == 2 and enemy_has_los:
				# Vòng 2 (An toàn tối ưu): thưởng giữ cự ly giao tranh chuẩn (nếu có) & thưởng di chuyển chủ động khi giao tranh (V13+)
				shaping += float(cfg.get("ring2_position_reward", 0.014))
				var strafe_rew = float(cfg.get("combat_strafe_reward", 0.0))
				if strafe_rew > 0.0 and player.velocity.length() >= float(cfg.get("combat_strafe_min_speed_px", 90.0)):
					var wall_free_ok: bool = true
					if bool(cfg.get("combat_strafe_requires_wall_free", false)):
						var min_w_ok = player.radar_sensor != null and float(player.radar_sensor.last_min_wall_dist_px) >= float(cfg.get("combat_strafe_min_wall_px", 36.0))
						wall_free_ok = (not touching_wall) and min_w_ok
					var no_rush_px = float(cfg.get("combat_strafe_no_rush_px", 0.0))
					var not_rushing: bool = true
					if no_rush_px > 0.0 and min_dist < no_rush_px and min_dist > 1e-3:
						var to_e_dir = (enemy.global_position - player.global_position) / min_dist
						if player.velocity.dot(to_e_dir) > 75.0:
							not_rushing = false
					if wall_free_ok and not_rushing:
						shaping += strafe_rew
			elif current_ring == 3 and enemy_has_los:
				# Vòng 3 (Giữ vị trí & ép góc): thưởng nhẹ giữ tầm kiểm soát từ xa
				shaping += float(cfg.get("ring3_hold_position_reward", 0.005))
			_prev_enemy_dist = min_dist
		else:
			# 1b. Phạt áp sát quá gần (< too_close_range_px) để dẹp trò bám đuôi xoay vòng (V10)
			var too_close_px = float(cfg.get("too_close_range_px", 0.0))
			if too_close_px > 0.0 and min_dist < too_close_px:
				shaping += float(cfg.get("too_close_penalty", 0.0))

			# 1c. Thưởng nhẹ khi đang có LOS và giữ cự ly giao tranh đẹp [min, max] (V10)
			var opt_rew = float(cfg.get("optimal_range_los_reward", 0.0))
			if opt_rew != 0.0 and enemy_has_los:
				var opt_min = float(cfg.get("optimal_range_min_px", 180.0))
				var opt_max = float(cfg.get("optimal_range_max_px", 420.0))
				if min_dist >= opt_min and min_dist <= opt_max:
					shaping += opt_rew

		# 2. Thưởng nhẹ khi nòng súng ngắm hướng về phía kẻ địch (V6+: chỉ thưởng khi đang có LOS; V14+: dùng phễu góc trúng thật)
		var angle_to_enemy = (enemy.global_position - player.global_position).angle()
		cur_aim_error = abs(angle_difference(player.rotation, angle_to_enemy))
		var aim_thresh = _hit_cone_rad(min_dist, cfg) if bool(cfg.get("aim_reward_uses_hit_cone", false)) else float(cfg.aim_angle_threshold_rad)
		if cur_aim_error <= aim_thresh:
			var allow_aim = true
			if cfg.get("aim_requires_los", false):
				if not checked_los:
					enemy_has_los = _has_line_of_sight(enemy)
					checked_los = true
				allow_aim = enemy_has_los
			if allow_aim:
				shaping += float(cfg.aim_reward)
		else:
			var aim_imp_rew = float(cfg.get("aim_improve_reward", 0.0))
			if aim_imp_rew != 0.0 and enemy_has_los and (current_ring == 2 or current_ring == 3) and _prev_aim_error >= 0.0 and cur_aim_error < (_prev_aim_error - 0.02):
				shaping += aim_imp_rew
	else:
		_prev_enemy_dist = -1.0

	# 3. Phạt nhẹ khi đứng yên / kẹt tường (ở V11/V12: miễn phạt khi xoay tại chỗ ngắm địch ở Vòng 2/3,
	#    nhưng phạt mạnh thêm nếu đứng im khi bị đạn lao vào hoặc địch đã áp sát Vòng 1)
	if _has_prev_pos:
		var moved_dist = player.global_position.distance_to(_prev_pos)
		if moved_dist < float(cfg.stuck_move_threshold_px):
			_stationary_ticks += 1
			var under_fire = _has_incoming_danger_bullet(float(cfg.get("pivot_danger_bullet_px", 220.0)))
			var exempt_pivot_turn: bool = false
			if use_rings and _has_prev_rot:
				var rot_delta = abs(angle_difference(player.rotation, _prev_rot))
				var min_rot = float(cfg.get("pivot_turn_min_rad", 0.05))
				var max_ticks = int(cfg.get("pivot_turn_max_stationary_ticks", 12))
				var allow_los_pivot = (current_ring == 2 or current_ring == 3) and cur_aim_error >= 0.0 and _prev_aim_error >= 0.0 and cur_aim_error < (_prev_aim_error - 0.02)
				var allow_nav_pivot = bool(cfg.get("pivot_turn_allow_nav", false)) and (not enemy_has_los) and cur_nav_error >= 0.0 and _prev_nav_error >= 0.0 and cur_nav_error < (_prev_nav_error - 0.02)
				if rot_delta >= min_rot and (allow_los_pivot or allow_nav_pivot) and _stationary_ticks <= max_ticks and not under_fire:
					exempt_pivot_turn = true
			if not exempt_pivot_turn:
				shaping += float(cfg.stuck_penalty)
				var los_stat_pen = float(cfg.get("los_stationary_penalty", 0.0))
				if los_stat_pen != 0.0 and enemy_has_los and _stationary_ticks > int(cfg.get("los_stationary_grace_ticks", 2)):
					shaping += los_stat_pen
				var stuck_prog_pen = float(cfg.get("stuck_progressive_penalty", 0.0))
				var stuck_prog_after = int(cfg.get("stuck_progressive_after_ticks", 3))
				if stuck_prog_pen != 0.0 and _stationary_ticks > stuck_prog_after:
					var stuck_prog_cap = float(cfg.get("stuck_progressive_cap", -0.030))
					shaping += max(stuck_prog_cap, stuck_prog_pen * float(_stationary_ticks - stuck_prog_after))
			if under_fire:
				shaping += float(cfg.get("stationary_under_fire_penalty", 0.0))
			if use_rings and current_ring == 1:
				shaping += float(cfg.get("ring1_stationary_penalty", 0.0))
		else:
			_stationary_ticks = 0
	_prev_pos = player.global_position
	_has_prev_pos = true
	_prev_rot = player.rotation
	_has_prev_rot = true
	_prev_aim_error = cur_aim_error
	_prev_nav_error = cur_nav_error

	# 3b. Phạt cố thủ 1 vùng (Anti-Camp Anchor - V13+): nếu loanh quanh trong bán kính nhỏ quá lâu -> ép di chuyển tấn công
	var camp_r = float(cfg.get("camp_anchor_radius_px", 0.0))
	var camp_pen = float(cfg.get("camp_anchor_penalty", 0.0))
	if camp_r > 0.0 and camp_pen != 0.0:
		if not _has_camp_anchor or player.global_position.distance_to(_camp_anchor_pos) > camp_r:
			_camp_anchor_pos = player.global_position
			_has_camp_anchor = true
			_camp_anchor_ticks = 0
		else:
			_camp_anchor_ticks += 1
			if _camp_anchor_ticks > int(cfg.get("camp_anchor_max_ticks", 22)):
				shaping += camp_pen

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

	# 6. Phạt mỗi bước đang ủi sát vào tường (V3+) & vùng đệm cận tường / góc chết / đảo số (V12+)
	var wall_pen = float(cfg.get("wall_collision_penalty", 0.0))
	if wall_pen != 0.0 and touching_wall:
		shaping += wall_pen
	var wall_prog_pen = float(cfg.get("wall_contact_progressive_penalty", 0.0))
	var wall_grace = int(cfg.get("wall_contact_grace_ticks", 2))
	if wall_prog_pen != 0.0 and _wall_contact_ticks > wall_grace:
		var wall_prog_cap = float(cfg.get("wall_contact_penalty_cap", -0.040))
		shaping += max(wall_prog_cap, wall_prog_pen * float(_wall_contact_ticks - wall_grace))

	var wall_prox_px = float(cfg.get("wall_proximity_px", 0.0))
	var wall_prox_pen = float(cfg.get("wall_proximity_penalty", 0.0))
	if wall_prox_px > 0.0 and wall_prox_pen != 0.0 and player.radar_sensor:
		var min_w = float(player.radar_sensor.last_min_wall_dist_px)
		if min_w < wall_prox_px:
			var prox_ratio = clamp((wall_prox_px - min_w) / max(1.0, wall_prox_px - 25.0), 0.0, 1.0)
			shaping += wall_prox_pen * prox_ratio

	var corner_margin = float(cfg.get("corner_camp_margin_px", 0.0))
	var corner_pen = float(cfg.get("corner_camp_penalty", 0.0))
	if corner_pen != 0.0:
		var in_outer_corner: bool = false
		if corner_margin > 0.0:
			var arena_sz = player.radar_sensor.arena_size if player.radar_sensor else Vector2(1280.0, 720.0)
			var near_x = player.global_position.x < corner_margin or player.global_position.x > (arena_sz.x - corner_margin)
			var near_y = player.global_position.y < corner_margin or player.global_position.y > (arena_sz.y - corner_margin)
			in_outer_corner = near_x and near_y
		var in_any_l_corner: bool = player.radar_sensor != null and player.radar_sensor.last_corner_enclosed
		if in_outer_corner or in_any_l_corner:
			shaping += corner_pen

	var flip_pen = float(cfg.get("throttle_flip_penalty", 0.0))
	var cur_move_y = float(current_action.get("move_y", 0.0))
	if flip_pen != 0.0 and (_prev_move_y * cur_move_y) < -0.25:
		shaping += flip_pen
	if abs(cur_move_y) > 0.1:
		_prev_move_y = cur_move_y

	# 7. Thưởng khi né được đạn ĐỊCH đang bay gần (bỏ qua đạn mình mới bắn bounces == 0):
	# - V15+ (use_geometric_bullet_evasion=true): thưởng trực tiếp mỗi nhịp xe xoay/lùi/tiến tách ngang
	#   thoát khỏi hành lang tia đạn sắp tới (d_perp < evade_corridor_px), và chỉ thưởng dodge_bonus khi xe thực sự di chuyển.
	var dodge_bonus = float(cfg.get("dodge_bullet_reward", 0.0))
	var use_geom_evade: bool = bool(cfg.get("use_geometric_bullet_evasion", false))
	if dodge_bonus > 0.0 or use_geom_evade:
		var min_b_dist: float = INF
		var best_evade_ratio: float = 0.0
		var evade_detect_px = float(cfg.get("evade_detect_radius_px", 280.0))
		var evade_corridor_px = float(cfg.get("evade_corridor_px", 62.0))
		for b in get_tree().get_nodes_in_group("bullets"):
			if b is Node2D and is_instance_valid(b):
				if "shooter" in b and "bounces" in b:
					if b.shooter == player and int(b.bounces) == 0:
						continue
				var to_tank: Vector2 = player.global_position - b.global_position
				var bd: float = to_tank.length()
				if bd < min_b_dist:
					min_b_dist = bd
				if use_geom_evade and bd > 1e-3 and bd < evade_detect_px and "velocity" in b:
					var b_vel: Vector2 = b.velocity
					var b_spd: float = b_vel.length()
					if b_spd > 1.0:
						var b_dir: Vector2 = b_vel / b_spd
						var along: float = to_tank.dot(b_dir)
						if along > 0.0:
							var perp_vec: Vector2 = to_tank - b_dir * along
							var d_perp: float = perp_vec.length()
							if d_perp < evade_corridor_px:
								var v_lat_escape: float = 0.0
								if d_perp > 2.0:
									v_lat_escape = player.velocity.dot(perp_vec / d_perp)
								else:
									v_lat_escape = abs(player.velocity.cross(b_dir))
								var v_back_escape: float = max(0.0, player.velocity.dot(b_dir)) * 0.35
								var total_evade_v: float = v_lat_escape + (v_back_escape if v_lat_escape > 15.0 else 0.0)
								var ratio: float = clamp((total_evade_v - 35.0) / 150.0, 0.0, 1.0)
								if ratio > best_evade_ratio:
									best_evade_ratio = ratio
		if use_geom_evade and best_evade_ratio > 0.0:
			shaping += float(cfg.get("evade_step_reward", 0.035)) * best_evade_ratio
		if dodge_bonus > 0.0:
			if min_b_dist < 220.0:
				var moving_ok: bool = (not use_geom_evade) or (player.velocity.length() >= 55.0)
				if moving_ok and _prev_bullet_dist > 0.0 and min_b_dist > _prev_bullet_dist + 4.0:
					shaping += dodge_bonus
				_prev_bullet_dist = min_b_dist
			else:
				_prev_bullet_dist = -1.0

	return shaping

func _hit_cone_rad(dist_px: float, cfg: Dictionary) -> float:
	## Tính nửa góc phễu trúng đạn thực tế theo khoảng cách: arcsin(aim_hit_radius_px / dist_px).
	var hit_r = float(cfg.get("aim_hit_radius_px", 28.0))
	var min_rad = float(cfg.get("aim_hit_cone_min_rad", 0.06))
	var max_rad = float(cfg.get("ring2_aim_angle_rad", 0.32))
	return clamp(asin(min(1.0, hit_r / max(dist_px, 1.0))), min_rad, max_rad)

func _get_tactical_ring(dist_px: float, bfs_dist_px: float, has_los: bool, cfg: Dictionary) -> int:
	## Phân loại mục tiêu theo 3 vòng tròn đồng tâm (SHAPED_V11):
	## 1 = Vòng nguy hiểm (<160px có LOS hoặc BFS <180px), 0 = Vùng đệm (160-180px),
	## 2 = Vòng an toàn bắn (180-420px), 3 = Vòng ngoài giữ vị trí (420-720px), 4 = Ngoài tầm (>720px).
	var r1_px = float(cfg.get("ring1_danger_px", 160.0))
	var r1_no_los_px = float(cfg.get("ring1_no_los_danger_px", r1_px))
	var r1_bfs = float(cfg.get("ring1_bfs_trigger_px", 180.0))
	var r2_min = float(cfg.get("ring2_safe_min_px", 180.0))
	var r2_max = float(cfg.get("ring2_safe_max_px", 420.0))
	var r3_max = float(cfg.get("ring3_outer_max_px", 720.0))

	if (has_los and dist_px < r1_px) or ((not has_los) and dist_px < r1_no_los_px and bfs_dist_px < r1_bfs):
		return 1
	if dist_px < r2_min:
		return 0
	if dist_px <= r2_max:
		return 2
	if dist_px <= r3_max:
		return 3
	return 4

func _is_backed_against_wall(clearance_px: float) -> bool:
	## Kiểm tra xem phía sau lưng xe có vướng tường trong phạm vi clearance_px không.
	if not player or clearance_px <= 0.0:
		return false
	var space_state = player.get_world_2d().direct_space_state
	var back_dir = -Vector2.from_angle(player.rotation)
	var query = PhysicsRayQueryParameters2D.create(
		player.global_position,
		player.global_position + back_dir * clearance_px,
		2,
		[player.get_rid()]
	)
	return not space_state.intersect_ray(query).is_empty()

func _has_incoming_danger_bullet(danger_dist_px: float) -> bool:
	## Kiểm tra xem có viên đạn nguy hiểm nào đang bay áp sát xe không.
	if not player or danger_dist_px <= 0.0:
		return false
	for b in get_tree().get_nodes_in_group("bullets"):
		if b is Node2D and is_instance_valid(b):
			if "shooter" in b and "bounces" in b:
				if b.shooter == player and int(b.bounces) == 0:
					continue
			var delta_b = player.global_position - b.global_position
			var dist_b = delta_b.length()
			if dist_b < danger_dist_px:
				if dist_b < 110.0:
					return true
				if "velocity" in b and dist_b > 1e-4:
					var b_vel: Vector2 = b.velocity
					if b_vel.dot(delta_b / dist_b) > 50.0:
						return true
	return false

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
			if current_action.get("shoot", false) and not player.is_dead and not get_tree().paused:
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

	# 0b. Ưu tiên mở khóa bắn nếu có kẻ địch trong nón ngắm hẹp (<= 12°), có LOS và đứng gần hơn tường trước mặt
	var wall_ahead_q = PhysicsRayQueryParameters2D.create(muzzle_pos, muzzle_pos + shoot_dir * 600.0, 2, [player])
	var wall_ahead_hit = space_state.intersect_ray(wall_ahead_q)
	var wall_ahead_dist = muzzle_pos.distance_to(wall_ahead_hit.position) if not wall_ahead_hit.is_empty() else 600.0
	if wall_ahead_dist >= min_wall_shoot_distance:
		for node in get_tree().get_nodes_in_group("players"):
			if node is Player and node != player and not node.is_dead:
				var d_enemy = center_pos.distance_to(node.global_position)
				var ang_err = abs(angle_difference(player.rotation, (node.global_position - center_pos).angle()))
				if ang_err <= 0.21 and d_enemy < (wall_ahead_dist + 40.0) and _has_line_of_sight(node):
					return false

	var seg_start = muzzle_pos
	var ray_dir = shoot_dir
	var traveled: float = 0.0
	var max_dist: float = max(unsafe_shot_check_max_dist, min_wall_shoot_distance + 60.0)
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

		# Sau lần nảy 1 hoặc 2 trong tầm gần (<= max_dist): kiểm tra tia phản xạ có cắt vào thân xe không
		if bounce_idx >= 1:
			if collider == player:
				return true
			if _dist_point_to_segment(center_pos, seg_start, seg_end) < self_ricochet_danger_radius:
				return true
			var seg_vec = seg_end - seg_start
			var seg_len = seg_vec.length()
			if seg_len > 1e-4:
				var proj_t = clamp((center_pos - seg_start).dot(seg_vec) / (seg_len * seg_len), 0.0, 1.0)
				var t_arrive = clamp((traveled + proj_t * seg_len) / BULLET_SPEED, 0.0, 0.55)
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
			# 2. Chỉ chặn đạn dội ngược vuông góc khi bức tường thực sự gần (< back_reflection_max_dist)
			if hit_dist < back_reflection_max_dist and ray_dir.dot(reflected_dir) <= block_back_reflection_cos:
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

	if enemy and bool(cfg.get("use_tactical_rings", false)):
		var enemy_has_los = _has_line_of_sight(enemy)
		var bfs_dist = min_dist
		var level = get_tree().current_scene
		if level and level.has_method("get_path_distance_px"):
			bfs_dist = level.get_path_distance_px(player.global_position, enemy.global_position, true)
		var ring = _get_tactical_ring(min_dist, bfs_dist, enemy_has_los, cfg)
		var angle_to_enemy = (enemy.global_position - player.global_position).angle()
		var aim_err = abs(angle_difference(player.rotation, angle_to_enemy))
		var use_hit_cone: bool = bool(cfg.get("aim_hit_cone_mode", false))
		var hit_cone: float = _hit_cone_rad(min_dist, cfg) if use_hit_cone else 0.0
		var shot_reward: float = 0.0

		if ring == 1:
			# Vòng 1 (Nguy hiểm): hạn chế bắn bừa; chỉ mở cửa thoát hiểm khi khóa tâm cực chuẩn (<=9°)
			# hoặc lưng đã sát tường không thể lùi thêm.
			var emergency_aim = float(cfg.get("ring1_emergency_aim_rad", 0.16))
			var r1_aim_limit = min(emergency_aim, hit_cone) if use_hit_cone else emergency_aim
			var back_wall_px = float(cfg.get("ring1_back_wall_clearance_px", 55.0))
			var r2_aim = float(cfg.get("ring2_aim_angle_rad", 0.32))
			if enemy_has_los and (aim_err <= r1_aim_limit or (_is_backed_against_wall(back_wall_px) and aim_err <= r2_aim)):
				shot_reward = float(cfg.get("ring1_emergency_shot_reward", 0.06))
			else:
				shot_reward = float(cfg.get("ring1_reckless_shot_penalty", -0.18))
		elif ring == 0 or ring == 2:
			# Vòng 2 (An toàn tối ưu) & vùng đệm: khuyến khích dứt điểm khi có LOS, cho phép bắn nảy tường khi dư đạn
			var r2_aim_max = float(cfg.get("ring2_aim_angle_rad", 0.32))
			if use_hit_cone:
				if enemy_has_los and aim_err <= hit_cone:
					var ratio = aim_err / max(hit_cone, 1e-4)
					shot_reward = float(cfg.get("ring2_aimed_shot_reward", 0.18)) * (1.0 - 0.5 * ratio * ratio)
				elif enemy_has_los and aim_err <= r2_aim_max:
					shot_reward = float(cfg.get("near_miss_shot_penalty", -0.03))
				elif ammo_before_shot >= int(cfg.get("blind_shot_high_ammo_threshold", 3)):
					shot_reward = float(cfg.get("ring2_blind_shot_high_ammo_penalty", -0.04))
				else:
					shot_reward = float(cfg.get("ring2_blind_shot_low_ammo_penalty", -0.15))
			else:
				if enemy_has_los and aim_err <= r2_aim_max:
					shot_reward = float(cfg.get("ring2_aimed_shot_reward", 0.22))
				elif ammo_before_shot >= int(cfg.get("blind_shot_high_ammo_threshold", 3)):
					shot_reward = float(cfg.get("ring2_blind_shot_high_ammo_penalty", -0.04))
				else:
					shot_reward = float(cfg.get("ring2_blind_shot_low_ammo_penalty", -0.15))
		else:
			# Vòng 3 (Giữ vị trí & ép góc) và ngoài Vòng 3: luôn giữ lại ít nhất 2 viên hộ thân (reserve = 3)
			var reserve_ammo = int(cfg.get("ring3_reserve_ammo", 3))
			var r3_aim_max = float(cfg.get("ring3_aim_angle_rad", 0.24))
			if ammo_before_shot < reserve_ammo:
				shot_reward = float(cfg.get("ring3_low_ammo_shot_penalty", -0.16))
			elif use_hit_cone and ring == 3 and enemy_has_los and aim_err <= hit_cone:
				shot_reward = float(cfg.get("ring3_zoning_shot_reward", 0.10))
			elif use_hit_cone and ring == 3 and enemy_has_los and aim_err <= r3_aim_max:
				shot_reward = float(cfg.get("near_miss_shot_penalty", -0.03))
			elif (not use_hit_cone) and ring == 3 and enemy_has_los and aim_err <= r3_aim_max:
				shot_reward = float(cfg.get("ring3_zoning_shot_reward", 0.10))
			elif ammo_before_shot >= int(cfg.get("ring3_ricochet_ammo_threshold", 4)):
				shot_reward = float(cfg.get("ring3_ricochet_shot_penalty", -0.03))
			else:
				shot_reward = float(cfg.get("ring3_low_ammo_shot_penalty", -0.16))

		if shot_reward > 0.0 and cfg.has("stationary_shot_scale"):
			if player.velocity.length() < float(cfg.get("stationary_shot_speed_px", 40.0)):
				shot_reward *= float(cfg.get("stationary_shot_scale", 1.0))
		player.add_reward(shot_reward)
		return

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

	# Hỗ trợ khóa tâm mượt 60Hz (V14+): chống lỗi bước xoay rời rạc 0.36 rad/nhịp vọt lố qua tâm địch
	var cfg = RewardProfiles.get_config()
	if bool(cfg.get("aim_snap_assist", false)) and player.tank_controls and abs(move_x) > 0.0:
		var enemy: Player = null
		var min_dist: float = INF
		for node in get_tree().get_nodes_in_group("players"):
			if node is Player and node != player and not node.is_dead:
				var d = player.global_position.distance_to(node.global_position)
				if d < min_dist:
					min_dist = d
					enemy = node
		var max_snap_dist = float(cfg.get("ring3_outer_max_px", 560.0))
		if enemy and min_dist <= max_snap_dist:
			var angle_to_enemy = (enemy.global_position - player.global_position).angle()
			var err = angle_difference(player.rotation, angle_to_enemy)
			var max_step = player.rotation_speed * delta
			if abs(err) <= max_step and sign(move_x) == sign(err) and _has_line_of_sight(enemy):
				player.rotation = angle_to_enemy
				move_x = 0.0

	var dir = Vector2(move_x, move_y)
	
	player._apply_movement(dir, delta)
