extends Node
class_name AINetworkController

signal connected_to_ai()
signal disconnected_from_ai()

@export var enabled: bool = false # Tick chọn để AI qua Socket điều khiển Player này
@export var host: String = "127.0.0.1"
@export var port: int = 11000
@export var send_interval_sec: float = 0.05 # 20 Hz (mỗi 0.05 giây gửi 1 lần)

var player: Player = null
var tcp: StreamPeerTCP = StreamPeerTCP.new()
var is_connected_to_server: bool = false

var send_timer: float = 0.0
var reconnect_timer: float = 0.0
var rx_buffer: String = ""

# Lưu hành động mới nhất nhận được từ Python
var current_action: Dictionary = {"move_x": 0.0, "move_y": 0.0, "shoot": false}

func _ready() -> void:
	if get_parent() is Player:
		player = get_parent() as Player
		
	if enabled:
		connect_to_server()

func connect_to_server() -> void:
	tcp.disconnect_from_host()
	rx_buffer = ""
	is_connected_to_server = false
	var err = tcp.connect_to_host(host, port)
	if err == OK:
		print("[%s] Đang kết nối tới Python AI Server tại %s:%d..." % [player.player_name if player else "AI", host, port])
	else:
		push_warning("[%s] Không thể bắt đầu kết nối tới %s:%d (Lỗi: %d)" % [player.player_name if player else "AI", host, port, err])

func _physics_process(delta: float) -> void:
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

func _send_state_to_python(is_terminal: bool) -> void:
	if not player:
		return
		
	var radar_info = player.radar_sensor.scan(player) if player.radar_sensor else {}
	
	# Thu thập điểm thưởng tích lũy trong tick này
	var step_reward: float = player.get_and_reset_reward()
	if not is_terminal:
		step_reward -= 0.005 # Small time penalty để khuyến khích AI chủ động tấn công
		
	var packet = {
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
		"done": is_terminal
	}
	
	# Gói tin kết thúc bằng \n
	var json_line = JSON.stringify(packet) + "\n"
	tcp.put_data(json_line.to_utf8_buffer())

func send_terminal_step() -> void:
	if is_connected_to_server and player:
		_send_state_to_python(true)

func _receive_actions_from_python() -> void:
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
			if current_action.get("shoot", false):
				player.shoot()

func _apply_ai_action(delta: float) -> void:
	var move_x = float(current_action.get("move_x", 0.0))
	var move_y = float(current_action.get("move_y", 0.0))
	var dir = Vector2(move_x, move_y)
	
	player._apply_movement(dir, delta)
