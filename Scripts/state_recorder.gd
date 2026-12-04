extends Node
class_name StateRecorder

signal recording_saved(file_path: String)
signal imitation_finished()

@export var sample_rate_hz: float = 30.0 # 30 samples/sec (approx every 0.033s)
@export var default_save_dir: String = "res://Recordings"

var player: Player = null
var radar: RadarSensor = null

var is_recording: bool = false
var is_replaying: bool = false

var recorded_steps: Array[Dictionary] = []
var sample_timer: float = 0.0
var step_counter: int = 0

# Replay variables
var replay_data: Array = []
var replay_index: int = 0
var replay_timer: float = 0.0

func setup(target_player: Player, radar_sensor: RadarSensor) -> void:
	## Gán tham chiếu Player và RadarSensor cho bộ ghi dữ liệu.
	player = target_player
	radar = radar_sensor

func start_recording() -> void:
	## Bắt đầu phiên ghi nhận dữ liệu trạng thái và hành động mới.
	recorded_steps.clear()
	step_counter = 0
	sample_timer = 0.0
	is_recording = true
	is_replaying = false

func stop_and_save(custom_file_name: String = "") -> String:
	## Dừng ghi và lưu toàn bộ các bước đã thu thập ra file JSON.
	if not is_recording:
		return ""
	is_recording = false
	
	if recorded_steps.is_empty():
		return ""
		
	# Ensure directory exists
	if not DirAccess.dir_exists_absolute(default_save_dir):
		DirAccess.make_dir_recursive_absolute(default_save_dir)
		
	var file_name = custom_file_name
	if file_name == "":
		var p_name = player.player_name.to_lower().replace(" ", "_") if player else "player"
		file_name = "%s_trajectory.json" % p_name
		
	var save_path = default_save_dir.path_join(file_name)
	
	var file = FileAccess.open(save_path, FileAccess.WRITE)
	if file:
		var json_string = JSON.stringify(recorded_steps, "\t")
		file.store_string(json_string)
		file.close()
		recording_saved.emit(save_path)
		return save_path
	else:
		push_error("Failed to save trajectory to: " + save_path)
		return ""

func record_tick(delta: float, input_dir: Vector2, is_shoot_pressed: bool) -> void:
	## Ghi lại một mẫu dữ liệu (trạng thái radar + hành động) theo tần số lấy mẫu.
	if not is_recording or not player:
		return
		
	sample_timer += delta
	var sample_interval = 1.0 / max(1.0, sample_rate_hz)
	
	# Sample at designated frequency (or whenever shoot is triggered so shots are never missed)
	if sample_timer >= sample_interval or is_shoot_pressed:
		sample_timer = 0.0
		step_counter += 1
		
		var radar_info = radar.scan(player) if radar else {}
		
		var step_data = {
			"step": step_counter,
			"timestamp": snapped(player.survival_time, 0.001),
			"state": {
				"health": player.current_health,
				"max_health": player.max_health,
				"ammo": player.current_ammo,
				"max_ammo": player.max_ammo,
				"ammo_cooldown": snapped(player.ammo_regen_timer, 0.01),
				"position": [snapped(player.global_position.x, 0.1), snapped(player.global_position.y, 0.1)],
				"rotation": snapped(player.rotation, 0.001),
				"radar": radar_info
			},
			"action": {
				"move_x": snapped(input_dir.x, 0.01),
				"move_y": snapped(input_dir.y, 0.01),
				"shoot": is_shoot_pressed
			}
		}
		recorded_steps.append(step_data)

# ---- IMITATION / REPLAY MODE ----

func load_imitation_file(file_path: String) -> bool:
	## Nạp file JSON đã lưu để chuẩn bị phát lại trong chế độ Imitation Mode.
	if not FileAccess.file_exists(file_path):
		push_warning("Imitation file not found: " + file_path)
		return false
		
	var file = FileAccess.open(file_path, FileAccess.READ)
	if not file:
		return false
		
	var text = file.get_as_text()
	file.close()
	
	var json = JSON.new()
	var err = json.parse(text)
	if err != OK or not (json.data is Array):
		push_error("Error parsing imitation JSON file: " + file_path)
		return false
		
	replay_data = json.data
	replay_index = 0
	replay_timer = 0.0
	is_replaying = true
	is_recording = false
	
	# Reset player initial position from recording if available
	if player and not replay_data.is_empty():
		var first_step = replay_data[0]
		var first_state = first_step.get("state", {})
		var pos_arr = first_state.get("position", [])
		if pos_arr.size() == 2:
			player.global_position = Vector2(pos_arr[0], pos_arr[1])
		if first_state.has("rotation"):
			player.rotation = first_state["rotation"]
			
	return true

func get_next_imitation_action(delta: float) -> Dictionary:
	## Lấy hành động tiếp theo từ dữ liệu đã nạp theo thời gian thực.
	if not is_replaying or replay_data.is_empty():
		return {"input_dir": Vector2.ZERO, "shoot": false, "active": false}
		
	if replay_index >= replay_data.size():
		is_replaying = false
		imitation_finished.emit()
		return {"input_dir": Vector2.ZERO, "shoot": false, "active": false}
		
	var sample_interval = 1.0 / max(1.0, sample_rate_hz)
	replay_timer += delta
	
	var current_item = replay_data[replay_index]
	var act = current_item.get("action", {})
	var move_vec = Vector2(act.get("move_x", 0.0), act.get("move_y", 0.0))
	var do_shoot = act.get("shoot", false)
	
	if replay_timer >= sample_interval:
		replay_timer -= sample_interval
		replay_index += 1
		
	return {
		"input_dir": move_vec,
		"shoot": do_shoot,
		"active": true
	}
