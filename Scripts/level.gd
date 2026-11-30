extends Node2D
class_name Level

@onready var p1: Player = $Player1
@onready var p2: Player = $Player2
@onready var ui: CanvasLayer = $UI

var p1_spawn_pos = Vector2(120, 120)
var p1_spawn_rot = 0.785398

var p2_spawn_pos = Vector2(1160, 600)
var p2_spawn_rot = -2.35619

var is_resetting: bool = false
var total_rounds_played: int = 0

func _ready() -> void:
	if p1:
		p1_spawn_pos = p1.global_position
		p1_spawn_rot = p1.rotation
	if p2:
		p2_spawn_pos = p2.global_position
		p2_spawn_rot = p2.rotation

func on_player_died(dead_player: Player) -> void:
	if is_resetting:
		return
		
	# Kiểm tra xem có AI Socket đang chạy chế độ huấn luyện không
	var is_rl_training_active = false
	if (p1 and p1.ai_network_mode) or (p2 and p2.ai_network_mode):
		is_rl_training_active = true
		
	if is_rl_training_active:
		# Trong chế độ RL, thông báo terminal step cho AI và tự động reset ván đấu
		is_resetting = true
		total_rounds_played += 1
		
		# Gửi terminal step cho các controller đang kết nối
		if p1 and p1.network_controller:
			p1.network_controller.send_terminal_step()
		if p2 and p2.network_controller:
			p2.network_controller.send_terminal_step()
			
		await get_tree().create_timer(0.05).timeout
		reset_round()
		is_resetting = false
	else:
		# Chơi đối kháng người bình thường: Chuyển sang màn hình GameOver
		if dead_player.player_id == 1:
			GameManager.winner_name = "Player 2"
		else:
			GameManager.winner_name = "Player 1"
		get_tree().change_scene_to_file("res://Scenes/game_over.tscn")

func reset_round() -> void:
	# Xóa toàn bộ đạn còn tồn tại trên bản đồ
	get_tree().call_group("bullets", "queue_free")
	
	# Reset Player 1
	if p1:
		p1.global_position = p1_spawn_pos
		p1.rotation = p1_spawn_rot
		p1.velocity = Vector2.ZERO
		p1.current_health = p1.max_health
		p1.current_ammo = p1.max_ammo
		p1.ammo_regen_timer = 0.0
		p1.survival_time = 0.0
		p1.accumulated_reward = 0.0
		p1.is_dead = false
		p1.modulate = Color.WHITE
		p1.health_changed.emit(p1, p1.current_health, p1.max_health)
		p1.ammo_changed.emit(p1, p1.current_ammo, p1.max_ammo, 0.0)
		
	# Reset Player 2
	if p2:
		p2.global_position = p2_spawn_pos
		p2.rotation = p2_spawn_rot
		p2.velocity = Vector2.ZERO
		p2.current_health = p2.max_health
		p2.current_ammo = p2.max_ammo
		p2.ammo_regen_timer = 0.0
		p2.survival_time = 0.0
		p2.accumulated_reward = 0.0
		p2.is_dead = false
		p2.modulate = Color.WHITE
		p2.health_changed.emit(p2, p2.current_health, p2.max_health)
		p2.ammo_changed.emit(p2, p2.current_ammo, p2.max_ammo, 0.0)
		
	# Reset đồng hồ trận đấu trên UI
	if ui and "match_time" in ui:
		ui.match_time = 0.0
