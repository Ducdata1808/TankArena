extends Control

@onready var title_label: Label = $CenterContainer/VBoxContainer/TitleLabel
@onready var message_label: Label = $CenterContainer/VBoxContainer/MessageLabel
@onready var survival_time_label: Label = $CenterContainer/VBoxContainer/SurvivalTimeLabel
@onready var restart_button: Button = $CenterContainer/VBoxContainer/RestartButton
@onready var quit_button: Button = $CenterContainer/VBoxContainer/QuitButton

func _ready() -> void:
	## Khởi tạo màn hình Game Over, hiển thị người thắng và gắn sự kiện nút bấm.
	var winner = GameManager.winner_name if GameManager.winner_name != "" else "Player 1"
	if title_label:
		title_label.text = "%s WINS!" % winner.to_upper()
		if winner == "Player 1":
			title_label.add_theme_color_override("font_color", Color(0.2, 0.75, 1.0))
		else:
			title_label.add_theme_color_override("font_color", Color(0.95, 0.35, 0.2))
			
	if message_label:
		message_label.text = "Congratulations to %s!" % winner
		
	if survival_time_label:
		survival_time_label.text = "Match Time: %s" % GameManager.format_time(GameManager.final_survival_time)
		
	if restart_button:
		restart_button.pressed.connect(_on_restart_pressed)
		restart_button.grab_focus()
		
	if quit_button:
		quit_button.pressed.connect(_on_quit_pressed)

func _on_restart_pressed() -> void:
	## Chuyển về màn chơi chính để bắt đầu ván mới.
	get_tree().change_scene_to_file("res://Scenes/level.tscn")

func _on_quit_pressed() -> void:
	## Thoát ứng dụng game.
	get_tree().quit()
