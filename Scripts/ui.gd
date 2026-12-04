extends CanvasLayer

@export var hide_empty_icons: bool = true

@onready var p1_hearts_container: HBoxContainer = $MarginContainer/HBoxContainer/P1Container/P1Hearts
@onready var p1_ammo_container: HBoxContainer = $MarginContainer/HBoxContainer/P1Container/P1Ammo

@onready var p2_hearts_container: HBoxContainer = $MarginContainer/HBoxContainer/P2Container/P2Hearts
@onready var p2_ammo_container: HBoxContainer = $MarginContainer/HBoxContainer/P2Container/P2Ammo

@onready var time_label: Label = $MarginContainer/HBoxContainer/TimeLabel

var p1: Player = null
var p2: Player = null
var match_time: float = 0.0

func _ready() -> void:
	## Tìm và liên kết các Player vào giao diện HUD khi khởi tạo.
	_find_and_bind_players()

func _process(delta: float) -> void:
	## Cập nhật đồng hồ trận đấu và đảm bảo đã liên kết đủ cả 2 Player.
	match_time += delta
	if time_label:
		time_label.text = GameManager.format_time(match_time)
		
	if p1 == null or p2 == null:
		_find_and_bind_players()

func _find_and_bind_players() -> void:
	## Tìm các node trong nhóm players để kết nối tín hiệu máu và đạn.
	var players = get_tree().get_nodes_in_group("players")
	for p in players:
		if p is Player:
			if p.player_id == 1 and p1 == null:
				p1 = p
				p1.health_changed.connect(_on_health_changed)
				p1.ammo_changed.connect(_on_ammo_changed)
				_update_p1_health(p1.current_health)
				_update_p1_ammo(p1.current_ammo)
			elif p.player_id == 2 and p2 == null:
				p2 = p
				p2.health_changed.connect(_on_health_changed)
				p2.ammo_changed.connect(_on_ammo_changed)
				_update_p2_health(p2.current_health)
				_update_p2_ammo(p2.current_ammo)

func _on_health_changed(p: Player, current: int, _max_hp: int) -> void:
	## Cập nhật hiển thị máu trên HUD khi có Player thay đổi máu.
	if p.player_id == 1:
		_update_p1_health(current)
	else:
		_update_p2_health(current)

func _on_ammo_changed(p: Player, current: int, _max_bullets: int, _progress: float) -> void:
	## Cập nhật hiển thị đạn trên HUD khi có Player thay đổi số đạn.
	if p.player_id == 1:
		_update_p1_ammo(current)
	else:
		_update_p2_ammo(current)

func _update_p1_health(current: int) -> void:
	## Cập nhật số lượng icon trái tim của Player 1.
	if not p1_hearts_container:
		return
	var hearts = p1_hearts_container.get_children()
	for i in range(hearts.size()):
		_update_icon_visibility(hearts[i], i < current)

func _update_p1_ammo(current: int) -> void:
	## Cập nhật số lượng icon đạn của Player 1.
	if not p1_ammo_container:
		return
	var ammo_icons = p1_ammo_container.get_children()
	for i in range(ammo_icons.size()):
		_update_icon_visibility(ammo_icons[i], i < current)

func _update_p2_health(current: int) -> void:
	## Cập nhật số lượng icon trái tim của Player 2.
	if not p2_hearts_container:
		return
	var hearts = p2_hearts_container.get_children()
	for i in range(hearts.size()):
		_update_icon_visibility(hearts[i], i < current)

func _update_p2_ammo(current: int) -> void:
	## Cập nhật số lượng icon đạn của Player 2.
	if not p2_ammo_container:
		return
	var ammo_icons = p2_ammo_container.get_children()
	for i in range(ammo_icons.size()):
		_update_icon_visibility(ammo_icons[i], i < current)

func _update_icon_visibility(node: Control, is_active: bool) -> void:
	## Ẩn/hiện hoặc làm mờ icon tùy theo trạng thái hoạt động.
	if hide_empty_icons:
		node.visible = is_active
	else:
		node.visible = true
		node.modulate = Color(1, 1, 1, 1.0) if is_active else Color(1, 1, 1, 0.2)
