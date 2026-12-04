extends Node2D

@export var color: Color = Color(0.9, 0.2, 0.2, 1.0)

func set_color(new_color: Color) -> void:
	## Cập nhật màu sắc của viên đạn và vẽ lại.
	color = new_color
	queue_redraw()

func _draw() -> void:
	## Vẽ hình tròn đại diện cho viên đạn.
	draw_circle(Vector2.ZERO, 6.0, color)
