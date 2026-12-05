extends CharacterBody2D

@export var speed: float = 400.0
@export var max_lifetime: float = 7.0
@export var max_bounces: int = 6
@export var bullet_color: Color = Color(0.9, 0.2, 0.2):
	set(val):
		bullet_color = val
		if visual and visual.has_method("set_color"):
			visual.set_color(bullet_color)

var direction: Vector2 = Vector2.RIGHT
var bounces: int = 0
var time_alive: float = 0.0
var shooter: Node2D = null
var _has_hit: bool = false

@onready var hit_area: Area2D = $HitArea
@onready var visual: Node2D = $Visual

func _ready() -> void:
	## Thiết lập mặt nạ va chạm, vận tốc ban đầu và kết nối vùng phát hiện trúng đạn.
	# Layer 1: Player, Layer 2: Wall and Border
	set_collision_mask_value(1, true)
	set_collision_mask_value(2, true)
	velocity = direction.normalized() * speed
	
	if visual and visual.has_method("set_color"):
		visual.set_color(bullet_color)
	
	# Prevent bullet from colliding with its own shooter immediately on launch
	if shooter and shooter is CollisionObject2D:
		add_collision_exception_with(shooter)
		
	if hit_area:
		hit_area.monitoring = true
		hit_area.body_entered.connect(_on_hit_area_body_entered)

func _physics_process(delta: float) -> void:
	## Cập nhật vị trí đạn, xử lý nảy tường và hủy đạn khi hết thời gian hoặc hết số lần nảy.
	if _has_hit:
		return

	time_alive += delta
	if time_alive >= max_lifetime:
		queue_free()
		return

	var collision = move_and_collide(velocity * delta)
	if collision:
		var collider = collision.get_collider()
		var cfg = RewardProfiles.get_config()
		
		# If colliding with a player
		if collider and collider.has_method("take_damage"):
			if collider == shooter and bounces == 0:
				pass # Ignore shooter before first bounce
			else:
				_handle_player_hit(collider, cfg)
				return
		
		# Otherwise it bounced off a wall
		var normal = collision.get_normal()
		velocity = velocity.bounce(normal).normalized() * speed
		global_position += normal * 2.0
		bounces += 1
		
		if cfg.wall_bounce != 0.0 and shooter and shooter.has_method("add_reward"):
			shooter.add_reward(cfg.wall_bounce)
		
		# After first bounce, bullet can now damage its own shooter
		if shooter and shooter is CollisionObject2D:
			remove_collision_exception_with(shooter)
		
		if bounces >= max_bounces:
			queue_free()
			return

func _on_hit_area_body_entered(body: Node2D) -> void:
	## Xử lý khi vùng HitArea của đạn chạm vào một Player.
	if _has_hit:
		return
	if body and body.has_method("take_damage"):
		if body == shooter and bounces == 0:
			return # Ignore shooter before first bounce
		_handle_player_hit(body, RewardProfiles.get_config())

func _handle_player_hit(target: Node2D, cfg: Dictionary) -> void:
	## Trừ máu mục tiêu, cộng/trừ điểm thưởng RL cho người bắn và hủy viên đạn.
	_has_hit = true
	var target_vulnerable: bool = not bool(target.get("is_dead")) and not bool(target.get("is_invincible"))
	if target_vulnerable and shooter and shooter.has_method("add_reward"):
		if target != shooter:
			if bounces >= 1:
				shooter.add_reward(float(cfg.get("ricochet_hit_bonus", cfg.hit_enemy)))
			else:
				shooter.add_reward(float(cfg.hit_enemy))
		elif cfg.self_hit_extra_penalty != 0.0:
			shooter.add_reward(float(cfg.self_hit_extra_penalty))
	target.take_damage(1)
	queue_free()
