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

@onready var hit_area: Area2D = $HitArea
@onready var visual: Node2D = $Visual

func _ready() -> void:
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
	time_alive += delta
	if time_alive >= max_lifetime:
		queue_free()
		return

	var collision = move_and_collide(velocity * delta)
	if collision:
		var collider = collision.get_collider()
		
		# If colliding with a player
		if collider and collider.has_method("take_damage"):
			if collider == shooter and bounces == 0:
				pass # Ignore shooter before first bounce
			else:
				if shooter and shooter.has_method("add_reward"):
					if collider != shooter:
						shooter.add_reward(4.0)
					else:
						shooter.add_reward(-3.0)
				collider.take_damage(1)
				queue_free()
				return
		
		# Otherwise it bounced off a wall
		var normal = collision.get_normal()
		velocity = velocity.bounce(normal).normalized() * speed
		global_position += normal * 2.0
		bounces += 1
		
		if shooter and shooter.has_method("add_reward"):
			shooter.add_reward(0.02)
		
		# After first bounce, bullet can now damage its own shooter
		if shooter and shooter is CollisionObject2D:
			remove_collision_exception_with(shooter)
		
		if bounces >= max_bounces:
			queue_free()
			return

func _on_hit_area_body_entered(body: Node2D) -> void:
	if body and body.has_method("take_damage"):
		if body == shooter and bounces == 0:
			return # Ignore shooter before first bounce
		if shooter and shooter.has_method("add_reward"):
			if body != shooter:
				shooter.add_reward(4.0)
			else:
				shooter.add_reward(-3.0)
		body.take_damage(1)
		queue_free()
