class_name PathDistanceGrid

const CELL_SIZE: float = 40.0
const GRID_W: int = 32 # 1280 / 40
const GRID_H: int = 18 # 720 / 40
const INF_DIST: float = 1e9

var _blocked: PackedByteArray = PackedByteArray()
var _cached_target_idx: int = -1
var _dist_field: PackedFloat32Array = PackedFloat32Array()
var _is_built: bool = false

func build_from_world(space_state: PhysicsDirectSpaceState2D, agent_radius: float = 18.0) -> void:
	_blocked.resize(GRID_W * GRID_H)
	_dist_field.resize(GRID_W * GRID_H)
	_cached_target_idx = -1

	var shape = CircleShape2D.new()
	shape.radius = agent_radius
	var query = PhysicsShapeQueryParameters2D.new()
	query.shape = shape
	query.collision_mask = 2 # Layer 2: Wall and Border
	query.collide_with_areas = false
	query.collide_with_bodies = true

	for gy in range(GRID_H):
		for gx in range(GRID_W):
			var center = _cell_to_world(gx, gy)
			query.transform = Transform2D(0.0, center)
			var hits = space_state.intersect_shape(query, 1)
			_blocked[gy * GRID_W + gx] = 1 if not hits.is_empty() else 0

	_is_built = true

func is_position_walkable(pos: Vector2) -> bool:
	if not _is_built:
		return true
	var cell = _world_to_cell(pos)
	return _blocked[cell.y * GRID_W + cell.x] == 0

func get_path_distance_px(from_pos: Vector2, to_pos: Vector2, smooth: bool = false) -> float:
	if not _is_built:
		return from_pos.distance_to(to_pos)

	var target_cell = _find_nearest_free_cell(_world_to_cell(to_pos))
	var start_cell = _find_nearest_free_cell(_world_to_cell(from_pos))
	if target_cell.x < 0 or start_cell.x < 0:
		return from_pos.distance_to(to_pos)

	var target_idx = target_cell.y * GRID_W + target_cell.x
	if target_idx != _cached_target_idx:
		_recompute_field(target_cell)
		_cached_target_idx = target_idx

	var start_idx = start_cell.y * GRID_W + start_cell.x
	var d = _dist_field[start_idx]
	if d >= INF_DIST * 0.5:
		return from_pos.distance_to(to_pos)

	# Nếu đang ở cùng 1 ô, trả về khoảng cách mượt theo pixel
	if start_idx == target_idx:
		return from_pos.distance_to(to_pos)

	# Chế độ làm mượt (SHAPED_V6): cộng khoảng cách thực từ xe tới tâm ô kế tiếp gần đích nhất
	# giúp tín hiệu Δdist liên tục theo từng frame thay vì nhảy bậc mỗi 40px
	if smooth:
		var best_dist: float = d
		var best_cell: Vector2i = start_cell
		var dirs = [
			Vector2i(1, 0), Vector2i(-1, 0), Vector2i(0, 1), Vector2i(0, -1),
			Vector2i(1, 1), Vector2i(1, -1), Vector2i(-1, 1), Vector2i(-1, -1)
		]
		for k in range(8):
			var nx = start_cell.x + dirs[k].x
			var ny = start_cell.y + dirs[k].y
			if nx < 0 or nx >= GRID_W or ny < 0 or ny >= GRID_H:
				continue
			var n_idx = ny * GRID_W + nx
			if _blocked[n_idx] != 0:
				continue
			if k >= 4:
				if _blocked[start_cell.y * GRID_W + nx] != 0 or _blocked[ny * GRID_W + start_cell.x] != 0:
					continue
			if _dist_field[n_idx] < best_dist:
				best_dist = _dist_field[n_idx]
				best_cell = Vector2i(nx, ny)
		if best_cell != start_cell:
			return best_dist + from_pos.distance_to(_cell_to_world(best_cell.x, best_cell.y))

	return d

func _recompute_field(target_cell: Vector2i) -> void:
	for i in range(GRID_W * GRID_H):
		_dist_field[i] = INF_DIST

	var target_idx = target_cell.y * GRID_W + target_cell.x
	_dist_field[target_idx] = 0.0

	var queue: Array[Vector2i] = [target_cell]
	var head: int = 0

	# 8 hướng di chuyển (4 hướng chính + 4 hướng chéo)
	var dirs = [
		Vector2i(1, 0), Vector2i(-1, 0), Vector2i(0, 1), Vector2i(0, -1),
		Vector2i(1, 1), Vector2i(1, -1), Vector2i(-1, 1), Vector2i(-1, -1)
	]
	var costs = [
		CELL_SIZE, CELL_SIZE, CELL_SIZE, CELL_SIZE,
		CELL_SIZE * 1.4142135, CELL_SIZE * 1.4142135, CELL_SIZE * 1.4142135, CELL_SIZE * 1.4142135
	]

	while head < queue.size():
		var cur = queue[head]
		head += 1
		var cur_idx = cur.y * GRID_W + cur.x
		var cur_dist = _dist_field[cur_idx]

		for k in range(8):
			var nx = cur.x + dirs[k].x
			var ny = cur.y + dirs[k].y
			if nx < 0 or nx >= GRID_W or ny < 0 or ny >= GRID_H:
				continue
			var n_idx = ny * GRID_W + nx
			if _blocked[n_idx] != 0:
				continue
			# Chặn cắt góc tường khi đi chéo
			if k >= 4:
				if _blocked[cur.y * GRID_W + nx] != 0 or _blocked[ny * GRID_W + cur.x] != 0:
					continue
			var cand = cur_dist + costs[k]
			if cand + 1e-3 < _dist_field[n_idx]:
				_dist_field[n_idx] = cand
				queue.append(Vector2i(nx, ny))

func _world_to_cell(pos: Vector2) -> Vector2i:
	var gx = clampi(int(floor(pos.x / CELL_SIZE)), 0, GRID_W - 1)
	var gy = clampi(int(floor(pos.y / CELL_SIZE)), 0, GRID_H - 1)
	return Vector2i(gx, gy)

func _cell_to_world(gx: int, gy: int) -> Vector2:
	return Vector2((float(gx) + 0.5) * CELL_SIZE, (float(gy) + 0.5) * CELL_SIZE)

func _find_nearest_free_cell(cell: Vector2i) -> Vector2i:
	if _blocked[cell.y * GRID_W + cell.x] == 0:
		return cell
	for radius in range(1, 5):
		for dy in range(-radius, radius + 1):
			for dx in range(-radius, radius + 1):
				var nx = cell.x + dx
				var ny = cell.y + dy
				if nx >= 0 and nx < GRID_W and ny >= 0 and ny < GRID_H:
					if _blocked[ny * GRID_W + nx] == 0:
						return Vector2i(nx, ny)
	return Vector2i(-1, -1)
