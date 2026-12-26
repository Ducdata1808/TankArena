class_name PathDistanceGrid

const CELL_SIZE: float = 40.0
const INF_DIST: float = 1e9

var grid_w: int = 32
var grid_h: int = 18
var arena_size: Vector2 = Vector2(1280.0, 720.0)

var _blocked: PackedByteArray = PackedByteArray()
var _walkable_cells: Array[Vector2i] = []
var _open_spawn_cells: Array[Vector2i] = []
var _cached_target_idx: int = -1
var _dist_field: PackedFloat32Array = PackedFloat32Array()
var _is_built: bool = false

func build_from_world(
	space_state: PhysicsDirectSpaceState2D,
	agent_radius: float = 34.0,
	map_size: Vector2 = Vector2(1280.0, 720.0)
) -> void:
	## Xây dựng lưới chướng ngại vật (grid) từ không gian vật lý 2D của bản đồ.
	if map_size.x > 0.0 and map_size.y > 0.0:
		arena_size = map_size
	grid_w = max(4, int(ceil(arena_size.x / CELL_SIZE)))
	grid_h = max(4, int(ceil(arena_size.y / CELL_SIZE)))

	_blocked.resize(grid_w * grid_h)
	_dist_field.resize(grid_w * grid_h)
	_walkable_cells.clear()
	_open_spawn_cells.clear()
	_cached_target_idx = -1

	var shape = CircleShape2D.new()
	shape.radius = agent_radius
	var query = PhysicsShapeQueryParameters2D.new()
	query.shape = shape
	query.collision_mask = 2 # Layer 2: Wall and Border
	query.collide_with_areas = false
	query.collide_with_bodies = true

	for gy in range(grid_h):
		for gx in range(grid_w):
			var center = _cell_to_world(gx, gy)
			query.transform = Transform2D(0.0, center)
			var hits = space_state.intersect_shape(query, 1)
			var blocked_flag = 1 if not hits.is_empty() else 0
			_blocked[gy * grid_w + gx] = blocked_flag
			if blocked_flag == 0:
				_walkable_cells.append(Vector2i(gx, gy))

	# Lọc riêng danh sách ô thoáng (>= 5/8 ô xung quanh đi được) để không spawn xe lọt ngay trong góc chữ L hẹp
	for cell in _walkable_cells:
		var free_nbrs: int = 0
		for dy in range(-1, 2):
			for dx in range(-1, 2):
				if dx == 0 and dy == 0:
					continue
				var nx = cell.x + dx
				var ny = cell.y + dy
				if nx >= 0 and nx < grid_w and ny >= 0 and ny < grid_h and _blocked[ny * grid_w + nx] == 0:
					free_nbrs += 1
		if free_nbrs >= 5:
			_open_spawn_cells.append(cell)

	_is_built = true

func is_position_walkable(pos: Vector2) -> bool:
	## Kiểm tra xem một tọa độ thế giới có đi lại được (không vướng tường) hay không.
	if not _is_built:
		return true
	var cell = _world_to_cell(pos)
	return _blocked[cell.y * grid_w + cell.x] == 0

func get_walkable_cell_count() -> int:
	## Trả về tổng số ô trống có thể di chuyển trên lưới.
	return _walkable_cells.size()

func sample_spawn_pair(
	fallback_p1: Vector2,
	fallback_p2: Vector2,
	close_prob: float = 0.30,
	close_min: float = 220.0,
	close_max: float = 450.0,
	far_min: float = 500.0,
	far_max: float = 1400.0
) -> Array:
	## Chọn ngẫu nhiên một cặp vị trí xuất phát hợp lệ cho 2 Player theo khoảng cách mong muốn.
	if not _is_built or _walkable_cells.size() < 2:
		return [fallback_p1, fallback_p2, fallback_p1.distance_to(fallback_p2)]

	var want_close = randf() < close_prob
	var min_d = close_min if want_close else far_min
	var max_d = close_max if want_close else max(far_max, arena_size.length() * 0.95)

	var spawn_pool: Array[Vector2i] = _open_spawn_cells if _open_spawn_cells.size() >= 4 else _walkable_cells

	for _attempt in range(8):
		var c1 = spawn_pool[randi() % spawn_pool.size()]
		var c1_idx = c1.y * grid_w + c1.x
		if c1_idx != _cached_target_idx:
			_recompute_field(c1)
			_cached_target_idx = c1_idx

		var candidates: Array[Vector2i] = []
		var reachable_fallback: Array[Vector2i] = []
		for cell in spawn_pool:
			if cell == c1:
				continue
			var d = _dist_field[cell.y * grid_w + cell.x]
			if d >= INF_DIST * 0.5:
				continue
			if d >= min_d and d <= max_d:
				candidates.append(cell)
			elif d >= close_min:
				reachable_fallback.append(cell)

		var pool = candidates if not candidates.is_empty() else reachable_fallback
		if not pool.is_empty():
			var c2 = pool[randi() % pool.size()]
			var dist_px = _dist_field[c2.y * grid_w + c2.x]
			return [_cell_to_world(c1.x, c1.y), _cell_to_world(c2.x, c2.y), dist_px]

	return [fallback_p1, fallback_p2, fallback_p1.distance_to(fallback_p2)]

func get_path_distance_px(from_pos: Vector2, to_pos: Vector2, smooth: bool = false) -> float:
	## Tính khoảng cách đường đi ngắn nhất (tính bằng pixel) giữa hai điểm bằng thuật toán BFS.
	if not _is_built:
		return from_pos.distance_to(to_pos)

	var target_cell = _find_nearest_free_cell(_world_to_cell(to_pos), to_pos)
	var start_cell = _find_nearest_free_cell(_world_to_cell(from_pos), from_pos)
	if target_cell.x < 0 or start_cell.x < 0:
		return from_pos.distance_to(to_pos)

	var target_idx = target_cell.y * grid_w + target_cell.x
	if target_idx != _cached_target_idx:
		_recompute_field(target_cell)
		_cached_target_idx = target_idx

	var start_idx = start_cell.y * grid_w + start_cell.x
	var d = _dist_field[start_idx]
	if d >= INF_DIST * 0.5:
		return from_pos.distance_to(to_pos)

	# Nếu đang ở cùng 1 ô, trả về khoảng cách mượt theo pixel
	if start_idx == target_idx:
		return from_pos.distance_to(to_pos)

	# Chế độ làm mượt (SHAPED_V6+): cộng khoảng cách thực từ xe tới tâm ô kế tiếp gần đích nhất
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
			if nx < 0 or nx >= grid_w or ny < 0 or ny >= grid_h:
				continue
			var n_idx = ny * grid_w + nx
			if _blocked[n_idx] != 0:
				continue
			if k >= 4:
				if _blocked[start_cell.y * grid_w + nx] != 0 or _blocked[ny * grid_w + start_cell.x] != 0:
					continue
			if _dist_field[n_idx] < best_dist:
				best_dist = _dist_field[n_idx]
				best_cell = Vector2i(nx, ny)
		if best_cell != start_cell:
			return best_dist + from_pos.distance_to(_cell_to_world(best_cell.x, best_cell.y))

	return d

func get_next_path_direction(from_pos: Vector2, to_pos: Vector2) -> Vector2:
	## Trả về vector hướng đi tối ưu tiếp theo trên lưới BFS để tiến tới mục tiêu.
	if not _is_built:
		return (to_pos - from_pos).normalized()

	var target_cell = _find_nearest_free_cell(_world_to_cell(to_pos), to_pos)
	var start_cell = _find_nearest_free_cell(_world_to_cell(from_pos), from_pos)
	if target_cell.x < 0 or start_cell.x < 0:
		return (to_pos - from_pos).normalized()

	var target_idx = target_cell.y * grid_w + target_cell.x
	if target_idx != _cached_target_idx:
		_recompute_field(target_cell)
		_cached_target_idx = target_idx

	if start_cell == target_cell:
		return (to_pos - from_pos).normalized()

	# Nhìn trước tối đa 2 ô dọc theo đường ngắn nhất BFS nhưng không cắt góc qua ô tường
	var cur = start_cell
	var dirs = [
		Vector2i(1, 0), Vector2i(-1, 0), Vector2i(0, 1), Vector2i(0, -1),
		Vector2i(1, 1), Vector2i(1, -1), Vector2i(-1, 1), Vector2i(-1, -1)
	]
	for _step in range(2):
		if cur == target_cell:
			break
		var cur_dist = _dist_field[cur.y * grid_w + cur.x]
		var best_dist = cur_dist
		var best_cell = cur
		for k in range(8):
			var nx = cur.x + dirs[k].x
			var ny = cur.y + dirs[k].y
			if nx < 0 or nx >= grid_w or ny < 0 or ny >= grid_h:
				continue
			var n_idx = ny * grid_w + nx
			if _blocked[n_idx] != 0:
				continue
			if k >= 4:
				if _blocked[cur.y * grid_w + nx] != 0 or _blocked[ny * grid_w + cur.x] != 0:
					continue
			if _dist_field[n_idx] < best_dist:
				best_dist = _dist_field[n_idx]
				best_cell = Vector2i(nx, ny)
		if best_cell == cur:
			break
		# Ở bước nhìn trước thứ 2, chỉ tiến tiếp nếu toàn bộ vùng chữ nhật từ start_cell -> best_cell không vướng tường
		if _step >= 1 and _has_blocked_in_box(start_cell, best_cell):
			break
		cur = best_cell

	var waypoint = _cell_to_world(cur.x, cur.y)
	var delta = waypoint - from_pos
	if delta.length_squared() < 1e-4:
		return (to_pos - from_pos).normalized()
	return delta.normalized()

func _has_blocked_in_box(a: Vector2i, b: Vector2i) -> bool:
	## Kiểm tra vùng chữ nhật giữa 2 ô lưới có chứa ô tường hay không (tránh nhìn trước cắt góc tường).
	var x0 = min(a.x, b.x)
	var x1 = max(a.x, b.x)
	var y0 = min(a.y, b.y)
	var y1 = max(a.y, b.y)
	for y in range(y0, y1 + 1):
		for x in range(x0, x1 + 1):
			if _blocked[y * grid_w + x] != 0:
				return true
	return false

func _recompute_field(target_cell: Vector2i) -> void:
	## Tính toán lại bản đồ khoảng cách BFS từ ô đích đến toàn bộ lưới.
	for i in range(grid_w * grid_h):
		_dist_field[i] = INF_DIST

	var target_idx = target_cell.y * grid_w + target_cell.x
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
		var cur_idx = cur.y * grid_w + cur.x
		var cur_dist = _dist_field[cur_idx]

		for k in range(8):
			var nx = cur.x + dirs[k].x
			var ny = cur.y + dirs[k].y
			if nx < 0 or nx >= grid_w or ny < 0 or ny >= grid_h:
				continue
			var n_idx = ny * grid_w + nx
			if _blocked[n_idx] != 0:
				continue
			# Chặn cắt góc tường khi đi chéo
			if k >= 4:
				if _blocked[cur.y * grid_w + nx] != 0 or _blocked[ny * grid_w + cur.x] != 0:
					continue
			var cand = cur_dist + costs[k]
			if cand + 1e-3 < _dist_field[n_idx]:
				_dist_field[n_idx] = cand
				queue.append(Vector2i(nx, ny))

func _world_to_cell(pos: Vector2) -> Vector2i:
	## Chuyển đổi tọa độ thế giới (pixel) sang tọa độ ô trên lưới.
	var gx = clampi(int(floor(pos.x / CELL_SIZE)), 0, grid_w - 1)
	var gy = clampi(int(floor(pos.y / CELL_SIZE)), 0, grid_h - 1)
	return Vector2i(gx, gy)

func _cell_to_world(gx: int, gy: int) -> Vector2:
	## Chuyển đổi tọa độ ô trên lưới sang tọa độ tâm của ô trong thế giới.
	return Vector2((float(gx) + 0.5) * CELL_SIZE, (float(gy) + 0.5) * CELL_SIZE)

func _find_nearest_free_cell(cell: Vector2i, ref_pos: Vector2 = Vector2.INF) -> Vector2i:
	## Tìm ô trống gần nhất theo khoảng cách Euclid thực tế nếu ô hiện tại bị tường đè lên.
	if _blocked[cell.y * grid_w + cell.x] == 0:
		return cell
	var anchor: Vector2 = _cell_to_world(cell.x, cell.y) if ref_pos == Vector2.INF else ref_pos
	for radius in range(1, 5):
		var best_cell := Vector2i(-1, -1)
		var best_dist_sq: float = INF
		for dy in range(-radius, radius + 1):
			for dx in range(-radius, radius + 1):
				var nx = cell.x + dx
				var ny = cell.y + dy
				if nx >= 0 and nx < grid_w and ny >= 0 and ny < grid_h:
					if _blocked[ny * grid_w + nx] == 0:
						var d_sq = anchor.distance_squared_to(_cell_to_world(nx, ny))
						if d_sq < best_dist_sq:
							best_dist_sq = d_sq
							best_cell = Vector2i(nx, ny)
		if best_cell.x >= 0:
			return best_cell
	return Vector2i(-1, -1)
