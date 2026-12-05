"""
AI/heatmap_viz.py
Thu thập dữ liệu di chuyển & đường đạn của model RL (hoặc từ Recordings/*.json)
và xuất báo cáo Heatmap tương tác (HTML5 Canvas) trên bản đồ 1280x720.

Cách dùng 1 — Đọc trực tiếp từ file Recordings có sẵn:
    python heatmap_viz.py --from_recording ../Recordings/player_1_trajectory.json

Cách dùng 2 — Chạy giả lập N trận trực tiếp với Godot headless & vẽ heatmap 2 xe:
    python heatmap_viz.py --matches 30 --difficulty hard --launch_godot `
      --godot_bin "C:\\Users\\giaba\\Downloads\\Godot_v4.7.2-stable_win64.exe\\Godot_v4.7.2-stable_win64.exe"
"""

import argparse
import json
import math
import os
import socket
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from dataset import FEATURE_DIM_V2, FrameStacker, extract_features
from play_vs_rl import load_trained_rl_model
from rl_model import decode_discrete_move

ARENA_W = 1280.0
ARENA_H = 720.0
# Tường chuẩn trong Scenes/level.tscn & Scenes/wall.tscn (tâm (400,250) và (860,470), kích thước 20x500)
DEFAULT_WALLS = [
    (390.0, 0.0, 410.0, 500.0),
    (850.0, 220.0, 870.0, 720.0),
]


def load_difficulty_preset(difficulty: str, manifest_path: str = "../Models/ai_difficulties.json") -> Optional[dict]:
    if not os.path.exists(manifest_path):
        return None
    with open(manifest_path, "r", encoding="utf-8") as f:
        return json.load(f).get(difficulty.lower())


def raycast_segment_aabb(
    ox: float, oy: float, dx: float, dy: float, box: Tuple[float, float, float, float]
) -> Optional[Tuple[float, float, float]]:
    """Trả về (t, nx, ny) nhỏ nhất > 1e-4 khi tia (ox,oy)+t*(dx,dy) cắt AABB, hoặc None."""
    x0, y0, x1, y1 = box
    tmin = -1e9
    tmax = 1e9
    nx_hit, ny_hit = 0.0, 0.0

    if abs(dx) < 1e-9:
        if ox < x0 or ox > x1:
            return None
    else:
        tx1 = (x0 - ox) / dx
        tx2 = (x1 - ox) / dx
        nx1, nx2 = -1.0, 1.0
        if tx1 > tx2:
            tx1, tx2 = tx2, tx1
            nx1, nx2 = nx2, nx1
        if tx1 > tmin:
            tmin = tx1
            nx_hit, ny_hit = nx1, 0.0
        if tx2 < tmax:
            tmax = tx2

    if abs(dy) < 1e-9:
        if oy < y0 or oy > y1:
            return None
    else:
        ty1 = (y0 - oy) / dy
        ty2 = (y1 - oy) / dy
        ny1, ny2 = -1.0, 1.0
        if ty1 > ty2:
            ty1, ty2 = ty2, ty1
            ny1, ny2 = ny2, ny1
        if ty1 > tmin:
            tmin = ty1
            nx_hit, ny_hit = 0.0, ny1
        if ty2 < tmax:
            tmax = ty2

    if tmax < max(tmin, 1e-4):
        return None
    if tmin <= 1e-4:
        return None
    return (tmin, nx_hit, ny_hit)


def trace_bullet_path(
    x: float, y: float, angle: float, max_bounces: int = 2, walls: List[Tuple[float, float, float, float]] = DEFAULT_WALLS
) -> List[Tuple[float, float]]:
    """Mô phỏng quỹ đạo đạn nảy tường (tối đa max_bounces lần) để vẽ đường đạn trên heatmap."""
    # Xuất phát từ đầu nòng (~28px phía trước tâm xe)
    dx, dy = math.cos(angle), math.sin(angle)
    cx, cy = x + dx * 26.0, y + dy * 26.0
    pts: List[Tuple[float, float]] = [(round(cx, 1), round(cy, 1))]

    # Gộp tường giữa sân + 4 biên
    all_boxes = list(walls) + [
        (-20.0, -20.0, 0.0, ARENA_H + 20.0),
        (ARENA_W, -20.0, ARENA_W + 20.0, ARENA_H + 20.0),
        (-20.0, -20.0, ARENA_W + 20.0, 0.0),
        (-20.0, ARENA_H, ARENA_W + 20.0, ARENA_H + 20.0),
    ]

    for _ in range(max_bounces + 1):
        best_t = 1e9
        best_n = (0.0, 0.0)
        for box in all_boxes:
            hit = raycast_segment_aabb(cx, cy, dx, dy, box)
            if hit and hit[0] < best_t:
                best_t = hit[0]
                best_n = (hit[1], hit[2])
        if best_t > 5000.0:
            break
        cx = cx + dx * best_t
        cy = cy + dy * best_t
        pts.append((round(cx, 1), round(cy, 1)))
        nx, ny = best_n
        dot = dx * nx + dy * ny
        dx = dx - 2.0 * dot * nx
        dy = dy - 2.0 * dot * ny
        # Đẩy nhẹ khỏi mặt tường tránh tự cắt lại
        cx += dx * 0.5
        cy += dy * 0.5

    return pts


def collect_from_recording(path: str, max_samples: int = 120000) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    p1_pos: List[List[float]] = []
    p1_bullets: List[List[Tuple[float, float]]] = []

    step = max(1, len(data) // max_samples) if len(data) > max_samples else 1
    for idx in range(0, len(data), step):
        item = data[idx]
        st = item.get("state", {})
        act = item.get("action", {})
        pos = st.get("position")
        if isinstance(pos, list) and len(pos) >= 2:
            px, py = float(pos[0]), float(pos[1])
            p1_pos.append([round(px, 1), round(py, 1)])
            if act.get("shoot", False):
                rot = float(st.get("rotation", 0.0))
                p1_bullets.append(trace_bullet_path(px, py, rot, max_bounces=2))

    return {
        "source": os.path.basename(path),
        "matches": 0,
        "p1_positions": p1_pos,
        "p2_positions": [],
        "p1_bullet_paths": p1_bullets,
        "p2_bullet_paths": [],
    }


def collect_live_matches(args) -> Dict[str, Any]:
    preset = load_difficulty_preset(args.difficulty)
    if args.weights:
        weights_path = args.weights
        deterministic = not args.stochastic
        temperature = args.temperature
        mask_los = False
    elif preset:
        weights_path = preset["weights"]
        deterministic = bool(preset.get("deterministic", True))
        temperature = float(preset.get("temperature", 1.0))
        mask_los = bool(preset.get("mask_shoot_without_los", False))
    else:
        weights_path = "../Models/ai_hard.pt"
        deterministic = True
        temperature = 1.0
        mask_los = False

    model, obs_version, action_mode, frame_stack = load_trained_rl_model(weights_path)
    base_dim = FEATURE_DIM_V2

    lock = threading.Lock()
    data_store = {
        "source": f"Live {args.matches} matches ({args.difficulty})",
        "matches": 0,
        "p1_positions": [],
        "p2_positions": [],
        "p1_bullet_paths": [],
        "p2_bullet_paths": [],
    }
    state_flags = {"stop": False, "outcomes": {}, "players": set()}

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", args.port))
    server.listen(4)
    server.settimeout(1.0)

    godot_proc = None
    if args.launch_godot:
        cmd = [
            args.godot_bin,
            "--path",
            "..",
            "--headless",
            "--",
            "--self-play",
            f"--port={args.port}",
            f"--time-scale={args.time_scale}",
        ]
        print(f"[*] Khởi chạy Godot: {' '.join(cmd)}")
        godot_proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def handle_client(conn: socket.socket):
        reader = conn.makefile("r", encoding="utf-8")
        stacker = FrameStacker(frame_stack=frame_stack, base_dim=base_dim) if obs_version == "v3" else None
        pid = None
        last_ammo = None

        try:
            while not state_flags["stop"]:
                line = reader.readline()
                if not line:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    packet = json.loads(line)
                except json.JSONDecodeError:
                    continue

                st = packet.get("state", {})
                if pid is None:
                    pid = int(st.get("player_id", 1))
                    with lock:
                        state_flags["players"].add(pid)
                    print(f"[+] Player {pid} kết nối")

                if packet.get("done", False):
                    outcome = str(packet.get("round_result", "none"))
                    with lock:
                        state_flags["outcomes"][pid] = outcome
                        expected = 2 if len(state_flags["players"]) >= 2 else 1
                        if len(state_flags["outcomes"]) >= expected:
                            state_flags["outcomes"].clear()
                            data_store["matches"] += 1
                            m = data_store["matches"]
                            print(f"[Trận {m:03d}/{args.matches}] P1 pts={len(data_store['p1_positions'])} | P2 pts={len(data_store['p2_positions'])}")
                            if m >= args.matches:
                                state_flags["stop"] = True
                    if stacker is not None:
                        stacker.reset()
                    last_ammo = None
                    conn.sendall((json.dumps({"move_x": 0.0, "move_y": 0.0, "shoot": False}) + "\n").encode("utf-8"))
                    continue

                pos = st.get("position", [0.0, 0.0])
                px, py = float(pos[0]), float(pos[1])
                rot = float(st.get("rotation", 0.0))
                ammo = int(st.get("ammo", 0))

                base_x = extract_features(st, obs_version=obs_version)
                x_np = stacker.push(base_x) if stacker is not None else base_x
                x_t = torch.from_numpy(x_np).unsqueeze(0)
                has_los = bool(st.get("radar", {}).get("nearest_enemy", {}).get("has_los", True))

                with torch.no_grad():
                    action_t, _, _ = model.get_action(x_t, deterministic=deterministic, temperature=temperature)

                if action_mode in ("discrete", "discrete_sep"):
                    mx, my = decode_discrete_move(int(round(action_t[0, 0].item())))
                    shoot = bool(action_t[0, 1].item() >= 0.5)
                else:
                    mx = float(np.clip(action_t[0, 0].item(), -1.0, 1.0))
                    my = float(np.clip(action_t[0, 1].item(), -1.0, 1.0))
                    shoot = bool(action_t[0, 2].item() >= 0.5)

                if mask_los and not has_los:
                    shoot = False

                # Ghi nhận vị trí và phát bắn THỰC SỰ đã bắn ra trong Godot (đạn giảm so với bước trước)
                with lock:
                    if pid == 1:
                        data_store["p1_positions"].append([round(px, 1), round(py, 1)])
                        if last_ammo is not None and ammo < last_ammo:
                            data_store["p1_bullet_paths"].append(trace_bullet_path(px, py, rot, max_bounces=2))
                    else:
                        data_store["p2_positions"].append([round(px, 1), round(py, 1)])
                        if last_ammo is not None and ammo < last_ammo:
                            data_store["p2_bullet_paths"].append(trace_bullet_path(px, py, rot, max_bounces=2))
                last_ammo = ammo

                conn.sendall((json.dumps({"move_x": round(mx, 2), "move_y": round(my, 2), "shoot": shoot}) + "\n").encode("utf-8"))
        except (ConnectionResetError, BrokenPipeError, OSError):
            pass
        finally:
            try:
                conn.close()
            except Exception:
                pass

    print(f"[*] Đang chờ Godot kết nối tại 127.0.0.1:{args.port}...")
    threads = []
    try:
        while not state_flags["stop"]:
            try:
                conn, _ = server.accept()
                t = threading.Thread(target=handle_client, args=(conn,), daemon=True)
                t.start()
                threads.append(t)
            except socket.timeout:
                continue
    finally:
        state_flags["stop"] = True
        server.close()
        if godot_proc is not None:
            godot_proc.terminate()
            try:
                godot_proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                godot_proc.kill()

    return data_store


def generate_html_report(data: Dict[str, Any], out_path: str, quiet: bool = False) -> None:
    payload = json.dumps(data, ensure_ascii=False)
    html = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8" />
<title>Tank Arena — Heatmap Di Chuyển & Đường Đạn</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 20px; }}
  .wrap {{ max-width: 1320px; margin: 0 auto; }}
  h1 {{ font-size: 20px; margin: 0 0 8px; color: #38bdf8; }}
  .meta {{ font-size: 13px; color: #94a3b8; margin-bottom: 14px; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 14px; background: #1e293b; padding: 10px 14px; border-radius: 10px; }}
  label {{ font-size: 13px; display: flex; align-items: center; gap: 6px; cursor: pointer; }}
  select, input[type=range] {{ background: #0f172a; color: #e2e8f0; border: 1px solid #334155; border-radius: 6px; padding: 4px 8px; }}
  canvas {{ width: 100%; max-width: 1280px; height: auto; border-radius: 10px; border: 1px solid #334155; background: #141c2f; display: block; }}
  .stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 10px; margin-top: 14px; }}
  .card {{ background: #1e293b; padding: 10px 14px; border-radius: 8px; font-size: 13px; }}
  .card b {{ color: #38bdf8; display: block; font-size: 16px; margin-top: 4px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Tank Arena — Heatmap Di Chuyển &amp; Đường Đạn</h1>
  <div class="meta">Nguồn dữ liệu: <b id="srcName"></b></div>
  <div class="controls">
    <label>Đối tượng:
      <select id="playerFilter">
        <option value="both">Cả 2 xe (P1 + P2)</option>
        <option value="p1">Chỉ Player 1</option>
        <option value="p2">Chỉ Player 2</option>
      </select>
    </label>
    <label><input type="checkbox" id="showMoveHeat" checked /> Heatmap di chuyển</label>
    <label><input type="checkbox" id="showBulletPaths" checked /> Tia đường đạn (kèm nảy tường)</label>
    <label><input type="checkbox" id="showBulletHeat" /> Heatmap mật độ đạn</label>
    <label>Cỡ ô lưới: <input type="range" id="cellSize" min="10" max="40" step="5" value="20" /><span id="cellVal">20px</span></label>
    <label>Độ mờ tia đạn: <input type="range" id="bulletAlpha" min="0.03" max="0.4" step="0.01" value="0.12" /><span id="alphaVal">0.12</span></label>
  </div>
  <canvas id="arena" width="1280" height="720"></canvas>
  <div class="stats" id="stats"></div>
</div>
<script>
const DATA = {payload};
const WALLS = [
  {{x: 390, y: 0, w: 20, h: 500}},
  {{x: 850, y: 220, w: 20, h: 500}}
];
document.getElementById('srcName').textContent = DATA.source;

const canvas = document.getElementById('arena');
const ctx = canvas.getContext('2d');

function heatColor(t) {{
  // 0 -> trong suốt/xanh dương, 0.5 -> vàng, 1 -> đỏ rực
  t = Math.max(0, Math.min(1, t));
  const r = Math.round(255 * Math.min(1, Math.max(0, 1.8 * t - 0.2)));
  const g = Math.round(255 * Math.min(1, Math.max(0, t < 0.5 ? t * 2 : 2 - t * 2)));
  const b = Math.round(255 * Math.max(0, 1 - t * 2.2));
  const a = 0.15 + 0.72 * Math.pow(t, 0.65);
  return `rgba(${{r}},${{g}},${{b}},${{a.toFixed(3)}})`;
}}

function drawGridHeat(points, cell, colorMode) {{
  if (!points.length) return;
  const cols = Math.ceil(1280 / cell);
  const rows = Math.ceil(720 / cell);
  const grid = new Float32Array(cols * rows);
  let maxVal = 1;
  for (const [x, y] of points) {{
    const c = Math.max(0, Math.min(cols - 1, Math.floor(x / cell)));
    const r = Math.max(0, Math.min(rows - 1, Math.floor(y / cell)));
    const idx = r * cols + c;
    grid[idx] += 1;
    if (grid[idx] > maxVal) maxVal = grid[idx];
  }}
  const logMax = Math.log1p(maxVal);
  for (let r = 0; r < rows; r++) {{
    for (let c = 0; c < cols; c++) {{
      const v = grid[r * cols + c];
      if (v <= 0) continue;
      const t = Math.log1p(v) / logMax;
      if (colorMode === 'bullet') {{
        ctx.fillStyle = `rgba(251, 146, 60, ${{(0.12 + 0.75 * t).toFixed(3)}})`;
      }} else {{
        ctx.fillStyle = heatColor(t);
      }}
      ctx.fillRect(c * cell, r * cell, cell, cell);
    }}
  }}
}}

function samplePathPoints(paths, stepPx = 12) {{
  const pts = [];
  for (const path of paths) {{
    for (let i = 0; i < path.length - 1; i++) {{
      const [x1, y1] = path[i];
      const [x2, y2] = path[i + 1];
      const dist = Math.hypot(x2 - x1, y2 - y1);
      const steps = Math.max(1, Math.floor(dist / stepPx));
      for (let s = 0; s <= steps; s++) {{
        const u = s / steps;
        pts.push([x1 + (x2 - x1) * u, y1 + (y2 - y1) * u]);
      }}
    }}
  }}
  return pts;
}}

function render() {{
  const filter = document.getElementById('playerFilter').value;
  const showMove = document.getElementById('showMoveHeat').checked;
  const showBullets = document.getElementById('showBulletPaths').checked;
  const showBulletHeat = document.getElementById('showBulletHeat').checked;
  const cell = parseInt(document.getElementById('cellSize').value, 10);
  const bAlpha = parseFloat(document.getElementById('bulletAlpha').value);
  document.getElementById('cellVal').textContent = cell + 'px';
  document.getElementById('alphaVal').textContent = bAlpha.toFixed(2);

  ctx.clearRect(0, 0, 1280, 720);
  ctx.fillStyle = '#0b1220';
  ctx.fillRect(0, 0, 1280, 720);

  let pos = [];
  if (filter === 'both' || filter === 'p1') pos = pos.concat(DATA.p1_positions);
  if (filter === 'both' || filter === 'p2') pos = pos.concat(DATA.p2_positions);

  let paths1 = (filter === 'both' || filter === 'p1') ? DATA.p1_bullet_paths : [];
  let paths2 = (filter === 'both' || filter === 'p2') ? DATA.p2_bullet_paths : [];

  if (showMove) drawGridHeat(pos, cell, 'move');
  if (showBulletHeat) drawGridHeat(samplePathPoints(paths1.concat(paths2)), cell, 'bullet');

  if (showBullets) {{
    ctx.lineWidth = 1.6;
    const drawPaths = (paths, stroke) => {{
      ctx.strokeStyle = stroke;
      for (const path of paths) {{
        if (path.length < 2) continue;
        ctx.beginPath();
        ctx.moveTo(path[0][0], path[0][1]);
        for (let i = 1; i < path.length; i++) ctx.lineTo(path[i][0], path[i][1]);
        ctx.stroke();
      }}
    }};
    drawPaths(paths1, `rgba(56, 189, 248, ${{bAlpha}})`);
    drawPaths(paths2, `rgba(249, 115, 22, ${{bAlpha}})`);
  }}

  // Vẽ tường & spawn
  ctx.fillStyle = '#e2e8f0';
  for (const w of WALLS) ctx.fillRect(w.x, w.y, w.w, w.h);
  ctx.strokeStyle = '#334155';
  ctx.lineWidth = 4;
  ctx.strokeRect(0, 0, 1280, 720);

  document.getElementById('stats').innerHTML = `
    <div class="card">Tổng mẫu vị trí P1<b>${{DATA.p1_positions.length.toLocaleString()}}</b></div>
    <div class="card">Tổng mẫu vị trí P2<b>${{DATA.p2_positions.length.toLocaleString()}}</b></div>
    <div class="card">Số phát bắn P1 (xanh)<b>${{DATA.p1_bullet_paths.length.toLocaleString()}}</b></div>
    <div class="card">Số phát bắn P2 (cam)<b>${{DATA.p2_bullet_paths.length.toLocaleString()}}</b></div>
  `;
}}

['playerFilter','showMoveHeat','showBulletPaths','showBulletHeat','cellSize','bulletAlpha'].forEach(id => {{
  document.getElementById(id).addEventListener('input', render);
}});
render();
</script>
</body>
</html>
"""
    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    tmp_path = f"{out_path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(html)
    os.replace(tmp_path, out_path)
    if not quiet:
        print(f"[+] Đã xuất báo cáo Heatmap tương tác tại: {os.path.abspath(out_path)}")


def parse_args():
    p = argparse.ArgumentParser(description="Tạo Heatmap di chuyển & đường đạn cho Tank Arena")
    p.add_argument("--from_recording", type=str, default="", help="Đọc trực tiếp từ file Recordings/*.json")
    p.add_argument("--matches", type=int, default=30, help="Số trận giả lập nếu chạy live")
    p.add_argument("--difficulty", type=str, default="hard", help="Độ khó trong Models/ai_difficulties.json")
    p.add_argument("--weights", type=str, default="", help="Đường dẫn file .pt tùy chọn")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--stochastic", action="store_true")
    p.add_argument("--port", type=int, default=11000)
    p.add_argument("--launch_godot", action="store_true")
    p.add_argument("--godot_bin", type=str, default="godot")
    p.add_argument("--time_scale", type=float, default=16.0)
    p.add_argument("--out", type=str, default="heatmap_report.html", help="File HTML xuất ra")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.from_recording:
        data = collect_from_recording(args.from_recording)
    else:
        data = collect_live_matches(args)
    generate_html_report(data, args.out)
