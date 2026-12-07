"""GPU-accelerated live interactive 3DGS + MotrixSim Go2 simulator via local Web UI.

Bypasses WSLg Bevy software-rendering stalls by running MotrixSim physics + gsplat
3DGS rendering directly on CUDA (~30 FPS) and streaming the live view + keyboard
controls over localhost HTTP to any Windows browser (Chrome/Edge).
"""
import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
os.environ["PATH"] = str(ROOT / ".venv/bin") + os.pathsep + os.environ["PATH"]
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".runtime-cache"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".runtime-cache/matplotlib"))
os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(ROOT / ".runtime-cache/torch_extensions"))
os.environ.setdefault("MAX_JOBS", "4")
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")

sys.path.insert(0, str(ROOT / "demo/navigation"))

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from motrixsim import SceneData, msd, step as mstep
from gaussian_renderer import GSRendererMotrixSim
from robot_locomotion import (
    apply_gaussian_links,
    apply_initial_qpos,
    collect_robot_gaussians,
    collect_scene_gaussians,
    find_camera_id,
    load_config,
    resolve_demo_path,
)
from utils.policy import Go2LocomotionPolicy
from utils.robot import Go2Robot


HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>GS-Playground Plus · Go2 3DGS 实时交互仿真</title>
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --green: #22c55e;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif;
    display: flex;
    flex-direction: column;
    min-height: 100vh;
  }
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 10px 18px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    gap: 12px;
    flex-wrap: wrap;
  }
  .title { font-size: 16px; font-weight: 700; display: flex; align-items: center; gap: 10px; }
  .badge {
    font-size: 12px;
    padding: 2px 8px;
    border-radius: 999px;
    background: rgba(56, 189, 248, 0.18);
    color: var(--accent);
    border: 1px solid rgba(56, 189, 248, 0.35);
  }
  .stats {
    display: flex;
    gap: 16px;
    font-family: ui-monospace, Consolas, monospace;
    font-size: 13px;
    color: var(--muted);
    flex-wrap: wrap;
  }
  .stats b { color: var(--text); }
  main {
    flex: 1;
    display: grid;
    grid-template-columns: 1fr 290px;
    gap: 14px;
    padding: 14px 18px;
    align-items: start;
  }
  @media (max-width: 980px) {
    main { grid-template-columns: 1fr; }
  }
  .viewport-wrap {
    background: #020617;
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
    position: relative;
    display: flex;
    align-items: center;
    justify-content: center;
    min-height: 460px;
  }
  #stream {
    width: 100%;
    height: auto;
    display: block;
    user-select: none;
  }
  .sidebar {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  h3 {
    margin: 0 0 8px 0;
    font-size: 13px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--accent);
  }
  .btn-row { display: flex; gap: 6px; flex-wrap: wrap; }
  button {
    background: #334155;
    color: var(--text);
    border: 1px solid #475569;
    border-radius: 7px;
    padding: 7px 10px;
    font-size: 13px;
    cursor: pointer;
    transition: background 0.12s, border-color 0.12s;
  }
  button:hover { background: #475569; }
  button.active {
    background: #0284c7;
    border-color: #38bdf8;
    font-weight: 600;
  }
  button.danger { background: #7f1d1d; border-color: #ef4444; }
  button.danger:hover { background: #991b1b; }
  .pad {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 6px;
  }
  .pad button { padding: 12px 6px; font-weight: 600; }
  .pad button.pressed { background: var(--green); border-color: #86efac; color: #052e16; }
  .help {
    font-size: 12.5px;
    line-height: 1.65;
    color: var(--muted);
  }
  kbd {
    background: #0f172a;
    border: 1px solid #475569;
    border-radius: 4px;
    padding: 1px 5px;
    font-family: ui-monospace, Consolas, monospace;
    font-size: 11.5px;
    color: var(--text);
  }
</style>
</head>
<body>
<header>
  <div class="title">
    <span>GS-Playground Plus · Go2 3DGS 实时仿真</span>
    <span class="badge" id="scene-badge">loading...</span>
  </div>
  <div class="stats">
    <span>FPS: <b id="st-fps">--</b></span>
    <span>位置: <b id="st-pos">--</b></span>
    <span>指令 [vx,vy,wz]: <b id="st-cmd">0.0, 0.0, 0.0</b></span>
    <span>状态: <b id="st-msg" style="color:#4ade80">就绪</b></span>
  </div>
</header>
<main>
  <div class="viewport-wrap">
    <img id="stream" src="/stream" alt="3DGS Live Stream" />
  </div>
  <aside class="sidebar">
    <div>
      <h3>视角切换（快捷键 1 / 2 / 3）</h3>
      <div class="btn-row">
        <button id="m-dual" class="active" onclick="setMode('dual')">1 三视角</button>
        <button id="m-follow" onclick="setMode('follow')">2 跟随视角</button>
        <button id="m-head" onclick="setMode('head')">3 狗头视角</button>
      </div>
    </div>
    <div>
      <h3>机器狗遥控（中英文输入法皆可用）</h3>
      <div class="pad">
        <button data-key="KeyA">↺ A 左转</button>
        <button data-key="KeyW">↑ W 前进</button>
        <button data-key="KeyD">↻ D 右转</button>
        <button data-key="ArrowLeft">← 左移</button>
        <button data-key="KeyS">↓ S 后退</button>
        <button data-key="ArrowRight">→ 右移</button>
      </div>
    </div>
    <div>
      <h3>常用操作</h3>
      <div class="btn-row">
        <button onclick="sendAction('reset_robot')">Space 重置机器狗</button>
        <button onclick="sendAction('reset_camera')">B 复位全局相机</button>
        <button id="btn-save" style="display:none" onclick="sendAction('save_episode')">R 保存当前轨迹</button>
      </div>
    </div>
    <div class="help">
      <div><b>机器狗移动：</b><kbd>W</kbd>/<kbd>S</kbd> 或 <kbd>↑</kbd>/<kbd>↓</kbd> 前后，<kbd>A</kbd>/<kbd>D</kbd> 左右转，<kbd>←</kbd>/<kbd>→</kbd> 横移</div>
      <div><b>全局相机漫游：</b><kbd>I</kbd>/<kbd>K</kbd> 前后，<kbd>J</kbd>/<kbd>L</kbd> 左右，<kbd>Q</kbd>/<kbd>E</kbd> 转向，<kbd>U</kbd>/<kbd>O</kbd> 升降，<kbd>B</kbd> 复位</div>
      <div style="margin-top:6px;color:#38bdf8;">提示：本界面直接读取物理键位，无需切换输入法；按住按键即可连续行走。</div>
    </div>
  </aside>
</main>
<script>
const held = new Set();
const trackCodes = new Set([
  "KeyW","KeyS","KeyA","KeyD",
  "ArrowUp","ArrowDown","ArrowLeft","ArrowRight",
  "KeyI","KeyK","KeyJ","KeyL","KeyQ","KeyE","KeyU","KeyO","KeyT","KeyG"
]);

function syncKeys() {
  document.querySelectorAll(".pad button").forEach(btn => {
    const k = btn.dataset.key;
    const active = held.has(k) || (k === "KeyW" && held.has("ArrowUp")) || (k === "KeyS" && held.has("ArrowDown"));
    btn.classList.toggle("pressed", active);
  });
  fetch("/api/keys", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({keys: Array.from(held)})
  }).catch(() => {});
}

function sendAction(action) {
  fetch("/api/action", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({action})
  }).catch(() => {});
}

function setMode(mode) {
  ["dual", "follow", "head"].forEach(m => {
    document.getElementById("m-" + m).classList.toggle("active", m === mode);
  });
  sendAction("mode_" + mode);
}

window.addEventListener("keydown", e => {
  if (e.code === "Digit1") { setMode("dual"); return; }
  if (e.code === "Digit2") { setMode("follow"); return; }
  if (e.code === "Digit3") { setMode("head"); return; }
  if (e.code === "Space") { e.preventDefault(); sendAction("reset_robot"); return; }
  if (e.code === "KeyB") { sendAction("reset_camera"); return; }
  if (e.code === "KeyR") { sendAction("save_episode"); return; }
  if (trackCodes.has(e.code)) {
    e.preventDefault();
    if (!held.has(e.code)) {
      held.add(e.code);
      syncKeys();
    }
  }
});

window.addEventListener("keyup", e => {
  if (held.delete(e.code)) {
    syncKeys();
  }
});

window.addEventListener("blur", () => {
  if (held.size > 0) {
    held.clear();
    syncKeys();
  }
});

document.querySelectorAll(".pad button").forEach(btn => {
  const code = btn.dataset.key;
  const down = e => { e.preventDefault(); held.add(code); syncKeys(); };
  const up = e => { e.preventDefault(); held.delete(code); syncKeys(); };
  btn.addEventListener("mousedown", down);
  btn.addEventListener("mouseup", up);
  btn.addEventListener("mouseleave", up);
  btn.addEventListener("touchstart", down, {passive: false});
  btn.addEventListener("touchend", up);
});

setInterval(() => {
  fetch("/api/status").then(r => r.json()).then(s => {
    document.getElementById("scene-badge").textContent = s.scene;
    document.getElementById("st-fps").textContent = s.fps.toFixed(1);
    document.getElementById("st-pos").textContent = s.pos.map(v => v.toFixed(2)).join(", ");
    document.getElementById("st-cmd").textContent = s.cmd.map(v => v.toFixed(1)).join(", ");
    document.getElementById("st-msg").textContent = s.message;
    if (s.save_data) document.getElementById("btn-save").style.display = "inline-block";
  }).catch(() => {});
}, 250);
</script>
</body>
</html>
"""


class SimEngine:
    def __init__(self, args):
        self.args = args
        self.config_name = args.config
        self.config = load_config(args.config)
        nav = ROOT / "demo/navigation"
        scene = msd.from_file(str(resolve_demo_path(self.config["scene"])))
        scene.attach(msd.from_file(str(Go2Robot.mjcf_path)))
        self.model = scene.build()
        self.data = SceneData(self.model)
        apply_initial_qpos(self.data, self.model, None, self.config.get("spawn_position"))

        self.robot = Go2Robot(self.model.get_body("base"))
        self.policy = Go2LocomotionPolicy(self.robot)

        gaussians = collect_scene_gaussians(self.config.get("scene_gaussians", {}))
        robot_gs_dir = resolve_demo_path(self.config.get("robot_gs_dir", "assets/go2"))
        rgs, rlinks = collect_robot_gaussians("go2", self.model, robot_gs_dir)
        gaussians.update(rgs)

        print(f"Loading 3DGS assets ({len(gaussians)} parts)...", flush=True)
        self.gs = GSRendererMotrixSim(gaussians, self.model)
        apply_gaussian_links(self.gs, self.model, rlinks)
        print("3DGS renderer ready.", flush=True)

        self.head_id = find_camera_id(self.model, "head_camera")
        if self.head_id is None and len(self.model.cameras) > 0:
            self.head_id = 0

        rw, rh = self.config.get("render_size", [960, 540])
        self.width = args.width or int(rw)
        self.height = args.height or int(rh)

        default_pose = self.config.get("system_camera_pose")
        if default_pose is None:
            default_pose = [-1.5, 0.0, 1.4, 0.0, 0.0, 0.0, 1.0]
        self.default_cam_pose = np.asarray(default_pose, dtype=np.float32)
        self.system_camera = SimpleNamespace(pose=self.default_cam_pose.copy())
        self.system_fovy = float(self.config.get("system_camera_fovy", 45.0))

        self.lock = threading.Lock()
        self.keys: set[str] = set()
        self.view_mode = "dual"  # dual | follow | head
        self.command = np.zeros(3, dtype=np.float32)
        self.latest_jpeg = None
        self.frame_event = threading.Condition()
        self.fps = 0.0
        self.message = "就绪"
        self.running = True
        self.step_count = 0

        self.ctrl_dt = 0.02
        self.n_ctrl = max(1, round(self.ctrl_dt / self.model.options.timestep))
        self.data_collector = None
        if args.save_data:
            from nav_collect_common import NavDataCollector, VideoCfg
            save_dir = args.save_dir or self.config.get("save_dir", "data/navigation_web")
            vcfg = VideoCfg(fps=25, width=self.width, height=self.height)
            self.data_collector = NavDataCollector(save_dir, ["head_camera", "system_camera"], vcfg, dt=self.ctrl_dt)
            self.data_collector.start_episode()
            self.message = f"采数中 → {save_dir}"

        # Settle robot standing for 0.6s so it starts balanced
        for i in range(300):
            if i % self.n_ctrl == 0:
                self.policy.step(self.data, np.zeros(3, dtype=np.float32))
            mstep(self.model, self.data)

    def reset_robot(self):
        with self.lock:
            self.data.reset(self.model)
            apply_initial_qpos(self.data, self.model, None, self.config.get("spawn_position"))
            self.step_count = 0
            self.message = "机器狗已重置"

    def reset_camera(self):
        with self.lock:
            self.system_camera.pose = self.default_cam_pose.copy()
            self.message = "全局相机已复位"

    def handle_action(self, action: str):
        if action == "reset_robot":
            self.reset_robot()
        elif action == "reset_camera":
            self.reset_camera()
        elif action == "mode_dual":
            with self.lock:
                self.view_mode = "dual"
                self.message = "三视角同屏"
        elif action == "mode_follow":
            with self.lock:
                self.view_mode = "follow"
                self.message = "第三人称跟随"
        elif action == "mode_head":
            with self.lock:
                self.view_mode = "head"
                self.message = "机器狗第一视角"
        elif action == "save_episode" and self.data_collector is not None:
            with self.lock:
                self.data_collector.save_episode(self.args.prompt)
                self.data_collector.start_episode()
                self.message = "轨迹已保存，开始下一条"

    def _compute_command(self, keys: set[str]) -> np.ndarray:
        cmd = np.zeros(3, dtype=np.float32)
        if "KeyW" in keys or "ArrowUp" in keys:
            cmd[0] = 0.8
        elif "KeyS" in keys or "ArrowDown" in keys:
            cmd[0] = -0.6
        if "ArrowLeft" in keys:
            cmd[1] = 0.45
        elif "ArrowRight" in keys:
            cmd[1] = -0.45
        if "KeyA" in keys:
            cmd[2] = 1.4
        elif "KeyD" in keys:
            cmd[2] = -1.4
        return cmd

    def _update_global_camera(self, keys: set[str], dt: float):
        def axis(pos_k, neg_k):
            return float(pos_k in keys) - float(neg_k in keys)

        rot = Rotation.from_quat(self.system_camera.pose[3:])
        yaw = Rotation.from_rotvec([0.0, 0.0, axis("KeyQ", "KeyE") * dt])
        pitch = Rotation.from_rotvec([axis("KeyT", "KeyG") * dt, 0.0, 0.0])
        rot = yaw * rot * pitch
        move = rot.apply([axis("KeyL", "KeyJ"), 0.0, -axis("KeyI", "KeyK")])
        move += np.array([0.0, 0.0, axis("KeyU", "KeyO")])
        self.system_camera.pose[:3] += move * dt * 1.0
        self.system_camera.pose[3:] = rot.as_quat()

    def _follow_camera_pose(self) -> np.ndarray:
        base = self.robot.base_pose(self.data)
        heading = Rotation.from_quat(base[3:7]).apply([1.0, 0.0, 0.0])
        heading[2] = 0.0
        heading /= max(np.linalg.norm(heading), 1e-8)
        eye = base[:3] - 0.95 * heading + np.array([0.0, 0.0, 0.65])
        forward = base[:3] + 0.15 * heading - eye
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        axes = np.column_stack([right, np.cross(right, forward), -forward])
        return np.r_[eye, Rotation.from_matrix(axes).as_quat()]

    def _to_u8(self, tensor) -> np.ndarray:
        arr = tensor.detach().cpu().numpy()
        if arr.dtype != np.uint8:
            arr = (arr.clip(0.0, 1.0) * 255.0).astype(np.uint8)
        return arr

    def loop(self):
        target_fps = 25.0
        frame_dt = 1.0 / target_fps
        phys_substeps = max(1, round(frame_dt / self.model.options.timestep))
        last_t = time.perf_counter()

        while self.running:
            t0 = time.perf_counter()
            dt = min(t0 - last_t, 0.08)
            last_t = t0

            with self.lock:
                keys = set(self.keys)
                mode = self.view_mode
                cmd = self._compute_command(keys)
                self.command = cmd
                self._update_global_camera(keys, dt)

                for _ in range(phys_substeps):
                    mstep(self.model, self.data)
                    self.step_count += 1
                    if self.step_count % self.n_ctrl == 0:
                        need_reset = self.policy.step(self.data, cmd)
                        if need_reset and self.config.get("auto_reset", True):
                            self.data.reset(self.model)
                            apply_initial_qpos(self.data, self.model, None, self.config.get("spawn_position"))
                            self.step_count = 0
                            self.message = "检测到摔倒，已自动复位"
                        if self.data_collector is not None:
                            base = self.robot.base_pose(self.data)
                            euler = Rotation.from_quat(base[3:7]).as_euler("xyz")
                            base_pose = np.r_[base[:3], euler]
                            self.data_collector.add_step(self.step_count // self.n_ctrl, base_pose, cmd)

                self.gs.update_gaussians(self.data)
                head_pose = self.model.cameras[self.head_id].get_pose(self.data)
                head_fovy = float(self.model.cameras[self.head_id].fovy)
                follow_pose = self._follow_camera_pose()
                sys_pose = self.system_camera.pose.copy()

            if mode == "dual":
                poses = np.array([sys_pose, head_pose, follow_pose], dtype=np.float32)
                fovys = np.array([self.system_fovy, head_fovy, 60.0], dtype=np.float32)
            elif mode == "follow":
                poses = np.array([follow_pose, head_pose], dtype=np.float32)
                fovys = np.array([60.0, head_fovy], dtype=np.float32)
            else:
                poses = np.array([head_pose, sys_pose], dtype=np.float32)
                fovys = np.array([head_fovy, self.system_fovy], dtype=np.float32)

            rotations = Rotation.from_quat(poses[:, 3:]).as_matrix().reshape(len(poses), 9)
            rgbs, _ = self.gs.render_batch(poses[:, :3], rotations, self.height, self.width, fovys)

            if mode == "dual":
                main_rgb = self._to_u8(rgbs[0]).copy()
                head_rgb = self._to_u8(rgbs[1])
                follow_rgb = self._to_u8(rgbs[2])
                h, w = main_rgb.shape[:2]
                iw, ih = max(1, int(w * 0.34)), max(1, int(h * 0.34))
                x = w - iw
                for y, img, label in [(0, head_rgb, "HEAD CAMERA"), (h - ih, follow_rgb, "FOLLOW CAMERA")]:
                    panel = main_rgb[y : y + ih, x:]
                    panel[:] = cv2.resize(img, (iw, ih))
                    cv2.rectangle(panel, (0, 0), (iw - 1, ih - 1), (240, 240, 240), 2)
                    cv2.putText(panel, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3)
                    cv2.putText(panel, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
                frame_rgb = main_rgb
                sys_rgb_for_save = self._to_u8(rgbs[0])
            elif mode == "follow":
                frame_rgb = self._to_u8(rgbs[0]).copy()
                head_rgb = self._to_u8(rgbs[1])
                h, w = frame_rgb.shape[:2]
                iw, ih = max(1, int(w * 0.30)), max(1, int(h * 0.30))
                panel = frame_rgb[0:ih, w - iw :]
                panel[:] = cv2.resize(head_rgb, (iw, ih))
                cv2.rectangle(panel, (0, 0), (iw - 1, ih - 1), (240, 240, 240), 2)
                cv2.putText(panel, "HEAD CAMERA", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
                cv2.putText(panel, "HEAD CAMERA", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                sys_rgb_for_save = frame_rgb
            else:
                frame_rgb = self._to_u8(rgbs[0])
                head_rgb = frame_rgb
                sys_rgb_for_save = self._to_u8(rgbs[1])

            if self.data_collector is not None:
                self.data_collector.add_frame({"head_camera": head_rgb, "system_camera": sys_rgb_for_save})

            ok, enc = cv2.imencode(".jpg", cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if ok:
                jpeg_bytes = enc.tobytes()
                with self.frame_event:
                    self.latest_jpeg = jpeg_bytes
                    self.frame_event.notify_all()

            elapsed = time.perf_counter() - t0
            inst_fps = 1.0 / max(elapsed, 1e-4)
            self.fps = inst_fps if self.fps == 0 else (0.85 * self.fps + 0.15 * inst_fps)
            sleep_s = frame_dt - elapsed
            if sleep_s > 0:
                time.sleep(sleep_s)

    def status(self) -> dict:
        with self.lock:
            pos = self.robot.base_pose(self.data)[:3].tolist()
            cmd = self.command.tolist()
            msg = self.message
        return {
            "scene": Path(self.config_name).stem,
            "fps": float(self.fps),
            "pos": pos,
            "cmd": cmd,
            "message": msg,
            "save_data": self.data_collector is not None,
        }


def make_handler(engine: SimEngine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/status":
                body = json.dumps(engine.status()).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/stream":
                self.send_response(HTTPStatus.OK)
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while engine.running:
                        with engine.frame_event:
                            engine.frame_event.wait(timeout=1.0)
                            frame = engine.latest_jpeg
                        if frame is None:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(frame)}\r\n\r\n".encode("ascii"))
                        self.wfile.write(frame)
                        self.wfile.write(b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            if self.path == "/api/keys":
                with engine.lock:
                    engine.keys = set(payload.get("keys", []))
            elif self.path == "/api/action":
                engine.handle_action(str(payload.get("action", "")))
            self.send_response(HTTPStatus.NO_CONTENT)
            self.end_headers()

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=os.environ.get("LAB_CONFIG", "configs/go2_lab_b0.json"))
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--save_data", action="store_true")
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--prompt", type=str, default="Navigate the reconstructed scene")
    args = parser.parse_args()

    engine = SimEngine(args)
    sim_thread = threading.Thread(target=engine.loop, daemon=True)
    sim_thread.start()

    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"WEB_SIM_READY http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.running = False
        if engine.data_collector is not None:
            engine.data_collector.cleanup()
        server.server_close()


if __name__ == "__main__":
    main()
