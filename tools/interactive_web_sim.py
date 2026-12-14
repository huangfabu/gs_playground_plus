"""GPU-accelerated live interactive 3DGS + MotrixSim simulator via local Web UI.

Supports two live-switchable embodied modes in the reconstructed 3DGS lab scene:
  - go2 : Unitree Go2 quadruped locomotion & navigation (with --save_data support)
  - arm : Franka Emika Panda + Robotiq 2F-85 manipulation (Cartesian IK teleop,
          7-DOF joint/gripper sliders, 16-episode trajectory replay, and live
          closed-loop ACT visuomotor policy takeover with V1 / V4 switching)
"""
from __future__ import annotations

import argparse
import gc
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
_cur_path = os.environ.get("PATH", "")
for _bin_dir in ("/usr/local/cuda-12.8/bin", "/usr/local/cuda/bin", str(ROOT / ".venv/bin")):
    if Path(_bin_dir).exists() and _bin_dir not in _cur_path.split(os.pathsep):
        _cur_path = _bin_dir + os.pathsep + _cur_path
os.environ["PATH"] = _cur_path
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".runtime-cache"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".runtime-cache/matplotlib"))
os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(ROOT / ".runtime-cache/torch_extensions"))
os.environ.setdefault("MAX_JOBS", "4")

sys.path.insert(0, str(ROOT / "demo/navigation"))
sys.path.insert(0, str(ROOT / "tools"))

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch
if "TORCH_CUDA_ARCH_LIST" not in os.environ:
    if torch.cuda.is_available():
        _cc_maj, _cc_min = torch.cuda.get_device_capability(0)
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{_cc_maj}.{_cc_min}"
    else:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "8.6"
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
<title>GS-Playground Plus · 3DGS 实时具身仿真（机器狗 / 机械臂）</title>
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --green: #22c55e;
    --amber: #f59e0b;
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
  .title-group { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
  .title { font-size: 16px; font-weight: 700; display: flex; align-items: center; gap: 8px; }
  .badge {
    font-size: 12px;
    padding: 2px 8px;
    border-radius: 999px;
    background: rgba(56, 189, 248, 0.18);
    color: var(--accent);
    border: 1px solid rgba(56, 189, 248, 0.35);
  }
  .mode-tabs {
    display: inline-flex;
    background: #0f172a;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 3px;
    gap: 4px;
  }
  .mode-tabs button {
    border: none;
    background: transparent;
    padding: 5px 12px;
    border-radius: 6px;
    font-size: 13px;
    color: var(--muted);
  }
  .mode-tabs button.active {
    background: #0284c7;
    color: #fff;
    font-weight: 600;
  }
  .stats {
    display: flex;
    gap: 14px;
    font-family: ui-monospace, Consolas, monospace;
    font-size: 12.5px;
    color: var(--muted);
    flex-wrap: wrap;
  }
  .stats b { color: var(--text); }
  main {
    flex: 1;
    display: grid;
    grid-template-columns: 1fr 315px;
    gap: 14px;
    padding: 14px 18px;
    align-items: start;
  }
  @media (max-width: 1020px) {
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
  #switching-overlay {
    position: absolute;
    inset: 0;
    background: rgba(2, 6, 23, 0.78);
    display: none;
    align-items: center;
    justify-content: center;
    font-size: 16px;
    font-weight: 600;
    color: var(--accent);
    backdrop-filter: blur(4px);
  }
  .sidebar {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px;
    display: flex;
    flex-direction: column;
    gap: 13px;
    max-height: calc(100vh - 82px);
    overflow-y: auto;
  }
  h3 {
    margin: 0 0 8px 0;
    font-size: 12.5px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--accent);
  }
  .btn-row { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
  button, select {
    background: #334155;
    color: var(--text);
    border: 1px solid #475569;
    border-radius: 7px;
    padding: 7px 10px;
    font-size: 12.5px;
    cursor: pointer;
    transition: background 0.12s, border-color 0.12s;
  }
  button:hover { background: #475569; }
  button.active {
    background: #0284c7;
    border-color: #38bdf8;
    font-weight: 600;
  }
  button.accent-green { background: #15803d; border-color: #22c55e; }
  button.accent-green:hover { background: #166534; }
  button.accent-amber { background: #b45309; border-color: #f59e0b; }
  button.accent-cyan { background: #0369a1; border-color: #38bdf8; font-weight: 600; }
  button.accent-cyan:hover { background: #0284c7; }
  button.accent-red { background: #b91c1c; border-color: #f87171; font-weight: 600; }
  button.accent-red:hover { background: #991b1b; }
  .policy-card {
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(56, 189, 248, 0.35);
    border-radius: 9px;
    padding: 10px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .policy-card select { width: 100%; font-weight: 600; }
  .policy-meta {
    display: flex;
    justify-content: space-between;
    font-size: 11.5px;
    font-family: ui-monospace, Consolas, monospace;
    color: var(--muted);
  }
  .policy-progress {
    font-size: 12px;
    padding: 5px 8px;
    border-radius: 6px;
    background: #0f172a;
    border: 1px solid var(--border);
    color: var(--text);
  }
  .policy-progress.running { border-color: #38bdf8; color: #7dd3fc; }
  .policy-progress.success { border-color: #22c55e; color: #86efac; }
  .policy-progress.failed { border-color: #f87171; color: #fca5a5; }
  .history-wrap {
    margin-top: 2px;
    max-height: 125px;
    overflow-y: auto;
    border-top: 1px solid var(--border);
    padding-top: 6px;
  }
  .history-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 11px;
    color: var(--muted);
    margin-bottom: 4px;
  }
  .history-head button {
    padding: 2px 6px;
    font-size: 11px;
  }
  .history-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 11px;
    font-family: ui-monospace, Consolas, monospace;
  }
  .history-table td {
    padding: 2px 3px;
    border-bottom: 1px solid rgba(51, 65, 85, 0.5);
  }
  .history-ok { color: #4ade80; font-weight: 600; }
  .history-fail { color: #f87171; font-weight: 600; }
  .pad {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 6px;
  }
  .pad button { padding: 10px 5px; font-weight: 600; }
  .pad button.pressed { background: var(--green); border-color: #86efac; color: #052e16; }
  .slider-list { display: flex; flex-direction: column; gap: 5px; }
  .slider-row {
    display: grid;
    grid-template-columns: 36px 1fr 44px;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    font-family: ui-monospace, Consolas, monospace;
  }
  .slider-row input[type=range] { width: 100%; accent-color: var(--accent); cursor: pointer; }
  .help {
    font-size: 12px;
    line-height: 1.6;
    color: var(--muted);
  }
  kbd {
    background: #0f172a;
    border: 1px solid #475569;
    border-radius: 4px;
    padding: 1px 5px;
    font-family: ui-monospace, Consolas, monospace;
    font-size: 11px;
    color: var(--text);
  }
</style>
</head>
<body>
<header>
  <div class="title-group">
    <div class="title">
      <span>GS-Playground Plus · 3DGS 实时仿真</span>
      <span class="badge" id="scene-badge">loading...</span>
    </div>
    <div class="mode-tabs">
      <button id="tab-go2" class="active" onclick="switchRobotMode('go2')">🐕 Go2 四足导航</button>
      <button id="tab-arm" onclick="switchRobotMode('arm')">🦾 Franka 机械臂操作</button>
    </div>
  </div>
  <div class="stats">
    <span>FPS: <b id="st-fps">--</b></span>
    <span><span id="st-pos-label">位置</span>: <b id="st-pos">--</b></span>
    <span><span id="st-cmd-label">指令</span>: <b id="st-cmd">--</b></span>
    <span>状态: <b id="st-msg" style="color:#4ade80">就绪</b></span>
  </div>
</header>
<main>
  <div class="viewport-wrap">
    <img id="stream" src="/stream" alt="3DGS Live Stream" />
    <div id="switching-overlay">正在切换具身形态并加载 3DGS 资产（约 3 秒）...</div>
  </div>

  <!-- Go2 Sidebar -->
  <aside class="sidebar" id="panel-go2">
    <div>
      <h3>视角切换（快捷键 1 / 2 / 3）</h3>
      <div class="btn-row">
        <button id="go2-m-dual" class="active" onclick="setViewMode('dual')">1 三视角</button>
        <button id="go2-m-follow" onclick="setViewMode('follow')">2 跟随视角</button>
        <button id="go2-m-head" onclick="setViewMode('head')">3 狗头视角</button>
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
    </div>
  </aside>

  <!-- Franka Arm Sidebar -->
  <aside class="sidebar" id="panel-arm" style="display:none">
    <div>
      <h3>视角切换（快捷键 1 / 2 / 3）</h3>
      <div class="btn-row">
        <button id="arm-m-dual" class="active" onclick="setViewMode('dual')">1 三视角</button>
        <button id="arm-m-lab" onclick="setViewMode('lab')">2 全景环视</button>
        <button id="arm-m-wrist" onclick="setViewMode('wrist')">3 腕部相机</button>
      </div>
    </div>
    <div class="policy-card">
      <h3 style="margin-bottom:2px;">🤖 ACT 端到端策略接管（V1 / V4 对比）</h3>
      <select id="sel-policy" onchange="selectPolicy(this.value)">
        <option value="">正在检测 ACT 权重...</option>
      </select>
      <div class="btn-row">
        <button id="btn-policy" class="accent-cyan" style="flex:1;" onclick="sendAction('toggle_policy')">▶ 启动 ACT 自动挂杯 (P)</button>
      </div>
      <div class="btn-row">
        <button style="flex:1;" onclick="sendAction('random_cup_reset')">🎲 随机杯位</button>
        <button style="flex:1;" onclick="sendAction('same_cup_reset')">🔁 同杯位重置</button>
      </div>
      <div class="policy-meta">
        <span>杯位: <b id="st-cup-xy">--</b></span>
        <span>推理: <b id="st-infer-ms">--</b></span>
      </div>
      <div id="policy-progress" class="policy-progress">待机 · 选好策略后一键启动</div>
      <div id="policy-history-wrap" class="history-wrap" style="display:none;">
        <div class="history-head">
          <span>最近对比记录（同杯位可直观对比 V1 vs V4）</span>
          <button onclick="sendAction('clear_policy_history')">清空</button>
        </div>
        <table class="history-table"><tbody id="policy-history-body"></tbody></table>
      </div>
    </div>
    <div>
      <h3>全景相机 360° 环视控制（围绕杯架旋转）</h3>
      <div class="pad">
        <button data-key="KeyJ">↺ J 左旋</button>
        <button data-key="KeyI">🔍 I 拉近</button>
        <button data-key="KeyL">↻ L 右旋</button>
        <button data-key="KeyU">⬆ U 抬高</button>
        <button data-key="KeyK">🔎 K 拉远</button>
        <button data-key="KeyO">⬇ O 压低</button>
      </div>
    </div>
    <div>
      <h3>机械臂末端实时物理操控（IK）</h3>
      <div class="pad">
        <button data-key="KeyQ">⬆ Q 上升</button>
        <button data-key="KeyW">↑ W 向前</button>
        <button data-key="KeyE">⬇ E 下降</button>
        <button data-key="KeyA">← A 向左</button>
        <button data-key="KeyS">↓ S 向后</button>
        <button data-key="KeyD">→ D 向右</button>
        <button data-key="KeyZ">↺ Z 腕左旋</button>
        <button id="btn-grip" class="accent-green" onclick="sendAction('toggle_gripper')">F 夹爪闭合</button>
        <button data-key="KeyX">↻ X 腕右旋</button>
      </div>
    </div>
    <div>
      <h3>挂漱口杯专家轨迹自动演示</h3>
      <div class="btn-row">
        <button id="btn-replay" class="accent-amber" onclick="sendAction('toggle_replay')">▶ 播放挂杯演示</button>
        <select id="sel-ep" onchange="selectEpisode(this.value)"></select>
      </div>
      <div class="btn-row" style="margin-top:6px;">
        <button onclick="sendAction('reset_arm')">Space 重置臂与杯子</button>
        <button onclick="sendAction('reset_camera')">B 复位全景相机</button>
      </div>
    </div>
    <div>
      <h3>7 关节 & 夹爪精调滑块</h3>
      <div class="slider-list" id="joint-sliders"></div>
    </div>
    <div class="help">
      <div><b>策略对比：</b>先点「🎲 随机杯位」→ 选 V1 启动 → 切换 V4 点「🔁 同杯位重置」→ 再按 <kbd>P</kbd> 启动，同初始杯位直观看差异</div>
      <div><b>末端操控：</b><kbd>W</kbd>/<kbd>S</kbd> 前后，<kbd>A</kbd>/<kbd>D</kbd> 左右，<kbd>Q</kbd>/<kbd>E</kbd> 升降，<kbd>Z</kbd>/<kbd>X</kbd> 旋转，<kbd>F</kbd> 抓/放杯子</div>
      <div><b>全景相机环视：</b><kbd>J</kbd>/<kbd>L</kbd>（或 <kbd>[</kbd>/<kbd>]</kbd>）左右 360° 旋转，<kbd>I</kbd>/<kbd>K</kbd> 拉近拉远，<kbd>U</kbd>/<kbd>O</kbd> 抬高/压低，<kbd>B</kbd> 复位</div>
      <div style="margin-top:4px;color:#38bdf8;">提示：策略或演示运行中按任意操控键或拖滑块，立即无缝接管为实时物理操控。</div>
    </div>
  </aside>
</main>
<script>
let currentMode = "go2";
let switching = false;
let draggingSlider = false;
let policyCatalogSig = "";
let policyHistorySig = "";
const held = new Set();
const trackCodes = new Set([
  "KeyW","KeyS","KeyA","KeyD",
  "ArrowUp","ArrowDown","ArrowLeft","ArrowRight",
  "KeyI","KeyK","KeyJ","KeyL","KeyQ","KeyE","KeyU","KeyO","KeyT","KeyG","KeyZ","KeyX",
  "BracketLeft","BracketRight"
]);

const jointLimits = [
  [-2.89, 2.89], [-1.76, 1.76], [-2.89, 2.89], [-3.07, -0.07],
  [-2.89, 2.89], [-0.01, 3.75], [-2.89, 2.89]
];

function initArmControls() {
  const sel = document.getElementById("sel-ep");
  sel.innerHTML = "";
  for (let i = 0; i < 16; i++) {
    const opt = document.createElement("option");
    opt.value = i;
    opt.textContent = "轨迹 #" + i;
    sel.appendChild(opt);
  }
  const box = document.getElementById("joint-sliders");
  box.innerHTML = "";
  for (let i = 0; i < 7; i++) {
    const [lo, hi] = jointLimits[i];
    const row = document.createElement("div");
    row.className = "slider-row";
    row.innerHTML = `<span>J${i+1}</span><input id="sl-j${i}" type="range" min="${lo}" max="${hi}" step="0.01" value="0" /><span id="sv-j${i}">0.00</span>`;
    const inp = row.querySelector("input");
    inp.addEventListener("mousedown", () => draggingSlider = true);
    inp.addEventListener("mouseup", () => draggingSlider = false);
    inp.addEventListener("input", sendSliders);
    box.appendChild(row);
  }
  const grow = document.createElement("div");
  grow.className = "slider-row";
  grow.innerHTML = `<span>夹爪</span><input id="sl-grip" type="range" min="0" max="0.82" step="0.01" value="0" /><span id="sv-grip">0.00</span>`;
  const ginp = grow.querySelector("input");
  ginp.addEventListener("mousedown", () => draggingSlider = true);
  ginp.addEventListener("mouseup", () => draggingSlider = false);
  ginp.addEventListener("input", sendSliders);
  box.appendChild(grow);
}
initArmControls();

function sendSliders() {
  const joints = [];
  for (let i = 0; i < 7; i++) {
    const v = parseFloat(document.getElementById("sl-j" + i).value);
    document.getElementById("sv-j" + i).textContent = v.toFixed(2);
    joints.push(v);
  }
  const grip = parseFloat(document.getElementById("sl-grip").value);
  document.getElementById("sv-grip").textContent = grip.toFixed(2);
  fetch("/api/arm_joints", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({joints, gripper: grip})
  }).catch(() => {});
}

function applyModeUI(mode) {
  currentMode = mode;
  document.getElementById("tab-go2").classList.toggle("active", mode === "go2");
  document.getElementById("tab-arm").classList.toggle("active", mode === "arm");
  document.getElementById("panel-go2").style.display = mode === "go2" ? "flex" : "none";
  document.getElementById("panel-arm").style.display = mode === "arm" ? "flex" : "none";
  document.getElementById("st-pos-label").textContent = mode === "go2" ? "狗位置" : "末端XYZ";
  document.getElementById("st-cmd-label").textContent = mode === "go2" ? "速度[vx,vy,wz]" : "夹爪";
}

function switchRobotMode(mode) {
  if (switching || mode === currentMode) return;
  switching = true;
  held.clear();
  document.getElementById("switching-overlay").style.display = "flex";
  fetch("/api/switch_mode", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({mode})
  }).then(r => r.json()).then(res => {
    applyModeUI(res.mode);
    // Reset view mode active pills to dual
    setViewMode("dual");
    // Reconnect MJPEG stream cleanly
    document.getElementById("stream").src = "/stream?t=" + Date.now();
  }).catch(() => {}).finally(() => {
    switching = false;
    document.getElementById("switching-overlay").style.display = "none";
  });
}

function syncKeys() {
  document.querySelectorAll(".pad button[data-key]").forEach(btn => {
    const k = btn.dataset.key;
    const active = held.has(k) || (k === "KeyW" && held.has("ArrowUp")) || (k === "KeyS" && held.has("ArrowDown"))
      || (currentMode === "arm" && ((k === "KeyA" && held.has("ArrowLeft")) || (k === "KeyD" && held.has("ArrowRight"))));
    btn.classList.toggle("pressed", active);
  });
  fetch("/api/keys", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({keys: Array.from(held)})
  }).catch(() => {});
}

function sendAction(action, extra) {
  fetch("/api/action", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(Object.assign({action}, extra || {}))
  }).catch(() => {});
}

function selectEpisode(ep) {
  sendAction("select_episode", {episode: parseInt(ep, 10)});
}

function selectPolicy(pid) {
  if (!pid) return;
  document.getElementById("policy-progress").textContent = "正在加载所选 ACT 权重...";
  sendAction("select_policy", {policy_id: pid});
}

function setViewMode(mode) {
  if (currentMode === "go2") {
    ["dual", "follow", "head"].forEach(m => {
      const el = document.getElementById("go2-m-" + m);
      if (el) el.classList.toggle("active", m === mode);
    });
  } else {
    ["dual", "lab", "wrist"].forEach(m => {
      const el = document.getElementById("arm-m-" + m);
      if (el) el.classList.toggle("active", m === mode);
    });
  }
  sendAction("mode_" + mode);
}

window.addEventListener("keydown", e => {
  if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "SELECT")) return;
  if (e.code === "Digit1") { setViewMode("dual"); return; }
  if (e.code === "Digit2") { setViewMode(currentMode === "go2" ? "follow" : "lab"); return; }
  if (e.code === "Digit3") { setViewMode(currentMode === "go2" ? "head" : "wrist"); return; }
  if (e.code === "Space") { e.preventDefault(); sendAction(currentMode === "go2" ? "reset_robot" : "reset_arm"); return; }
  if (e.code === "KeyB") { sendAction("reset_camera"); return; }
  if (e.code === "KeyR" && currentMode === "go2") { sendAction("save_episode"); return; }
  if (e.code === "KeyF" && currentMode === "arm") { sendAction("toggle_gripper"); return; }
  if (e.code === "KeyP" && currentMode === "arm") { sendAction("toggle_policy"); return; }
  if (trackCodes.has(e.code)) {
    e.preventDefault();
    if (!held.has(e.code)) {
      held.add(e.code);
      syncKeys();
    }
  }
});

window.addEventListener("keyup", e => {
  if (held.delete(e.code)) syncKeys();
});

window.addEventListener("blur", () => {
  if (held.size > 0) {
    held.clear();
    syncKeys();
  }
});

document.querySelectorAll(".pad button[data-key]").forEach(btn => {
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
  if (switching) return;
  fetch("/api/status").then(r => r.json()).then(s => {
    if (s.mode && s.mode !== currentMode) applyModeUI(s.mode);
    document.getElementById("scene-badge").textContent = s.scene;
    document.getElementById("st-fps").textContent = s.fps.toFixed(1);
    document.getElementById("st-pos").textContent = s.pos.map(v => v.toFixed(2)).join(", ");
    document.getElementById("st-msg").textContent = s.message;
    if (s.mode === "go2") {
      document.getElementById("st-cmd").textContent = s.cmd.map(v => v.toFixed(1)).join(", ");
      if (s.save_data) document.getElementById("btn-save").style.display = "inline-block";
    } else if (s.mode === "arm") {
      const g = s.gripper || 0;
      document.getElementById("st-cmd").textContent = g > 0.4 ? `闭合 (${g.toFixed(2)})` : `张开 (${g.toFixed(2)})`;
      document.getElementById("btn-grip").textContent = g > 0.4 ? "F 松开夹爪" : "F 闭合抓取";
      document.getElementById("btn-replay").textContent = s.replay_playing ? "⏸ 暂停演示" : "▶ 播放挂杯演示";

      // Update ACT policy selector, progress and V1/V4 comparison history
      const policies = s.policies || [];
      const sig = policies.map(p => p.id + ":" + p.label).join("|");
      const selPol = document.getElementById("sel-policy");
      const btnPol = document.getElementById("btn-policy");
      if (sig !== policyCatalogSig) {
        policyCatalogSig = sig;
        selPol.innerHTML = "";
        if (policies.length === 0) {
          const opt = document.createElement("option");
          opt.value = "";
          opt.textContent = "未检测到 ACT 权重（checkpoints/arm_*/best.pt）";
          selPol.appendChild(opt);
        } else {
          policies.forEach(p => {
            const opt = document.createElement("option");
            opt.value = p.id;
            opt.textContent = p.label;
            selPol.appendChild(opt);
          });
        }
      }
      if (s.policy_active_id && document.activeElement !== selPol) {
        selPol.value = s.policy_active_id;
      }
      btnPol.disabled = policies.length === 0;
      if (s.policy_running) {
        btnPol.textContent = "⏹ 停止 ACT 接管 (P)";
        btnPol.className = "accent-red";
      } else {
        btnPol.textContent = "▶ 启动 ACT 自动挂杯 (P)";
        btnPol.className = "accent-cyan";
      }
      if (s.cup_xy && s.cup_xy.length === 2) {
        document.getElementById("st-cup-xy").textContent = `(${s.cup_xy[0].toFixed(3)}, ${s.cup_xy[1] >= 0 ? "+" : ""}${s.cup_xy[1].toFixed(3)})`;
      }
      document.getElementById("st-infer-ms").textContent = s.policy_infer_ms > 0 ? `${s.policy_infer_ms.toFixed(1)} ms` : "--";

      const prog = document.getElementById("policy-progress");
      const pState = s.policy_state || "idle";
      prog.className = "policy-progress" + (pState !== "idle" ? (" " + pState) : "");
      if (pState === "running") {
        const sec = (s.policy_step / 25.0).toFixed(1);
        prog.textContent = `🤖 闭环执行中：第 ${s.policy_step}/${s.policy_max_steps} 步 (${sec}s)`;
      } else if (pState === "success") {
        prog.textContent = `✅ 挂杯成功（${s.policy_step} 步 / ${(s.policy_step / 25.0).toFixed(1)}s）`;
      } else if (pState === "failed") {
        prog.textContent = `❌ 本次未挂稳（${s.policy_step} 步），可切换策略同杯位复测`;
      } else {
        prog.textContent = policies.length > 0 ? "待机 · 点「启动 ACT」自动抓杯并挂钩" : "未找到权重文件";
      }

      const hist = s.policy_history || [];
      const hSig = JSON.stringify(hist);
      if (hSig !== policyHistorySig) {
        policyHistorySig = hSig;
        const wrap = document.getElementById("policy-history-wrap");
        const tbody = document.getElementById("policy-history-body");
        wrap.style.display = hist.length > 0 ? "block" : "none";
        tbody.innerHTML = hist.map(h => {
          const cls = h.success ? "history-ok" : "history-fail";
          const icon = h.success ? "✅" : "❌";
          const xy = `(${h.cup_xy[0].toFixed(2)},${h.cup_xy[1] >= 0 ? "+" : ""}${h.cup_xy[1].toFixed(2)})`;
          return `<tr><td><b>${h.policy_id}</b></td><td>${xy}</td><td class="${cls}">${icon} ${h.reason_zh}</td><td>${h.steps}步</td></tr>`;
        }).join("");
      }

      if (!draggingSlider && s.joints && s.joints.length === 7) {
        for (let i = 0; i < 7; i++) {
          document.getElementById("sl-j" + i).value = s.joints[i];
          document.getElementById("sv-j" + i).textContent = s.joints[i].toFixed(2);
        }
        document.getElementById("sl-grip").value = g;
        document.getElementById("sv-grip").textContent = g.toFixed(2);
      }
    }
  }).catch(() => {});
}, 250);
</script>
</body>
</html>
"""


class SimEngine:
    def __init__(self, args):
        self.args = args
        self.mode = "go2"
        self.config_name = args.config
        self.config = load_config(args.config)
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

        print(f"Loading Go2 3DGS assets ({len(gaussians)} parts)...", flush=True)
        self.gs = GSRendererMotrixSim(gaussians, self.model)
        apply_gaussian_links(self.gs, self.model, rlinks)
        print("Go2 3DGS renderer ready.", flush=True)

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

    def handle_action(self, action: str, payload: dict | None = None):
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
            "mode": "go2",
            "scene": Path(self.config_name).stem,
            "fps": float(self.fps),
            "pos": pos,
            "cmd": cmd,
            "message": msg,
            "save_data": self.data_collector is not None,
        }

    def cleanup(self):
        self.running = False
        if self.data_collector is not None:
            self.data_collector.cleanup()


class EngineManager:
    """Manages active simulation engine (Go2 or Franka Arm) with clean GPU handoff."""

    def __init__(self, args):
        self.args = args
        self.switch_lock = threading.Lock()
        self.engine = None
        self.thread = None
        self.switch_to(args.mode)

    def _stop_current(self):
        if self.engine is not None:
            self.engine.cleanup()
            with self.engine.frame_event:
                self.engine.frame_event.notify_all()
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=3.0)
        self.engine = None
        self.thread = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def switch_to(self, mode: str) -> str:
        mode = "arm" if mode == "arm" else "go2"
        with self.switch_lock:
            if self.engine is not None and self.engine.mode == mode:
                return mode
            self._stop_current()
            if mode == "arm":
                from arm_sim_engine import ArmSimEngine
                eng = ArmSimEngine(self.args)
            else:
                eng = SimEngine(self.args)
            self.engine = eng
            self.thread = threading.Thread(target=eng.loop, daemon=True)
            self.thread.start()
            return mode

    def shutdown(self):
        with self.switch_lock:
            self._stop_current()


def make_handler(manager: EngineManager):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/status":
                eng = manager.engine
                data = eng.status() if eng is not None else {"mode": "loading", "scene": "switching...", "fps": 0.0, "pos": [0, 0, 0], "cmd": [0, 0, 0], "message": "切换中"}
                body = json.dumps(data).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/snapshot.jpg":
                eng = manager.engine
                frame = eng.latest_jpeg if eng is not None else None
                if frame is None:
                    self.send_error(HTTPStatus.SERVICE_UNAVAILABLE)
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(frame)))
                self.end_headers()
                self.wfile.write(frame)
            elif path == "/stream":
                self.send_response(HTTPStatus.OK)
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        eng = manager.engine
                        if eng is None:
                            time.sleep(0.1)
                            continue
                        if not eng.running:
                            time.sleep(0.05)
                            continue
                        with eng.frame_event:
                            eng.frame_event.wait(timeout=0.5)
                            frame = eng.latest_jpeg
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
            if self.path == "/api/switch_mode":
                new_mode = manager.switch_to(str(payload.get("mode", "go2")))
                body = json.dumps({"mode": new_mode}).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            eng = manager.engine
            if eng is not None:
                if self.path == "/api/keys":
                    with eng.lock:
                        eng.keys = set(payload.get("keys", []))
                elif self.path == "/api/action":
                    eng.handle_action(str(payload.get("action", "")), payload)
                elif self.path == "/api/arm_joints" and hasattr(eng, "set_joints"):
                    eng.set_joints(payload.get("joints"), payload.get("gripper"))
            self.send_response(HTTPStatus.NO_CONTENT)
            self.end_headers()

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=os.environ.get("LAB_CONFIG", "configs/go2_lab_b0.json"))
    parser.add_argument("--mode", choices=["go2", "arm"], default="go2")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--save_data", action="store_true")
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--prompt", type=str, default="Navigate the reconstructed scene")
    parser.add_argument("--policy_ckpt", type=str, default=None, help="Optional ACT checkpoint (.pt) for Franka arm mode")
    parser.add_argument(
        "--policy_mode",
        choices=["chunk", "adaptive_chunk", "temporal_ensemble", "hybrid"],
        default="chunk",
        help="ACT online inference mode",
    )
    parser.add_argument("--replan_steps", type=int, default=8, help="ACT chunk replan steps")
    parser.add_argument("--ensemble_k", type=float, default=0.01, help="ACT temporal ensemble decay k")
    args = parser.parse_args()

    manager = EngineManager(args)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(manager))
    print(f"WEB_SIM_READY http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        manager.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
