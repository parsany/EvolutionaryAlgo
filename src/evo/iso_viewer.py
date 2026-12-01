"""Standalone orthographic isometric checkered-floor Three.js viewer for multi-creature evolution."""

from __future__ import annotations

import asyncio
import json
import threading
import webbrowser
from dataclasses import dataclass
from http import HTTPStatus
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import websockets

_HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>EvolutionaryAlgo — Isometric Viewer</title>
  <style>
    html, body { margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden; background: #f8fafc; font-family: system-ui, -apple-system, sans-serif; }
    #hud {
      position: fixed; top: 14px; left: 14px; z-index: 10;
      background: rgba(255, 255, 255, 0.92); border: 1px solid #cbd5e1;
      border-radius: 10px; padding: 12px 16px; color: #0f172a;
      box-shadow: 0 4px 16px rgba(15, 23, 42, 0.08); min-width: 240px;
    }
    #hud h1 { margin: 0 0 6px 0; font-size: 15px; font-weight: 700; }
    .row { display: flex; justify-content: space-between; font-size: 13px; margin: 3px 0; color: #334155; }
    .val { font-weight: 600; color: #0f172a; font-variant-numeric: tabular-nums; }
    .legend { display: flex; gap: 12px; margin-top: 8px; font-size: 12px; }
    .dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 4px; }
    .controls { margin-top: 10px; padding-top: 8px; border-top: 1px solid #e2e8f0; display: flex; flex-direction: column; gap: 6px; }
    .ctrl-row { display: flex; align-items: center; justify-content: space-between; gap: 8px; font-size: 12px; color: #334155; }
    .ctrl-row input[type=range] { flex: 1; accent-color: #22c55e; }
    .ctrl-row input[type=number] { width: 64px; padding: 2px 6px; border: 1px solid #cbd5e1; border-radius: 6px; font-size: 12px; }
    .btn-row { display: flex; gap: 6px; margin-top: 2px; }
    button { flex: 1; padding: 5px 8px; border: 1px solid #cbd5e1; border-radius: 6px; background: #f1f5f9; color: #0f172a; font-size: 12px; font-weight: 600; cursor: pointer; }
    button:hover { background: #e2e8f0; }
  </style>
  <script type="importmap">
  {
    "imports": {
      "three": "https://unpkg.com/three@0.170.0/build/three.module.js",
      "three/addons/": "https://unpkg.com/three@0.170.0/examples/jsm/"
    }
  }
  </script>
</head>
<body>
  <div id="hud">
    <h1 id="title">EvolutionaryAlgo (Isometric)</h1>
    <div class="row"><span>Generation</span><span class="val" id="gen">0</span></div>
    <div class="row"><span>Step</span><span class="val" id="step">0</span></div>
    <div class="row"><span>Best Fitness</span><span class="val" id="best">0.00</span></div>
    <div class="row"><span>Mean Fitness</span><span class="val" id="mean">0.00</span></div>
    <div class="legend">
      <span><span class="dot" style="background:#22c55e;"></span>Top 50% (Survivors)</span>
      <span><span class="dot" style="background:#a855f7;"></span>Bottom 50% (Mutated)</span>
    </div>
    <div class="controls">
      <div class="ctrl-row">
        <span>Speed</span>
        <input id="speedSlider" type="range" min="1" max="20" step="1" value="1" />
        <span class="val" id="speedVal">1x</span>
      </div>
      <div class="ctrl-row">
        <span>Steps / Gen</span>
        <input id="stepsInput" type="number" min="30" max="1000" step="30" value="240" />
      </div>
      <div class="btn-row">
        <button id="pauseBtn" type="button">Pause</button>
        <button id="skipBtn" type="button">Next Gen</button>
      </div>
    </div>
  </div>
  <script type="module">
    import * as THREE from 'three';
    import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

    THREE.Object3D.DEFAULT_UP.set(0, 0, 1);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#f8fafc');

    const aspect = window.innerWidth / window.innerHeight;
    const frustum = 9.5;
    const camera = new THREE.OrthographicCamera(
      -frustum * aspect, frustum * aspect, frustum, -frustum, 0.1, 200
    );
    camera.position.set(14, -14, 12);
    camera.lookAt(0, 0, 0);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.shadowMap.enabled = true;
    document.body.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.set(0, 0, 0);
    controls.update();

    scene.add(new THREE.AmbientLight('#ffffff', 0.7));
    const dir = new THREE.DirectionalLight('#ffffff', 1.1);
    dir.position.set(10, -10, 16);
    dir.castShadow = true;
    dir.shadow.mapSize.set(2048, 2048);
    dir.shadow.camera.left = -20; dir.shadow.camera.right = 20;
    dir.shadow.camera.top = 20; dir.shadow.camera.bottom = -20;
    scene.add(dir);

    // Procedural purple-and-white checkered floor
    const c = document.createElement('canvas');
    c.width = 256; c.height = 256;
    const ctx = c.getContext('2d');
    ctx.fillStyle = '#ffffff'; ctx.fillRect(0, 0, 256, 256);
    ctx.fillStyle = '#d8b4fe';
    ctx.fillRect(0, 0, 128, 128); ctx.fillRect(128, 128, 128, 128);
    const tex = new THREE.CanvasTexture(c);
    tex.wrapS = THREE.RepeatWrapping; tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(30, 30);
    const floor = new THREE.Mesh(
      new THREE.PlaneGeometry(80, 80),
      new THREE.MeshStandardMaterial({ map: tex, roughness: 0.85 })
    );
    floor.receiveShadow = true;
    scene.add(floor);

    let meshGroups = [];
    const matSurvivor = new THREE.MeshStandardMaterial({ color: '#22c55e', roughness: 0.45 });
    const matMutant = new THREE.MeshStandardMaterial({ color: '#a855f7', roughness: 0.45 });
    const matNeutral = new THREE.MeshStandardMaterial({ color: '#e2e8f0', roughness: 0.55 });

    function clearCreatures() {
      for (const cg of meshGroups) {
        for (const m of cg.meshes) m.geometry.dispose();
        scene.remove(cg.group);
      }
      meshGroups = [];
    }

    function buildCreatures(meta) {
      clearCreatures();
      for (const cr of meta.creatures) {
        const group = new THREE.Group();
        const meshes = [];
        for (let i = 0; i < cr.boxes.length; i++) {
          const [hx, hy, hz] = cr.boxes[i];
          const geo = new THREE.BoxGeometry(hx * 2, hy * 2, hz * 2);
          const mat = i === 0 ? (cr.survivor ? matSurvivor : matMutant) : matNeutral;
          const m = new THREE.Mesh(geo, mat);
          m.castShadow = true;
          group.add(m);
          meshes.push(m);
        }
        scene.add(group);
        meshGroups.push({ group, meshes, offset: cr.offset });
      }
    }

    const wsProto = location.protocol === 'https:' ? 'wss://' : 'ws://';
    const ws = new WebSocket(wsProto + location.host + '/ws');
    const speedSlider = document.getElementById('speedSlider');
    const speedVal = document.getElementById('speedVal');
    const stepsInput = document.getElementById('stepsInput');
    const pauseBtn = document.getElementById('pauseBtn');
    const skipBtn = document.getElementById('skipBtn');
    let isPaused = false;

    speedSlider.addEventListener('input', () => {
      const v = Number(speedSlider.value);
      speedVal.textContent = v + 'x';
      if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ cmd: 'set_speed', speed: v }));
    });
    stepsInput.addEventListener('change', () => {
      const v = Math.max(30, Math.min(1000, Number(stepsInput.value) || 240));
      stepsInput.value = String(v);
      if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ cmd: 'set_steps', steps: v }));
    });
    pauseBtn.addEventListener('click', () => {
      isPaused = !isPaused;
      pauseBtn.textContent = isPaused ? 'Resume' : 'Pause';
      if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ cmd: 'set_paused', paused: isPaused }));
    });
    skipBtn.addEventListener('click', () => {
      if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ cmd: 'next_gen' }));
    });

    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === 'scene') {
        buildCreatures(msg);
      } else if (msg.type === 'frame') {
        document.getElementById('gen').textContent = msg.gen;
        document.getElementById('step').textContent = msg.step;
        document.getElementById('best').textContent = msg.best.toFixed(3);
        document.getElementById('mean').textContent = msg.mean.toFixed(3);
        for (let ci = 0; ci < msg.poses.length && ci < meshGroups.length; ci++) {
          const cg = meshGroups[ci];
          const [ox, oy, oz] = cg.offset;
          const bodies = msg.poses[ci];
          for (let bi = 0; bi < bodies.length && bi < cg.meshes.length; bi++) {
            const [px, py, pz, qx, qy, qz, qw] = bodies[bi];
            cg.meshes[bi].position.set(px + ox, py + oy, pz + oz);
            cg.meshes[bi].quaternion.set(qx, qy, qz, qw);
          }
        }
      }
    };

    window.addEventListener('resize', () => {
      const asp = window.innerWidth / window.innerHeight;
      camera.left = -frustum * asp; camera.right = frustum * asp;
      camera.top = frustum; camera.bottom = -frustum;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    });

    function animate() {
      requestAnimationFrame(animate);
      renderer.render(scene, camera);
    }
    animate();
  </script>
</body>
</html>
"""


@dataclass
class IsoCreatureSpec:
    boxes: List[Tuple[float, float, float]]  # half-extents per body
    offset: Tuple[float, float, float]       # grid offset (ox, oy, oz)
    survivor: bool = True


class IsometricViewerServer:
    """Lightweight HTTP + WebSocket server for orthographic isometric checkered-floor playback."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8766, steps_per_gen: int = 240) -> None:
        self.host = host
        self.port = port
        self._actual_port = port
        self.speed = 1.0
        self.steps_per_gen = int(steps_per_gen)
        self.paused = False
        self.skip_gen_requested = False
        self._clients: Set[Any] = set()
        self._lock = threading.Lock()
        self._scene_json: str = json.dumps({"type": "scene", "creatures": []})
        self._latest_frame_json: Optional[str] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event: Optional[asyncio.Event] = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self._actual_port}"

    def set_scene(self, creatures: List[IsoCreatureSpec]) -> None:
        payload = {
            "type": "scene",
            "creatures": [
                {"boxes": [list(b) for b in c.boxes], "offset": list(c.offset), "survivor": bool(c.survivor)}
                for c in creatures
            ],
        }
        txt = json.dumps(payload)
        with self._lock:
            self._scene_json = txt
        self._broadcast(txt)

    def send_frame(
        self,
        gen: int,
        step: int,
        best: float,
        mean: float,
        poses: List[List[List[float]]],
    ) -> None:
        txt = json.dumps({"type": "frame", "gen": gen, "step": step, "best": best, "mean": mean, "poses": poses})
        with self._lock:
            self._latest_frame_json = txt
        self._broadcast(txt)

    def _broadcast(self, txt: str) -> None:
        if self._loop is None:
            return
        async def _send():
            dead = []
            for ws in list(self._clients):
                try:
                    await ws.send(txt)
                except Exception:
                    dead.append(ws)
            for ws in dead:
                self._clients.discard(ws)
        asyncio.run_coroutine_threadsafe(_send(), self._loop)

    async def _process_request(self, connection: Any, request: Any) -> Any:
        if request.path == "/ws":
            return None
        from websockets.datastructures import Headers
        from websockets.http11 import Response

        hdrs = Headers([("Content-Type", "text/html; charset=utf-8")])
        return Response(HTTPStatus.OK, "OK", hdrs, _HTML_PAGE.encode("utf-8"))

    async def _ws_handler(self, websocket: Any) -> None:
        self._clients.add(websocket)
        try:
            with self._lock:
                scene_txt = self._scene_json
                frame_txt = self._latest_frame_json
            await websocket.send(scene_txt)
            if frame_txt is not None:
                await websocket.send(frame_txt)
            async for raw in websocket:
                try:
                    msg = json.loads(raw)
                except Exception:
                    continue
                cmd = msg.get("cmd")
                if cmd == "set_speed":
                    self.speed = max(1.0, min(20.0, float(msg.get("speed", 1.0))))
                elif cmd == "set_steps":
                    self.steps_per_gen = max(30, min(1000, int(msg.get("steps", 240))))
                elif cmd == "set_paused":
                    self.paused = bool(msg.get("paused", False))
                elif cmd == "next_gen":
                    self.skip_gen_requested = True
        finally:
            self._clients.discard(websocket)

    def start(self, open_browser: bool = False) -> "IsometricViewerServer":
        ready = threading.Event()

        def _runner() -> None:
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)

            async def _main() -> None:
                self._stop_event = asyncio.Event()
                async with websockets.serve(
                    self._ws_handler, self.host, self.port, process_request=self._process_request
                ) as server:
                    self._actual_port = server.sockets[0].getsockname()[1]
                    ready.set()
                    await self._stop_event.wait()

            try:
                self._loop.run_until_complete(_main())
            finally:
                self._loop.close()

        self._thread = threading.Thread(target=_runner, daemon=True)
        self._thread.start()
        ready.wait(timeout=5.0)
        if open_browser:
            webbrowser.open(self.url)
        return self

    def stop(self) -> None:
        if self._loop is not None and self._stop_event is not None:
            self._loop.call_soon_threadsafe(self._stop_event.set)
        if self._thread is not None:
            self._thread.join(timeout=2.0)
