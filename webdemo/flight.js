// The static Web Viewer can render this small flight entirely in Canvas 2D.
import * as Playback from "./playback.js";

const el = (id) => document.getElementById(id);
const clamp = (x, min, max) => Math.min(max, Math.max(min, x));
const glyphs = {
  info: "M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M12 11v5m0-9v.5",
  map: "m12 2 10 5.5v10L12 23 2 17.5v-10Z M2 7.5 12 13l10-5.5M12 13v10",
  camera: "M4 5h10q2 0 2 2v10q0 2-2 2H4q-2 0-2-2V7q0-2 2-2ZM16 10l6-3v10l-6-3",
  reset: "M9 4H4v5m11-5h5v5M4 15v5h5m6 0h5v-5M9 12h6m-3-3v6",
  plus: "M5 12h14M12 5v14", minus: "M5 12h14", close: "M5 5l14 14m0-14L5 19",
  compare: "M2 5h20v14H2ZM12 2v20M2 16l5-5 5 5 5-6 5 5",
  arrow: "M4 12h16M14 6l6 6-6 6",
  restart: "M4 4v6h6M4 10a8.5 8.5 0 1 1 1 7",
  prev: "M5 5v14M19 5 8 12l11 7Z", next: "M19 5v14M5 5l11 7-11 7Z",
  play: "M6 4v16l13-8Z", pause: "M6 4h3v16H6ZM15 4h3v16h-3Z",
};
function icon(node, name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("class", "icon");
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("viewBox", "0 0 24 24");
  const path = document.createElementNS(svg.namespaceURI, "path");
  path.setAttribute("d", glyphs[name]);
  svg.append(path);
  node.prepend(svg);
}
document.querySelectorAll("[data-icon]").forEach((node) => icon(node, node.dataset.icon));
const run = JSON.parse(el("recording").textContent).runs[0];
el("recording").remove();
const live = Boolean(run.live);

// The standalone HTML never contacts a server. A live tab requests only new
// samples and has at most one outstanding request. Hidden tabs stop polling.
async function nextSample(cursor) {
  const badge = document.querySelector(".recorded");
  const loading = el("loading");
  const started = performance.now();
  for (;;) {
    if (!document.hidden) {
      try {
        const response = await fetch("frame?" + cursor, { cache: "no-store" });
        if (!response.ok) throw new Error("Viewer unavailable");
        const data = await response.json();
        if (data.status === "live") return data;
        if (data.status === "complete") {
          loading.textContent = "Flight complete. Opening replay…";
          loading.hidden = false;
          location.replace("replay");
          return new Promise(() => {});
        }
        if (data.status === "failed" || data.status === "error") {
          loading.textContent = data.status === "failed" ? "Flight stopped. Check the flight log." :
            "Cannot read this recording. Check the viewer terminal.";
          loading.hidden = false;
          return new Promise(() => {});
        }
        if (performance.now() - started > 3000) badge.textContent = "Waiting";
        if (!cursor) loading.textContent = "Waiting for a published frame…";
      } catch {
        badge.textContent = "Disconnected";
        if (!cursor) loading.textContent = "Waiting for the local viewer…";
      }
    }
    await new Promise(resolve => setTimeout(resolve, 600));
  }
}
if (live) {
  document.body.classList.add("live");
  el("progress").disabled = true;
  el("rgb").hidden = true;
  el("still").hidden = false;
  el("still").alt = "Latest published camera frame";
  document.querySelector(".stats").setAttribute("aria-label", "Live flight statistics");
  Object.assign(run, await nextSample(0));
}
const frames = run.frames;
function unpack(points) {
  const buffer = Uint8Array.from(atob(points.bin), c => c.charCodeAt(0)).buffer;
  return points.chunks.map(entry => Playback.pointChunk(buffer, entry));
}
const chunks = unpack(run.points);
const camera = frames.map(({ c2w: m }) => [m[3], m[7], m[11]]);
const times = frames.map((f) => f.time);
const duration = run.t_end;
const frameRate = frames.length / duration;
const video = el("rgb");
let current = 0;
const clock = (t) => [Math.floor(t / 60), Math.floor(t % 60)]
  .map((x) => String(x).padStart(2, "0")).join(":");
const webp = (text) => "data:image/webp;base64," + text;

// Orthographic projection. Keep the same world frame as the standard viewer
// (+Y up, camera looking down local -Z). Positive depth is nearer the eye.
const viewport = el("viewport");
const cloud = el("surface").getContext("2d", { willReadFrequently: true });
const overlay = el("overlay").getContext("2d");
const initial = { yaw: 1.28, tilt: .99, zoom: 1 };
let view = { ...initial };
let width, height, dpr, scale, project, depth, pixels, lastChunk;
const palette = { path: "#ff9060", goal: "#ffda79" };
const [scene, level] = run.summary.split(" · ");
el("scene").textContent = scene;
el("level").hidden = !level;
el("level").textContent = level || "";
el("method").textContent = ({activegs: "ActiveGS", "r3con-pano": "R3CON", r3con: "R3CON", raum: "RAUM", fisherrf: "FisherRF",
  gavis: "GAVIS", activegamer: "ActiveGAMER", magician: "MAGICIAN", trace: "TRACE"})[run.method] || run.method;
el("inputs").textContent = run.inputs ?? "RGB + IMU";
el("apartment-terms").hidden = !run.episode.startsWith("apartment_1/");
el("duration").textContent = clock(duration);
document.title = "ActiveBench · " + run.summary + " · " + el("method").textContent;

// Fit the actual recording once. Geometry is still revealed only on first observation.
const lo = [...camera[0]], hi = [...lo];
function extend(point, offset = 0) {
  for (let d = 0; d < 3; d++) {
    lo[d] = Math.min(lo[d], point[offset + d]);
    hi[d] = Math.max(hi[d], point[offset + d]);
  }
}
for (const pos of camera) extend(pos);
for (const chunk of chunks) for (let i = 0; i < chunk.xyz.length; i += 3) extend(chunk.xyz, i);
const center = lo.map((n, d) => (n + hi[d]) / 2);
const size = lo.map((n, d) => Math.max(hi[d] - n, 1));
let projectedPath;

function clearCanvas(ctx) {
  // Rounded device dimensions can leave a fraction of a pixel along two edges.
  ctx.resetTransform();
  ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

function grid() {
  clearCanvas(cloud);
  cloud.lineWidth = 1;
  cloud.strokeStyle = "#b5d1e615";
  cloud.beginPath();
  const radius = Math.max(10, Math.ceil(Math.max(...size) * 2));
  for (let i = -radius; i <= radius; i++) {
    for (const [a, b] of [[[i, -radius], [i, radius]], [[-radius, i], [radius, i]]]) {
      const p = project(a[0] + center[0], lo[1], a[1] + center[2]);
      const q = project(b[0] + center[0], lo[1], b[1] + center[2]);
      cloud.moveTo(p[0], p[1]);
      cloud.lineTo(q[0], q[1]);
    }
  }
  cloud.stroke();
  pixels = cloud.getImageData(0, 0, cloud.canvas.width, cloud.canvas.height);
  depth.fill(-Infinity);
  lastChunk = -1;
}

function layout() {
  width = viewport.clientWidth;
  height = viewport.clientHeight;
  dpr = Math.min(1.5, Math.max(1, window.devicePixelRatio || 1), 1500 / width);
  for (const ctx of [cloud, overlay]) {
    ctx.canvas.width = Math.round(width * dpr);
    ctx.canvas.height = Math.round(height * dpr);
  }
  depth = new Float32Array(cloud.canvas.width * cloud.canvas.height);
  const c = Math.cos(view.yaw), s = Math.sin(view.yaw);
  const u = Math.cos(view.tilt), v = Math.sin(view.tilt);
  const a = Math.abs(c), b = Math.abs(s);
  const w = size[0] * a + size[2] * b, h = (size[0] * b + size[2] * a) * v + size[1] * u;
  scale = .94 * Math.min(width / w, height / h) * view.zoom;
  project = (x, y, z) => {
    x -= center[0]; y -= center[1]; z -= center[2];
    const r = z * c - x * s;
    return [width / 2 + scale * (x * c + z * s), height / 2 + scale * (r * v - y * u), r * u + y * v];
  };
  projectedPath = camera.map((p) => project(...p));
  el("meter").style.width = scale + "px";
  el("top").setAttribute("aria-pressed", view.tilt === Math.PI / 2);
  el("orbit").setAttribute("aria-pressed", view.tilt !== Math.PI / 2);
  grid();
  draw(current);
}

// Only rasterize new chunks during playback. Rebuilding the z-buffer on
// backwards seeks prevents pixels from later frames surviving a rewind.
const tone = Array.from({ length: 256 }, (_, x) => 16 + Math.pow(x / 190, .64) * 211);
function surface(k) {
  if (k < lastChunk) grid();
  const { data, width: w, height: h } = pixels;
  const r = Math.max(1, scale * run.voxel_m * dpr * .77);
  let changed = false;
  for (let j = lastChunk + 1; j <= k; j++) {
    const { xyz, rgb } = chunks[j];
    if (!xyz.length) continue;
    changed = true;
    for (let i = 0; i < xyz.length; i += 3) {
      const [x, y, d] = project(xyz[i], xyz[i + 1], xyz[i + 2]);
      const cx = x * dpr, cy = y * dpr;
      const light = 1.02 + .11 * clamp(xyz[i + 1] - center[1], -1, 1);
      for (let py = Math.max(0, Math.ceil(cy - r)); py <= Math.min(h - 1, cy + r); py++) {
        const half = Math.sqrt(Math.max(0, r * r - (py - cy) ** 2));
        for (let px = Math.max(0, Math.ceil(cx - half)); px <= Math.min(w - 1, cx + half); px++) {
          const index = py * w + px;
          if (depth[index] >= d) continue;
          depth[index] = d;
          for (let l = 0; l < 3; l++) data[index * 4 + l] = tone[rgb[i + l]] * light;
          data[index * 4 + 3] = 255;
        }
      }
    }
  }
  if (changed) cloud.putImageData(pixels, 0, 0);
  lastChunk = k;
}

function stroke(color, size) {
  overlay.lineWidth = size;
  overlay.strokeStyle = color;
  overlay.stroke();
}

function disk(x, y, radius, color) {
  overlay.beginPath();
  overlay.arc(x, y, radius, 0, Math.PI * 2);
  overlay.fillStyle = color;
  overlay.fill();
}

function draw(k) {
  surface(k);
  const ctx = overlay;
  clearCanvas(ctx);
  ctx.lineJoin = ctx.lineCap = "round";
  const t = frames[k].time;
  const [x, y, z] = camera[k], [cx, cy] = project(x, y, z);
  const m = frames[k].c2w;
  const direction = project(x - m[2], y - m[6], z - m[10]);
  const angle = Math.atan2(direction[1] - cy, direction[0] - cx);
  const fov = run.intrinsics ? Math.atan(run.intrinsics.width / (2 * run.intrinsics.fx)) : 0;
  const beam = Math.max(52, scale * 1.55);
  const cone = ctx.createRadialGradient(cx, cy, 3, cx, cy, beam);
  cone.addColorStop(0, "#ff9861ce");
  cone.addColorStop(1, "#ff986111");
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.arc(cx, cy, beam, angle - fov, angle + fov);
  ctx.fillStyle = cone;
  ctx.fill();
  ctx.beginPath();
  for (let i = 0; i <= k; i++) {
    const [px, py] = projectedPath[i];
    ctx.lineTo(px, py);
  }
  stroke("#311d19c2", 5.4);
  stroke(palette.path, 2.7);
  const endpoint = live ? frames[k].target : run.goals.find((g) => g.start <= t && t < g.end)?.xyz;
  if (endpoint) {
    const [gx, gy] = project(...endpoint);
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(cx, cy); ctx.lineTo(gx, gy);
    ctx.setLineDash([4, 5]);
    stroke(palette.goal, 2);
    ctx.setLineDash([]);
    ctx.translate(gx, gy); ctx.rotate(Math.PI / 4);
    ctx.fillStyle = "#513a17";
    ctx.fillRect(-6, -6, 12, 12);
    ctx.strokeStyle = palette.goal;
    ctx.strokeRect(-6, -6, 12, 12);
    ctx.restore();
  }
  ctx.save();
  ctx.translate(cx, cy); ctx.rotate(angle);
  disk(0, 0, 16, "#ff96604a");
  ctx.beginPath();
  ctx.moveTo(13, 0); ctx.lineTo(-8, 9); ctx.lineTo(-5, 0); ctx.lineTo(-8, -9); ctx.closePath();
  stroke("#301810", 5);
  stroke("#fff4e8", 2.8);
  ctx.fillStyle = "#ff743b"; ctx.fill();
  ctx.restore();
}

let scheduled = false;
function changeView(patch) {
  Object.assign(view, patch);
  if (scheduled) return;
  scheduled = true;
  requestAnimationFrame(() => { scheduled = false; layout(); });
}
const zoom = (factor) => changeView({ zoom: clamp(view.zoom * factor, .65, 3) });
const turn = (dx, dy) => changeView({
  yaw: view.yaw + dx / 150, tilt: clamp(view.tilt - dy / 175, .25, Math.PI / 2),
});
el("in").onclick = () => zoom(1.25);
el("out").onclick = () => zoom(.8);
el("top").onclick = () => changeView({ yaw: Math.PI / 2, tilt: Math.PI / 2 });
el("orbit").onclick = () => changeView({ yaw: initial.yaw, tilt: initial.tilt });
el("reset").onclick = () => changeView(initial);
viewport.addEventListener("wheel", (event) => {
  event.preventDefault();
  zoom(Math.exp(-event.deltaY * .001));
}, { passive: false });
let pointer;
viewport.onpointerdown = (e) => {
  if (e.target.closest("button")) return;
  viewport.setPointerCapture(e.pointerId);
  pointer = e;
};
viewport.onpointermove = (e) => {
  if (pointer?.pointerId !== e.pointerId) return;
  turn(e.clientX - pointer.clientX, e.clientY - pointer.clientY);
  pointer = e;
};
viewport.onlostpointercapture = () => { pointer = null; };
viewport.onkeydown = (event) => {
  if (event.target !== viewport || !event.key.startsWith("Arrow")) return;
  event.preventDefault();
  turn(({ ArrowLeft: -16, ArrowRight: 16 })[event.key] || 0,
    ({ ArrowUp: -16, ArrowDown: 16 })[event.key] || 0);
};

// The video is encoded at the nominal camera cadence. Use the paired
// capture's actual scene time for the rest of the replay, including actors.
function setPlayButton() {
  const button = el("play");
  button.setAttribute("aria-label", video.paused ? "Play" : "Pause");
  button.replaceChildren();
  icon(button, video.paused ? "play" : "pause");
}

function start() {
  if (video.ended || video.currentTime >= duration) video.currentTime = 0;
  video.play().catch((error) => {
    if (!["NotAllowedError", "AbortError"].includes(error.name)) showError();
    setPlayButton();
  });
}

function toggle() {
  if (video.paused) start(); else video.pause();
}

function seekFrame(index) {
  video.pause();
  const i = clamp(index, 0, frames.length);
  if (video.hidden) {
    const nearest = run.moments.reduce((a, b) => Math.abs(a[0] - i) <= Math.abs(b[0] - i) ? a : b);
    el("still").src = webp(nearest[2]);
    display(nearest[0]);
    return;
  }
  // Land just inside the selected frame. Some media clocks round an exact
  // boundary down by a few microseconds and present the preceding image.
  video.currentTime = i === 0 ? 0 : Math.min(duration, (i + .1) / frameRate);
  display(i);
}

function seek(t) {
  seekFrame(t >= duration ? frames.length : Playback.captureIndexAt(times, t));
}

const updateProgress = Playback.bindPlayback({
  duration: () => duration,
  toggle,
  step: (delta) => seekFrame(clamp(current + delta, 0, frames.length - 1)),
  seek,
  setSpeed: (value) => { video.playbackRate = value; },
});

function display(i) {
  current = Math.min(i, frames.length - 1);
  const end = i >= frames.length;
  document.body.classList.toggle("complete", end);
  document.querySelector(".recorded").textContent = live ? "Live" : run.trial ? "Trial" : "Replay";
  const frame = frames[current];
  const t = end ? duration : frame.time;
  el("time").textContent = t.toFixed(1) + " s";
  el("elapsed").textContent = clock(t);
  el("length").textContent = (end ? run.path_length_m : frame.distance_m).toFixed(1);
  el("frame-info").textContent = live ? "Frame " + (frame.index + 1).toLocaleString("en") :
    "Frame " + (current + 1).toLocaleString("en") + " / " + frames.length.toLocaleString("en");
  el("progress").style.setProperty("--p", (100 * t / duration) + "%");
  el("progress").setAttribute("aria-valuetext", clock(t) + " of " + clock(duration));
  updateProgress(t);
  if (live) {
    el("metric").textContent = "Map points";
    el("value").textContent = run.count.toLocaleString("en");
    if (run.partial) el("length").closest("div").querySelector("dt").textContent = "Recent path";
  } else if (!run.results) el("value").textContent = run.observations.filter((time) => time <= t).length;
  draw(current);
}

function sync(time) {
  const i = Math.floor(time * frameRate + .001);
  if (i !== current || i === frames.length) display(i);
}
function tick(_, metadata) {
  if (!video.seeking && !video.paused) sync(metadata.mediaTime);
  video.requestVideoFrameCallback(tick);
}

function showError() {
  el("loading").hidden = video.hidden = true;
  el("codec").hidden = el("still").hidden = false;
  for (const id of ["play", "restart", "speed", "next", "prev"]) el(id).hidden = true;
  seekFrame(current);
}
el("restart").onclick = () => { seekFrame(0); start(); };
video.onplay = video.onpause = setPlayButton;
video.onerror = showError;
video.onended = () => display(frames.length);
video.onclick = toggle;
video.onseeked = () => sync(video.currentTime);
document.addEventListener("keydown", (event) => {
  if (video.hidden || event.defaultPrevented || document.querySelector("dialog[open]") || event.target.matches("select")) return;
  if (event.code === "Space" && !event.target.matches("button")) toggle();
  else if (event.key === "ArrowLeft") seek(times[current] - 5);
  else if (event.key === "ArrowRight") seek(times[current] + 5);
  else return;
  event.preventDefault();
});

// Keep deadline renders and common offline renders paired at each saved view.
const results = run.results;
el("metric").textContent = results ? "Final coverage" : "Observations";
if (results) {
  el("results").hidden = false;
  el("value").textContent = results.coverage_percent.toFixed(1);
  el("unit").textContent = "%";
  el("final-stats").textContent = "Final path " + run.path_length_m.toFixed(2) + " m · Observed surface " +
    results.coverage_percent.toFixed(2) + "%";
  for (const [label, metrics] of [["RAUM at 300 s", results.native_at_deadline], ["Common offline", results.common_offline]]) {
    const row = document.querySelector("tbody").insertRow();
    for (const value of [label, metrics.psnr.toFixed(2) + " dB", metrics.ssim.toFixed(3), metrics.lpips.toFixed(3)]) {
      row.insertCell().textContent = value;
    }
  }
  function selectView(view) {
    const [first, second] = results.renders[view];
    el("native").src = webp(first);
    el("common").src = webp(second);
    for (const b of el("views").children) b.setAttribute("aria-pressed", b.value === view);
  }
  results.views.forEach((view, i) => {
    const button = document.createElement("button");
    button.textContent = "View " + (i + 1);
    button.value = view;
    button.onclick = () => selectView(view);
    el("views").append(button);
  });
  selectView(results.views[0]);
}

for (const [button, id] of [["results", "scores"], ["about", "details"]]) {
  const dialog = el(id);
  if (!dialog) continue;
  el(button).onclick = () => {
    video.pause();
    dialog.showModal();
  };
  dialog.querySelector(".close").onclick = () => dialog.close();
  dialog.onclick = (event) => {
    if (event.target === dialog) dialog.close();
  };
}

layout();
new ResizeObserver(() => {
  if (viewport.clientWidth !== width || viewport.clientHeight !== height) changeView({});
}).observe(viewport);
async function followFlight() {
  el("still").src = "data:image/png;base64," + run.still;
  display(frames.length - 1);
  el("loading").hidden = true;
  for (;;) {
    await new Promise(resolve => setTimeout(resolve, 600));
    const update = await nextSample(frames.length);
    const nextChunks = unpack(update.points);
    for (const frame of update.frames) {
      const m = frame.c2w, position = [m[3], m[7], m[11]];
      frames.push(frame);
      camera.push(position);
      projectedPath.push(project(...position));
      extend(position);
    }
    for (const chunk of nextChunks) {
      chunks.push(chunk);
      for (let i = 0; i < chunk.xyz.length; i += 3) extend(chunk.xyz, i);
    }
    // Keep the view steady until exploration reaches the edge of the frame.
    if (size.some((s, d) => hi[d] - lo[d] > s * 1.05)) {
      for (let d = 0; d < 3; d++) {
        center[d] = (lo[d] + hi[d]) / 2;
        size[d] = Math.max(hi[d] - lo[d], 1) * 1.1;
      }
      layout();
    }
    run.count = update.count;
    run.partial = update.partial;
    el("still").src = "data:image/png;base64," + update.still;
    display(frames.length - 1);
  }
}
function openTimestamp() {
  const value = new URLSearchParams(location.hash.slice(1)).get("t");
  if (value === null || !Number.isFinite(Number(value)) || video.hidden) return false;
  seekFrame(Math.floor(Number(value) * frameRate));
  return true;
}
if (live) {
  followFlight();
} else {
  display(0);
  video.poster = webp(run.moments[0][2]);
  video.muted = true;
  window.addEventListener("hashchange", openTimestamp);
  video.onloadedmetadata = () => {
    video.playbackRate = Number(el("speed").value);
    if (!openTimestamp() && !matchMedia("(prefers-reduced-motion: reduce)").matches) start();
    el("loading").hidden = true;
  };
  if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(tick);
  else video.ontimeupdate = () => sync(video.currentTime);
  video.src = "data:video/mp4;base64," + run.rgb;
  delete run.rgb;
}
delete run.points.bin;
