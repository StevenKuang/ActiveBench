// Shared by the Spark viewer and the offline, software-rendered recording.
export function captureIndexAt(times, t) {
  let lo = 0, hi = times.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (times[mid] <= t + 1e-9) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

// Zero-copy views into web_export.pack_point_chunks.
export function pointChunk(buffer, { offset, count }) {
  return {
    xyz: new Float32Array(buffer, offset, count * 3),
    rgb: new Uint8Array(buffer, offset + count * 12, count * 3),
  };
}

export function actorPose({ track, dt }, t) {
  const x = Math.min(t / dt, track.length - 1);
  const i = Math.floor(x), a = x - i;
  const r0 = track[i], r1 = track[Math.min(i + 1, track.length - 1)];
  let dyaw = r1[3] - r0[3];
  dyaw -= 2 * Math.PI * Math.round(dyaw / (2 * Math.PI));
  return [
    r0[0] + a * (r1[0] - r0[0]), r0[1] + a * (r1[1] - r0[1]),
    r0[2] + a * (r1[2] - r0[2]), r0[3] + a * dyaw,
  ];
}

// Both clocks (the viewer animation and the recorded RGB video) pause on seek.
export function bindPlayback({ duration, toggle, step, seek, setSpeed }) {
  const el = (id) => document.getElementById(id);
  const progress = el("progress");
  el("play").addEventListener("click", toggle);
  el("prev").addEventListener("click", () => step(-1));
  el("next").addEventListener("click", () => step(1));
  el("speed").addEventListener("input", (e) => setSpeed(Number(e.target.value)));
  progress.addEventListener("input", () => seek(Number(progress.value) * duration()));
  return (time) => {
    progress.value = String(Math.max(0, Math.min(time / duration(), 1)));
  };
}
