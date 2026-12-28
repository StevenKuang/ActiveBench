/** Standalone original-scene triptychs. No editor state or simulator jobs. */
import {OverviewSceneRenderer} from './overview_scene.js';
import {actorPose, actorTravelDirection} from './motion.js';

const PANEL = 1000, HEADER = 96, FOOTER = 152;
const LEVELS = ['d1', 'd2', 'd3'];
const PALETTES = {
  human: ['#b51c38', '#d65b00', '#813eb4', '#b98200', '#bd347b', '#673ea5', '#b04d22', '#ce3361'],
  object: ['#007d82', '#2665c5', '#34803b', '#4c51a7', '#00745b', '#307eaa', '#677d18', '#0069a0']
};
let rendering = false;

const copy = value => value == null ? value : JSON.parse(JSON.stringify(value));
const finiteVector = (value, size) => Array.isArray(value) && value.length === size && value.every(Number.isFinite);
const actorKey = actor => `${actor.kind}:${actor.name}`;

function status(message, error = false) {
  let node = document.getElementById('overview-status');
  if (!node) {
    node = document.createElement('p');
    node.id = 'overview-status';
    document.body.append(node);
  }
  node.setAttribute('role', 'status');
  node.setAttribute('aria-live', 'polite');
  node.textContent = message;
  node.dataset.error = String(error);
}

function validate(project, spec) {
  if (!project || !Array.isArray(project.scenes)) throw new Error('An authored campaign project is required.');
  if (spec?.schema !== 'campaign_editor_overview_spec_v1') throw new Error('Unsupported overview specification.');
  if (!project.scenes.some(scene => scene.id === spec.scene_id)) throw new Error('Overview scene is absent from the project.');
  const bounds = spec.bounds_xz;
  if (!Array.isArray(bounds) || bounds.length !== 2 || !bounds.every(p => finiteVector(p, 2)) ||
      bounds[1][0] <= bounds[0][0] || bounds[1][1] <= bounds[0][1]) throw new Error('Invalid overview XZ bounds.');
  if (!Number.isFinite(spec.floor_y) || !Number.isFinite(spec.cut_y) || spec.cut_y <= spec.floor_y ||
      !Number.isFinite(spec.time_s) || spec.time_s < 0 || !finiteVector(spec.start_pose, 5)) throw new Error('Invalid overview floor, cut, time or start pose.');
  const camera = spec.camera;
  if (camera?.projection !== 'orthographic' || camera.width !== PANEL || camera.height !== PANEL ||
      !finiteVector(camera.position, 3) || !finiteVector(camera.look_at, 3) || !finiteVector(camera.up, 3) ||
      JSON.stringify(camera.bounds_xz) !== JSON.stringify(bounds)) throw new Error('Overview requires the shared 1000 × 1000 orthographic camera.');
  if (camera.position[0] !== camera.look_at[0] || camera.position[2] !== camera.look_at[2] ||
      camera.position[1] <= camera.look_at[1] || camera.up.some((v, i) => v !== [0, 0, -1][i])) {
    throw new Error('Overview camera must look down with +X right and −Z up.');
  }
  if (!Array.isArray(spec.levels) || spec.levels.length !== 3 || spec.levels.some((level, i) => level.id !== LEVELS[i])) {
    throw new Error('Overview requires D1, D2 and D3 in order.');
  }
  for (const level of spec.levels) {
    if (!Array.isArray(level.actors) || JSON.stringify(level.camera) !== JSON.stringify(camera)) throw new Error('All levels must share one camera.');
    const seen = new Set();
    for (const actor of level.actors) {
      const t = actor.trajectory;
      if (!['human', 'object'].includes(actor.kind) || typeof actor.name !== 'string' || !actor.name || seen.has(actorKey(actor))) {
        throw new Error(`Invalid or duplicate actor in ${level.id}.`);
      }
      seen.add(actorKey(actor));
      if (t?.type !== 'waypoint_patrol' || !Array.isArray(t.waypoints) || t.waypoints.length < 2 ||
          !t.waypoints.every(p => finiteVector(p, 3)) || !['loop', 'pingpong'].includes(t.mode ?? 'loop') ||
          (t.speed != null && (!Number.isFinite(t.speed) || t.speed <= 0)) || (t.phase != null && !Number.isFinite(t.phase))) {
        throw new Error(`Invalid explicit route for ${actor.name}.`);
      }
    }
    for (const [kind, field] of [['human', 'humans'], ['object', 'objects']]) {
      if (level.counts?.[field] !== level.actors.filter(actor => actor.kind === kind).length) throw new Error(`Actor count mismatch in ${level.id}.`);
    }
  }
}

function labelsFor(spec) {
  const labels = new Map(), counts = {human: 0, object: 0};
  for (const actor of [...spec.levels[2].actors, ...spec.levels[1].actors, ...spec.levels[0].actors]) {
    if (labels.has(actorKey(actor))) continue;
    const index = counts[actor.kind]++;
    labels.set(actorKey(actor), {id: `${actor.kind === 'human' ? 'H' : 'O'}${index + 1}`,
      kind: actor.kind, name: actor.name, color: PALETTES[actor.kind][index % PALETTES[actor.kind].length]});
  }
  return labels;
}

function canvas2d(width, height) {
  const canvas = document.createElement('canvas');
  canvas.width = width; canvas.height = height;
  const context = canvas.getContext('2d', {willReadFrequently: true});
  if (!context) throw new Error('A 2D canvas context is unavailable.');
  return [canvas, context];
}

function stroke(ctx, color, width, draw, alpha = 1) {
  ctx.save();
  ctx.lineJoin = 'round'; ctx.lineCap = 'round'; ctx.globalAlpha = alpha;
  ctx.beginPath(); draw(ctx);
  ctx.strokeStyle = 'rgba(255,255,255,.94)'; ctx.lineWidth = width + 3; ctx.stroke();
  ctx.strokeStyle = color; ctx.lineWidth = width; ctx.stroke();
  ctx.restore();
}

function arrow(ctx, a, b, color, width = 2) {
  const dx = b[0] - a[0], dy = b[1] - a[1], length = Math.hypot(dx, dy);
  if (length < 1) return;
  const ux = dx / length, uy = dy / length, head = Math.min(9, length * .45);
  stroke(ctx, color, width, path => {
    path.moveTo(...a); path.lineTo(...b);
    path.moveTo(b[0] - ux * head - uy * head * .55, b[1] - uy * head + ux * head * .55);
    path.lineTo(...b);
    path.lineTo(b[0] - ux * head + uy * head * .55, b[1] - uy * head - ux * head * .55);
  });
}

function corners(points, loop) {
  const indices = [];
  for (let i = 0; i < points.length; i++) {
    if (!loop && (i === 0 || i === points.length - 1)) { indices.push(i); continue; }
    const a = points[(i - 1 + points.length) % points.length], b = points[i], c = points[(i + 1) % points.length];
    const u = [b[0] - a[0], b[1] - a[1]], v = [c[0] - b[0], c[1] - b[1]];
    const product = Math.hypot(...u) * Math.hypot(...v);
    if (product > 1e-10 && (Math.abs(u[0] * v[1] - u[1] * v[0]) / product > .035 || u[0] * v[0] + u[1] * v[1] < 0)) indices.push(i);
  }
  return indices;
}

function drawRoute(ctx, actor, label, project) {
  const points = actor.trajectory.waypoints.map(project), loop = (actor.trajectory.mode ?? 'loop') === 'loop';
  const path = loop ? [...points, points[0]] : points;
  stroke(ctx, label.color, 2.1, line => {
    line.moveTo(...path[0]);
    for (const point of path.slice(1)) line.lineTo(...point);
  }, .9);
  // Arc-distance spacing prevents dense support points from becoming an opaque
  // arrow cloud. Corridors traveled twice retain both authored travel directions.
  let sinceArrow = 55;
  for (let i = 1; i < path.length; i++) {
    const a = path[i - 1], b = path[i], length = Math.hypot(b[0] - a[0], b[1] - a[1]);
    if (length < 1e-8) continue;
    for (let distance = 100 - sinceArrow; distance <= length; distance += 100) {
      const u = [(b[0] - a[0]) / length, (b[1] - a[1]) / length];
      const center = [a[0] + u[0] * distance - u[1] * 3, a[1] + u[1] * distance + u[0] * 3];
      arrow(ctx, [center[0] - u[0] * 8, center[1] - u[1] * 8], [center[0] + u[0] * 8, center[1] + u[1] * 8], label.color, 1.7);
    }
    sinceArrow = (sinceArrow + length) % 100;
  }
  const turnIndices = corners(points, loop);
  for (const index of turnIndices) {
    const p = points[index];
    stroke(ctx, label.color, 1.3, line => line.arc(p[0], p[1], 2.9, 0, Math.PI * 2));
  }
  return {waypoints: points.length, visible_turn_markers: turnIndices.length, closed: loop,
    route_topology: actor.editor_provenance?.route?.route_topology ?? (loop ? 'authored_loop' : 'authored_pingpong')};
}

function actorRadius(actor) {
  const swept = actor.editor_provenance?.swept_horizontal_radius_m;
  if (Number.isFinite(swept) && swept > 0) return {radius_m: swept, source: 'editor_provenance.swept_horizontal_radius_m'};
  if (actor.kind === 'human' && Number.isFinite(actor.body_radius) && actor.body_radius > 0) return {radius_m: actor.body_radius, source: 'body_radius'};
  if (actor.kind === 'object' && Number.isFinite(actor.object_diag_m) && actor.object_diag_m > 0 &&
      Number.isFinite(actor.scale ?? 1) && (actor.scale ?? 1) > 0) {
    return {radius_m: actor.object_diag_m * (actor.scale ?? 1) / Math.sqrt(6), source: 'declared_diagonal_cube_proxy', schematic: true};
  }
  return {radius_m: null, source: 'unavailable; point marker only'};
}

function chip(ctx, text, x, y, color, occupied) {
  ctx.save();
  ctx.font = 'bold 17px system-ui, sans-serif';
  const width = ctx.measureText(text).width + 12, height = 25;
  const offsets = [[12, -33], [12, 10], [-width - 12, -33], [-width - 12, 10], [12, -61], [12, 38]];
  let box;
  for (const [dx, dy] of offsets) {
    box = [Math.max(3, Math.min(PANEL - width - 3, x + dx)), Math.max(3, Math.min(PANEL - height - 3, y + dy)), width, height];
    if (!occupied.some(b => box[0] < b[0] + b[2] && box[0] + width > b[0] && box[1] < b[1] + b[3] && box[1] + height > b[1])) break;
  }
  occupied.push(box);
  ctx.fillStyle = 'rgba(255,255,255,.96)'; ctx.fillRect(...box);
  ctx.strokeStyle = color; ctx.lineWidth = 1.5; ctx.strokeRect(...box);
  ctx.fillStyle = color; ctx.fillText(text, box[0] + 6, box[1] + 18);
  ctx.restore();
}

function drawActorMarker(ctx, actor, label, time, project, occupied) {
  const [position, yaw] = actorPose(actor, actor.kind, time), p = project(position), radius = actorRadius(actor);
  let radiusPixels = 0;
  if (radius.radius_m != null) {
    const edge = project([position[0] + radius.radius_m, position[1], position[2]]);
    radiusPixels = Math.hypot(edge[0] - p[0], edge[1] - p[1]);
    ctx.save(); ctx.fillStyle = label.color; ctx.globalAlpha = .16;
    ctx.beginPath(); ctx.arc(...p, radiusPixels, 0, Math.PI * 2); ctx.fill(); ctx.restore();
    stroke(ctx, label.color, 2, line => line.arc(...p, radiusPixels, 0, Math.PI * 2));
  }
  const direction = actorTravelDirection(actor, actor.kind, time);
  if (direction) {
    const q = project([position[0] + direction[0], position[1], position[2] + direction[2]]);
    const length = Math.hypot(q[0] - p[0], q[1] - p[1]), pixels = Math.max(20, radiusPixels + 12);
    if (length > 0) arrow(ctx, p, [p[0] + (q[0] - p[0]) / length * pixels, p[1] + (q[1] - p[1]) / length * pixels], label.color, 2.3);
  }
  stroke(ctx, label.color, 2, line => {
    if (actor.kind === 'human') line.arc(...p, 4, 0, Math.PI * 2);
    else line.rect(p[0] - 4, p[1] - 4, 8, 8);
  });
  chip(ctx, label.id, ...p, label.color, occupied);
  return {...label, position, yaw_rad: yaw, ...radius};
}

function drawStart(ctx, spec, project, occupied) {
  const [x, y, z, yaw] = spec.start_pose, p = project([x, y, z]);
  const q = project([x - Math.sin(yaw), y, z - Math.cos(yaw)]), length = Math.hypot(q[0] - p[0], q[1] - p[1]);
  stroke(ctx, '#18212e', 2.3, line => line.arc(...p, 7, 0, Math.PI * 2));
  arrow(ctx, p, [p[0] + (q[0] - p[0]) / length * 31, p[1] + (q[1] - p[1]) / length * 31], '#18212e', 3);
  chip(ctx, 'Start', ...p, '#18212e', occupied);
}

function drawScale(ctx, spec, project) {
  const origin = project([spec.bounds_xz[0][0], spec.floor_y, spec.bounds_xz[0][1]]);
  const one = project([spec.bounds_xz[0][0] + 1, spec.floor_y, spec.bounds_xz[0][1]]);
  const ppm = Math.hypot(one[0] - origin[0], one[1] - origin[1]), target = 125 / ppm;
  const power = 10 ** Math.floor(Math.log10(target));
  const metres = [1, 2, 5, 10].map(v => v * power).filter(v => v <= target).at(-1) ?? power;
  ctx.save();
  const x = 23, y = PANEL - 28, width = metres * ppm;
  ctx.fillStyle = 'rgba(255,255,255,.93)'; ctx.fillRect(x - 10, y - 50, Math.max(width + 21, 153), 65);
  stroke(ctx, '#18212e', 2.8, line => {
    line.moveTo(x, y); line.lineTo(x + width, y);
    line.moveTo(x, y - 6); line.lineTo(x, y + 6);
    line.moveTo(x + width, y - 6); line.lineTo(x + width, y + 6);
  });
  ctx.fillStyle = '#18212e'; ctx.font = '16px system-ui, sans-serif';
  ctx.fillText(`${Number(metres.toPrecision(3))} m`, x, y - 11);
  ctx.fillText('+X →   −Z ↑', x, y - 32);
  ctx.restore();
  return {pixels_per_metre: ppm, scale_bar_m: metres};
}

function compareCut(cutPixels, uncutPixels) {
  let changed = 0, sum = 0, max = 0;
  for (let i = 0; i < cutPixels.length; i += 4) {
    let pixelChanged = false;
    for (let c = 0; c < 3; c++) {
      const delta = Math.abs(cutPixels[i + c] - uncutPixels[i + c]);
      sum += delta; max = Math.max(max, delta); if (delta > 8) pixelChanged = true;
    }
    if (pixelChanged) changed++;
  }
  const count = cutPixels.length / 4;
  return {changed_pixels: changed, pixel_count: count, changed_pixel_fraction: changed / count,
    threshold_rgb: 8, mean_absolute_rgb_difference: sum / (count * 3), maximum_rgb_difference: max,
    has_overhead: changed > 0, pass: changed > 0,
    reason: changed > 0 ? 'detectable_ceiling_cut_change' : 'no_detectable_overhead_change',
    scope: 'Presentation control: pixel change does not certify complete roof removal or physical clearance.'};
}

/** Render one immutable scene specification; all panels reuse its same camera. */
export async function renderScene({project, spec, control = true}) {
  if (rendering) throw new Error('An overview is already rendering; await its result before starting another.');
  rendering = true;
  let renderer;
  try {
    validate(project, spec);
    if (typeof control !== 'boolean') throw new Error('Overview control must be boolean.');
    const labels = labelsFor(spec);
    status(`Loading original scene: ${spec.label || spec.scene_id}…`);
    const response = await fetch('/api/scene-assets', {method: 'POST', credentials: 'same-origin',
      headers: {'Content-Type': 'application/json'}, body: JSON.stringify({project, scene_id: spec.scene_id})});
    if (!response.ok) throw new Error(`Scene asset request failed (HTTP ${response.status}): ${(await response.text()).slice(0, 500)}`);
    const assets = await response.json();
    const source = document.createElement('canvas');
    renderer = new OverviewSceneRenderer({canvas: source, width: PANEL, height: PANEL});
    await renderer.load(assets, {bounds_xz: spec.bounds_xz, floor_y: spec.floor_y, cut_y: spec.cut_y, width: PANEL, height: PANEL});
    renderer.camera.position.fromArray(spec.camera.position);
    renderer.camera.up.fromArray(spec.camera.up);
    renderer.camera.lookAt(...spec.camera.look_at);
    renderer.camera.updateProjectionMatrix(); renderer.camera.updateMatrixWorld(true);
    status('Rendering original scene with the ceiling cut…');
    const [background, bg] = canvas2d(PANEL, PANEL);
    bg.drawImage(await renderer.render(), 0, 0);
    const rooflessStats = copy(renderer.pixelStats);
    let cutControl = {performed: false};
    if (control) {
      status('Checking the ceiling-cut presentation control…');
      const cutPixels = bg.getImageData(0, 0, PANEL, PANEL).data;
      const controlY = Math.max(spec.floor_y + 10, spec.cut_y + .01);
      renderer.setCutHeight(controlY);
      const [uncut, uc] = canvas2d(PANEL, PANEL);
      uc.drawImage(await renderer.render(), 0, 0);
      cutControl = {performed: true, cut_y: spec.cut_y, control_cut_y: controlY,
        ...compareCut(cutPixels, uc.getImageData(0, 0, PANEL, PANEL).data), nonblank_stats: copy(renderer.pixelStats)};
      uncut.width = 0; uncut.height = 0;
      // The saved 2D background remains the original roofless frame. No panel
      // reads the WebGL buffer after the control changes the loaded cut.
    }
    status('Composing D1 / D2 / D3 routes and positions…');
    let output = document.getElementById('overview-output');
    if (!output) { output = document.createElement('canvas'); output.id = 'overview-output'; document.body.append(output); }
    if (!(output instanceof HTMLCanvasElement)) throw new Error('#overview-output must be a canvas.');
    output.width = PANEL * 3; output.height = HEADER + PANEL + FOOTER;
    output.style.maxWidth = '100%'; output.style.height = 'auto';
    output.setAttribute('role', 'img');
    output.setAttribute('aria-label', `${spec.label || spec.scene_id}: D1, D2 and D3 original-scene top-down route overview.`);
    const ctx = output.getContext('2d');
    if (!ctx) throw new Error('Overview output canvas is unavailable.');
    ctx.fillStyle = '#ffffff'; ctx.fillRect(0, 0, output.width, output.height);
    ctx.fillStyle = '#18212e'; ctx.font = 'bold 26px system-ui, sans-serif';
    ctx.fillText(`${spec.label || spec.scene_id}  ·  ${spec.scene_id}`, 24, 33, output.width - 48);
    const projectPoint = point => renderer.worldToPixel(point), levelMetadata = [];
    let scale;
    for (const [index, level] of spec.levels.entries()) {
      const offset = index * PANEL;
      ctx.font = 'bold 22px system-ui, sans-serif'; ctx.fillStyle = '#18212e';
      ctx.fillText(`${level.id.toUpperCase()}   ${level.counts.humans} humans · ${level.counts.objects} objects`, offset + 23, 76);
      ctx.drawImage(background, offset, HEADER);
      ctx.save(); ctx.translate(offset, HEADER);
      ctx.beginPath(); ctx.rect(0, 0, PANEL, PANEL); ctx.clip();
      const occupied = [], routes = new Map();
      for (const actor of level.actors) routes.set(actorKey(actor), drawRoute(ctx, actor, labels.get(actorKey(actor)), projectPoint));
      const actors = level.actors.map(actor => ({...drawActorMarker(ctx, actor, labels.get(actorKey(actor)), spec.time_s, projectPoint, occupied),
        route: routes.get(actorKey(actor)), phase_s: actor.trajectory.phase ?? 0}));
      drawStart(ctx, spec, projectPoint, occupied);
      scale = drawScale(ctx, spec, projectPoint);
      ctx.restore();
      ctx.strokeStyle = '#bac1c9'; ctx.lineWidth = 1; ctx.strokeRect(offset + .5, HEADER + .5, PANEL - 1, PANEL - 1);
      levelMetadata.push({id: level.id, counts: copy(level.counts), actors});
    }
    const footerY = HEADER + PANEL;
    ctx.fillStyle = '#18212e'; ctx.font = '20px system-ui, sans-serif';
    const sceneType = assets.scene_kind === 'gaussian' ? '3DGS' : 'mesh';
    const time = Number(spec.time_s.toFixed(3));
    const lines = [
      `Markers: t=${time} s positions (including authored phase); schematic body / footprint outlines, not actor textures. H = human; O = object.`,
      'Lines: complete authored routes, including loop closure and corridor return legs. Small circles mark turns; arrows indicate travel / start heading.',
      `Original ${sceneType} background · same orthographic camera in all panels · ceiling cut: floor + ${Number((spec.cut_y - spec.floor_y).toFixed(3))} m · +X right / −Z up · scale bars in metres.`,
      control && !cutControl.pass ? 'Ceiling-cut control: no detectable overhead change; roof-removal evidence is unavailable for this framing.' :
        'Actor colours and H/O identifiers are shared across D1 / D2 / D3; the original scene and authored trajectories are unchanged.'
    ];
    lines.forEach((line, i) => ctx.fillText(line, 24, footerY + 31 + i * 31, output.width - 48));
    const metadata = {schema: 'campaign_editor_overview_image_v1', scene_id: spec.scene_id, label: spec.label,
      scene_kind: assets.scene_kind, mesh_shading: renderer.meshShading ?? null, graphics: copy(renderer.graphicsInfo),
      dimensions: {width: output.width, height: output.height, panel_width: PANEL, panel_height: PANEL,
        header_height: HEADER, footer_height: FOOTER}, bounds_xz: copy(spec.bounds_xz), camera: copy(spec.camera),
      floor_y: spec.floor_y, floor_source: spec.floor_source, cut_y: spec.cut_y, cut_height_m: spec.cut_y - spec.floor_y, time_s: spec.time_s,
      source_fingerprint: copy(spec.source_fingerprint), geometry: copy(spec.geometry), labels: [...labels.values()], levels: levelMetadata,
      start_pose: copy(spec.start_pose), axes: {image_right: '+X', image_up: '-Z'}, scale,
      background_render_count: 1, control_render_count: control ? 1 : 0, nonblank_stats: rooflessStats, cut_control: cutControl,
      marker_scope: 'Schematic positions and declared body/swept-radius outlines; no claim of original actor texture or exact footprint mesh.',
      route_scope: 'Complete authored routes projected from XYZ; constant-speed pose evaluated by the editor motion helper.'};
    const image = output.toDataURL('image/png');
    background.width = 0; background.height = 0;
    status(`${spec.label || spec.scene_id}: D1 / D2 / D3 overview ready${control && !cutControl.pass ? ' (ceiling-cut control has no detectable overhead change)' : ''}.`);
    return {image, metadata};
  } catch (error) {
    status(`Overview failed: ${error.message || error}`, true);
    throw error;
  } finally {
    try { renderer?.dispose(); } finally { rendering = false; }
  }
}

window.__overview = {renderScene};
