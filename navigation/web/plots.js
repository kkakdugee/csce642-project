const ink = "#283f41";
const muted = "#566e70";
const actual = "#007f7a";
const decoded = "#cb612b";
const missing = [157, 163, 164];

const palettes = {
  place: [[49, 35, 93], [40, 104, 141], [32, 164, 134], [185, 221, 84], [253, 237, 137]],
  signed: [[49, 94, 161], [149, 189, 207], [245, 243, 234], [233, 154, 121], [170, 62, 55]]
};

function surface(canvas) {
  const { width, height } = canvas.getBoundingClientRect();
  if (width < 1 || height < 1) return null;
  const ratio = window.devicePixelRatio || 1;
  const w = Math.round(width * ratio), h = Math.round(height * ratio);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(w / width, 0, 0, h / height, 0, 0);
  ctx.clearRect(0, 0, width, height);
  ctx.font = '10px "Segoe UI", Arial, sans-serif';
  ctx.fillStyle = muted;
  ctx.textBaseline = "middle";
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  return { ctx, width, height };
}

function ticks(lo, hi, intervals) {
  const raw = (hi - lo) / intervals;
  if (!(raw > 0)) return [lo];
  const power = 10 ** Math.floor(Math.log10(raw));
  const fraction = raw / power;
  const step = power * (fraction < 1.5 ? 1 : fraction < 3 ? 2 : fraction < 7 ? 5 : 10);
  const first = Math.ceil(lo / step - 1e-9), last = Math.floor(hi / step + 1e-9);
  return Array.from({ length: last - first + 1 }, (_, i) => (first + i) * step);
}

function numberLabel(value) {
  return Number(value.toPrecision(4)).toString();
}

function polyline(ctx, points, color, width, dash = []) {
  if (!points.length) return;
  ctx.beginPath();
  ctx.moveTo(points[0][0], points[0][1]);
  for (const [x, y] of points.slice(1)) ctx.lineTo(x, y);
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.setLineDash(dash);
  ctx.stroke();
  ctx.setLineDash([]);
}

function fit(width, height, spanX, spanY, left, top, right, bottom) {
  const availableX = Math.max(1, width - left - right);
  const availableY = Math.max(1, height - top - bottom);
  const scale = Math.min(availableX / spanX, availableY / spanY);
  const w = spanX * scale, h = spanY * scale;
  return { x: left + (availableX - w) / 2, y: top + (availableY - h) / 2, w, h, scale };
}

function flatAxes(ctx, box, xTicks, yTicks, project, names, grid) {
  const { x, y, w, h } = box;
  for (const value of xTicks) {
    const [px] = project([value, 0]);
    polyline(ctx, [[px, grid ? y : y + h], [px, y + h + 3]], "#d8e2e0", 0.8);
    ctx.fillStyle = muted;
    ctx.textAlign = "center";
    ctx.fillText(numberLabel(value), px, y + h + 12);
  }
  for (const value of yTicks) {
    const [, py] = project([0, value]);
    polyline(ctx, [[x - 3, py], [grid ? x + w : x, py]], "#d8e2e0", 0.8);
    ctx.fillStyle = muted;
    ctx.textAlign = "right";
    ctx.fillText(numberLabel(value), x - 6, py);
  }
  // Uppercase axis letters sit outside the numeric tick labels.
  ctx.fillStyle = ink;
  ctx.textAlign = "left";
  ctx.fillText(names[0], x + w + 5, y + h);
  ctx.textAlign = "center";
  ctx.fillText(names[1], x, y - 8);
}

function drawPlane(ctx, width, height, bounds) {
  const [spanX, spanY] = bounds;
  const box = fit(width, height, spanX, spanY, 34, 19, 19, 22);
  const project = ([x, y]) => [box.x + x * box.scale, box.y + box.h - y * box.scale];
  ctx.fillStyle = "#f5f8f5";
  ctx.fillRect(box.x, box.y, box.w, box.h);
  flatAxes(ctx, box, ticks(0, spanX, 5), ticks(0, spanY, 5), project, ["X", "Y"], true);
  ctx.lineWidth = 1;
  ctx.strokeStyle = "#a5b9b5";
  ctx.strokeRect(box.x, box.y, box.w, box.h);
  return project;
}

function drawVolume(ctx, width, height, bounds, view) {
  const [xMax, yMax, zMax] = bounds;
  const yaw = view?.yaw ?? -0.6, pitch = view?.pitch ?? 0.48;
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  const rotate = ([x, y, z]) => [-sy * x + cy * y, sp * (cy * x + sy * y) - cp * z];
  // Fit the physical cuboid after projection, including rectangular rooms.
  const floor = [[0, 0, 0], [xMax, 0, 0], [xMax, yMax, 0], [0, yMax, 0]];
  const roof = floor.map(([x, y]) => [x, y, zMax]);
  const corners = [...floor, ...roof].map(rotate);
  const xs = corners.map(p => p[0]), ys = corners.map(p => p[1]);
  const minX = Math.min(...xs), minY = Math.min(...ys);
  const box = fit(width, height, Math.max(...xs) - minX, Math.max(...ys) - minY, 32, 23, 32, 29);
  const project = point => {
    const [x, y] = rotate(point);
    return [box.x + (x - minX) * box.scale, box.y + (y - minY) * box.scale];
  };
  const edge = (a, b, color = "#cbdad7") => polyline(ctx, [project(a), project(b)], color, 0.9);
  ctx.fillStyle = "#edf4f0";
  ctx.beginPath();
  floor.map(project).forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
  ctx.closePath();
  ctx.fill();
  for (const x of ticks(0, xMax, 5)) edge([x, 0, 0], [x, yMax, 0]);
  for (const y of ticks(0, yMax, 5)) edge([0, y, 0], [xMax, y, 0]);
  for (let i = 0; i < 4; i++) {
    const j = (i + 1) % 4;
    edge(floor[i], floor[j], "#98aca9");
    edge(roof[i], roof[j]);
    edge(floor[i], roof[i]);
  }
  // Label the front floor edges and a silhouette upright, away from the cube.
  const frontX = cy >= 0 ? xMax : 0, frontY = sy >= 0 ? yMax : 0;
  const left = floor.reduce((a, b) => project(a)[0] < project(b)[0] ? a : b);
  const center = project(bounds.map(v => v / 2));
  function labelEdge(a, b, text) {
    const [ax, ay] = project(a), [bx, by] = project(b);
    const x = (ax + bx) / 2, y = (ay + by) / 2;
    const length = Math.hypot(bx - ax, by - ay);
    if (length < 12) return;
    const nx = (ay - by) / length, ny = (bx - ax) / length;
    const side = (x - center[0]) * nx + (y - center[1]) * ny < 0 ? -1 : 1;
    ctx.fillStyle = muted;
    ctx.textAlign = "center";
    ctx.fillText(text, x + side * nx * 14, y + side * ny * 14);
  }
  labelEdge([0, frontY, 0], [xMax, frontY, 0], "X  0–" + numberLabel(xMax));
  labelEdge([frontX, 0, 0], [frontX, yMax, 0], "Y  0–" + numberLabel(yMax));
  labelEdge(left, [left[0], left[1], zMax], "Z  0–" + numberLabel(zMax));
  return project;
}

function pointMarker(ctx, x, y, radius, type, color) {
  ctx.beginPath();
  if (type === "circle") {
    ctx.arc(x, y, radius, 0, 2 * Math.PI);
  } else {
    const star = type === "star";
    const vertices = star ? 10 : 4;
    for (let i = 0; i < vertices; i++) {
      const angle = i * 2 * Math.PI / vertices - Math.PI / 2;
      const r = star && i % 2 ? radius * 0.47 : radius;
      const px = x + Math.cos(angle) * r, py = y + Math.sin(angle) * r;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.closePath();
  }
  ctx.fillStyle = color;
  ctx.fill();
  ctx.lineWidth = 1.6;
  ctx.strokeStyle = "#ffffff";
  ctx.stroke();
}

export function drawArena(canvas, state, view) {
  const area = surface(canvas);
  if (!area) return;
  const { ctx, width, height } = area;
  const bounds = state.shape.map(n => (n - 1) * state.step);
  const project = bounds.length === 3
    ? drawVolume(ctx, width, height, bounds, view)
    : drawPlane(ctx, width, height, bounds);
  ctx.fillStyle = "rgba(54, 100, 104, 0.25)";
  state.centers.forEach((center, i) => {
    const [x, y] = project(center);
    ctx.beginPath();
    ctx.arc(x, y, 1.5 + 8 * Math.sqrt(state.probabilities[i]), 0, 2 * Math.PI);
    ctx.fill();
  });
  const path = state.actual.map(project), estimate = state.decoded.map(project);
  polyline(ctx, path, actual, 2.7);
  polyline(ctx, estimate, decoded, 2, [5, 4]);
  pointMarker(ctx, ...project(state.goal), 8.5, "star", ink);
  pointMarker(ctx, ...path.at(-1), 5, "circle", actual);
  pointMarker(ctx, ...estimate.at(-1), 5.5, "diamond", decoded);
}

// Write one colour per measured bin. Nearest-neighbour display keeps missing
// bins and true sampling resolution visible when the raster is enlarged.
const rasters = new WeakMap();
export function drawHeatmap(canvas, values, range, kind, step, marker) {
  const area = surface(canvas);
  if (!area || !values.length || !values[0].length) return;
  const { ctx, width, height } = area;
  const ny = values.length, nx = values[0].length;
  let raster = rasters.get(canvas);
  if (!raster || raster.width !== nx || raster.height !== ny) {
    raster = document.createElement("canvas");
    raster.width = nx;
    raster.height = ny;
    rasters.set(canvas, raster);
  }
  const pixels = raster.getContext("2d").createImageData(nx, ny);
  const colors = kind === "sac" ? palettes.signed : palettes.place;
  const [lo, hi] = range;
  for (let row = 0; row < ny; row++) {
    for (let col = 0; col < nx; col++) {
      const v = values[ny - 1 - row][col];
      const k = 4 * (row * nx + col);
      if (v === null || !Number.isFinite(v)) {
        pixels.data.set(missing, k);
      } else {
        const fraction = hi > lo ? (v - lo) / (hi - lo) : 0.5;
        const scaled = Math.min(1, Math.max(0, fraction)) * (colors.length - 1);
        const i = Math.min(colors.length - 2, Math.floor(scaled));
        for (let c = 0; c < 3; c++) {
          pixels.data[k + c] = colors[i][c] + (colors[i + 1][c] - colors[i][c]) * (scaled - i);
        }
      }
      pixels.data[k + 3] = 255;
    }
  }
  raster.getContext("2d").putImageData(pixels, 0, 0);
  const box = fit(width, height, nx * step, ny * step, 31, 14, 18, 19);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(raster, box.x, box.y, box.w, box.h);
  const sac = kind === "sac";
  const startX = sac ? -(nx - 1) * step / 2 : 0, startY = sac ? -(ny - 1) * step / 2 : 0;
  const project = ([x, y]) => [
    box.x + (x - startX + step / 2) * box.scale,
    box.y + box.h - (y - startY + step / 2) * box.scale
  ];
  flatAxes(ctx, box, ticks(startX, startX + (nx - 1) * step, 3),
    ticks(startY, startY + (ny - 1) * step, 3), project, sac ? ["Δx", "Δy"] : ["x", "y"], false);
  if (marker && !sac) {
    const [x, y] = project(marker);
    ctx.beginPath();
    ctx.arc(x, y, 3.5, 0, 2 * Math.PI);
    ctx.strokeStyle = ink;
    ctx.lineWidth = 3.5;
    ctx.stroke();
    ctx.strokeStyle = "white";
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }
}
