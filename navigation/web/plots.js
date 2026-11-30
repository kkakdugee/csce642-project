import {
  fit, flatAxes, ink, muted, numberLabel, polyline, surface, ticks
} from "./canvas.js";

const actualColor = "#007f7a";
const decodedColor = "#cb612b";
const planeFill = "#f5f8f5";
const planeBorder = "#a5b9b5";
const volumeLine = "#cbdad7";
const floorFill = "#edf4f0";
const floorBorder = "#98aca9";

function drawPlane(ctx, width, height, bounds) {
  const [spanX, spanY] = bounds;
  const box = fit(width, height, spanX, spanY, {
    left: 34, top: 19, right: 19, bottom: 22
  });
  const project = ([x, y]) => [
    box.x + x * box.scale,
    box.y + box.height - y * box.scale
  ];

  ctx.fillStyle = planeFill;
  ctx.fillRect(box.x, box.y, box.width, box.height);
  flatAxes(ctx, box, ticks(0, spanX, 5), ticks(0, spanY, 5), project, ["X", "Y"], true);
  ctx.lineWidth = 1;
  ctx.strokeStyle = planeBorder;
  ctx.strokeRect(box.x, box.y, box.width, box.height);
  return project;
}

function volumeProjection(width, height, bounds, view) {
  const [xMax, yMax, zMax] = bounds;
  const yaw = view?.yaw ?? -0.6;
  const pitch = view?.pitch ?? 0.48;
  const cosYaw = Math.cos(yaw);
  const sinYaw = Math.sin(yaw);
  const cosPitch = Math.cos(pitch);
  const sinPitch = Math.sin(pitch);

  // Yaw turns the room, then pitch tilts it into screen coordinates (y down).
  function rotate([x, y, z]) {
    const across = -sinYaw * x + cosYaw * y;
    const toward = cosYaw * x + sinYaw * y;
    return [across, sinPitch * toward - cosPitch * z];
  }

  // Fit the physical cuboid after projection, including rectangular rooms.
  const floor = [[0, 0, 0], [xMax, 0, 0], [xMax, yMax, 0], [0, yMax, 0]];
  const roof = floor.map(([x, y]) => [x, y, zMax]);
  const corners = [...floor, ...roof].map(rotate);
  const xs = corners.map(point => point[0]);
  const ys = corners.map(point => point[1]);
  const minX = Math.min(...xs);
  const minY = Math.min(...ys);
  const spanX = Math.max(...xs) - minX;
  const spanY = Math.max(...ys) - minY;
  const box = fit(width, height, spanX, spanY, {
    left: 32, top: 23, right: 32, bottom: 29
  });
  const project = point => {
    const [x, y] = rotate(point);
    return [box.x + (x - minX) * box.scale, box.y + (y - minY) * box.scale];
  };
  return {
    project,
    floor,
    roof,
    frontX: cosYaw >= 0 ? xMax : 0,
    frontY: sinYaw >= 0 ? yMax : 0
  };
}

function labelEdge(ctx, project, center, start, end, text) {
  const [startX, startY] = project(start);
  const [endX, endY] = project(end);
  const x = (startX + endX) / 2;
  const y = (startY + endY) / 2;
  const length = Math.hypot(endX - startX, endY - startY);
  if (length < 12) {
    return;
  }

  const normalX = (startY - endY) / length;
  const normalY = (endX - startX) / length;
  const outward = (x - center[0]) * normalX + (y - center[1]) * normalY;
  const side = outward < 0 ? -1 : 1;
  ctx.fillStyle = muted;
  ctx.textAlign = "center";
  ctx.fillText(text, x + side * normalX * 14, y + side * normalY * 14);
}

function drawVolume(ctx, width, height, bounds, view) {
  const [xMax, yMax, zMax] = bounds;
  const { project, floor, roof, frontX, frontY } =
    volumeProjection(width, height, bounds, view);
  const edge = (start, end, color = volumeLine) =>
    polyline(ctx, [project(start), project(end)], color, 0.9);

  ctx.fillStyle = floorFill;
  ctx.beginPath();
  for (const [index, [x, y]] of floor.map(project).entries()) {
    if (index === 0) {
      ctx.moveTo(x, y);
    } else {
      ctx.lineTo(x, y);
    }
  }
  ctx.closePath();
  ctx.fill();

  for (const x of ticks(0, xMax, 5)) {
    edge([x, 0, 0], [x, yMax, 0]);
  }
  for (const y of ticks(0, yMax, 5)) {
    edge([0, y, 0], [xMax, y, 0]);
  }
  for (let index = 0; index < 4; index++) {
    const next = (index + 1) % 4;
    edge(floor[index], floor[next], floorBorder);
    edge(roof[index], roof[next]);
    edge(floor[index], roof[index]);
  }

  // Label the front floor edges and a silhouette upright, away from the cube.
  const left = floor.reduce((a, b) => project(a)[0] < project(b)[0] ? a : b);
  const center = project(bounds.map(value => value / 2));
  labelEdge(ctx, project, center, [0, frontY, 0], [xMax, frontY, 0],
    "X  0–" + numberLabel(xMax));
  labelEdge(ctx, project, center, [frontX, 0, 0], [frontX, yMax, 0],
    "Y  0–" + numberLabel(yMax));
  labelEdge(ctx, project, center, left, [left[0], left[1], zMax],
    "Z  0–" + numberLabel(zMax));
  return project;
}

function pointMarker(ctx, x, y, radius, type, color) {
  ctx.beginPath();
  if (type === "circle") {
    ctx.arc(x, y, radius, 0, 2 * Math.PI);
  } else {
    const star = type === "star";
    const vertices = star ? 10 : 4;
    for (let index = 0; index < vertices; index++) {
      const angle = index * 2 * Math.PI / vertices - Math.PI / 2;
      const pointRadius = star && index % 2 ? radius * 0.47 : radius;
      const pointX = x + Math.cos(angle) * pointRadius;
      const pointY = y + Math.sin(angle) * pointRadius;
      if (index === 0) {
        ctx.moveTo(pointX, pointY);
      } else {
        ctx.lineTo(pointX, pointY);
      }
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
  if (!area) {
    return;
  }
  const { ctx, width, height } = area;
  const bounds = state.shape.map(size => (size - 1) * state.step);
  const project = bounds.length === 3
    ? drawVolume(ctx, width, height, bounds, view)
    : drawPlane(ctx, width, height, bounds);

  ctx.fillStyle = "rgba(54, 100, 104, 0.25)";
  state.centers.forEach((center, index) => {
    const [x, y] = project(center);
    ctx.beginPath();
    ctx.arc(x, y, 1.5 + 8 * Math.sqrt(state.probabilities[index]), 0, 2 * Math.PI);
    ctx.fill();
  });

  const path = state.actual.map(project);
  const estimate = state.decoded.map(project);
  polyline(ctx, path, actualColor, 2.7);
  polyline(ctx, estimate, decodedColor, 2, [5, 4]);
  pointMarker(ctx, ...project(state.goal), 8.5, "star", ink);
  pointMarker(ctx, ...path.at(-1), 5, "circle", actualColor);
  pointMarker(ctx, ...estimate.at(-1), 5.5, "diamond", decodedColor);
}
