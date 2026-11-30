// Canvas setup and axes shared by room and activity-map drawings.
export const ink = "#283f41";
export const muted = "#566e70";
const gridLine = "#d8e2e0";

export function surface(canvas) {
  const { width, height } = canvas.getBoundingClientRect();
  if (width < 1 || height < 1) {
    return null;
  }

  const ratio = window.devicePixelRatio || 1;
  const pixelWidth = Math.round(width * ratio);
  const pixelHeight = Math.round(height * ratio);
  if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
    canvas.width = pixelWidth;
    canvas.height = pixelHeight;
  }

  const ctx = canvas.getContext("2d");
  ctx.setTransform(pixelWidth / width, 0, 0, pixelHeight / height, 0, 0);
  ctx.clearRect(0, 0, width, height);
  ctx.font = '10px "Segoe UI", Arial, sans-serif';
  ctx.fillStyle = muted;
  ctx.textBaseline = "middle";
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  return { ctx, width, height };
}

export function ticks(minimum, maximum, intervals) {
  const raw = (maximum - minimum) / intervals;
  if (!(raw > 0)) {
    return [minimum];
  }

  const power = 10 ** Math.floor(Math.log10(raw));
  const fraction = raw / power;
  let multiple = 10;
  if (fraction < 1.5) {
    multiple = 1;
  } else if (fraction < 3) {
    multiple = 2;
  } else if (fraction < 7) {
    multiple = 5;
  }
  const step = power * multiple;

  // Include endpoints whose quotient differs from an integer by roundoff.
  const first = Math.ceil(minimum / step - 1e-9);
  const last = Math.floor(maximum / step + 1e-9);
  return Array.from({ length: last - first + 1 }, (_, index) =>
    (first + index) * step);
}

export function numberLabel(value) {
  return Number(value.toPrecision(4)).toString();
}

export function polyline(ctx, points, color, width, dash = []) {
  if (!points.length) {
    return;
  }
  ctx.beginPath();
  ctx.moveTo(points[0][0], points[0][1]);
  for (const [x, y] of points.slice(1)) {
    ctx.lineTo(x, y);
  }
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.setLineDash(dash);
  ctx.stroke();
  ctx.setLineDash([]);
}

export function fit(width, height, spanX, spanY, margins) {
  const { left, top, right, bottom } = margins;
  const availableX = Math.max(1, width - left - right);
  const availableY = Math.max(1, height - top - bottom);
  const scale = Math.min(availableX / spanX, availableY / spanY);
  const fittedWidth = spanX * scale;
  const fittedHeight = spanY * scale;
  return {
    x: left + (availableX - fittedWidth) / 2,
    y: top + (availableY - fittedHeight) / 2,
    width: fittedWidth,
    height: fittedHeight,
    scale
  };
}

export function flatAxes(ctx, box, xTicks, yTicks, project, names, grid) {
  const { x, y, width, height } = box;
  for (const value of xTicks) {
    const [screenX] = project([value, 0]);
    const points = [[screenX, grid ? y : y + height], [screenX, y + height + 3]];
    polyline(ctx, points, gridLine, 0.8);
    ctx.fillStyle = muted;
    ctx.textAlign = "center";
    ctx.fillText(numberLabel(value), screenX, y + height + 12);
  }
  for (const value of yTicks) {
    const [, screenY] = project([0, value]);
    const points = [[x - 3, screenY], [grid ? x + width : x, screenY]];
    polyline(ctx, points, gridLine, 0.8);
    ctx.fillStyle = muted;
    ctx.textAlign = "right";
    ctx.fillText(numberLabel(value), x - 6, screenY);
  }

  // Axis letters sit outside the numeric tick labels.
  ctx.fillStyle = ink;
  ctx.textAlign = "left";
  ctx.fillText(names[0], x + width + 5, y + height);
  ctx.textAlign = "center";
  ctx.fillText(names[1], x, y - 8);
}
