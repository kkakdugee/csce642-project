import { fit, flatAxes, ink, surface, ticks } from "./canvas.js";

// Keep these colors in sync with the scale and missing-data keys in app.css.
const missing = [157, 163, 164];
const palettes = {
  place: [
    [49, 35, 93], [40, 104, 141], [32, 164, 134], [185, 221, 84], [253, 237, 137]
  ],
  signed: [
    [49, 94, 161], [149, 189, 207], [245, 243, 234], [233, 154, 121], [170, 62, 55]
  ]
};

// Reuse one bin-sized raster per canvas without keeping discarded canvases alive.
const rasters = new WeakMap();

function heatmapRaster(canvas, values, range, colors) {
  const rows = values.length;
  const columns = values[0].length;
  let raster = rasters.get(canvas);
  if (!raster || raster.width !== columns || raster.height !== rows) {
    raster = document.createElement("canvas");
    raster.width = columns;
    raster.height = rows;
    rasters.set(canvas, raster);
  }

  const pixels = raster.getContext("2d").createImageData(columns, rows);
  const [minimum, maximum] = range;
  for (let row = 0; row < rows; row++) {
    for (let column = 0; column < columns; column++) {
      // Map rows increase upward in room coordinates; raster rows increase down.
      const value = values[rows - 1 - row][column];
      const pixelOffset = 4 * (row * columns + column);
      if (value === null || !Number.isFinite(value)) {
        pixels.data.set(missing, pixelOffset);
      } else {
        const fraction = maximum > minimum
          ? (value - minimum) / (maximum - minimum)
          : 0.5;
        const scaled = Math.min(1, Math.max(0, fraction)) * (colors.length - 1);
        const colorIndex = Math.min(colors.length - 2, Math.floor(scaled));
        for (let channel = 0; channel < 3; channel++) {
          const start = colors[colorIndex][channel];
          const end = colors[colorIndex + 1][channel];
          pixels.data[pixelOffset + channel] =
            start + (end - start) * (scaled - colorIndex);
        }
      }
      pixels.data[pixelOffset + 3] = 255;
    }
  }
  raster.getContext("2d").putImageData(pixels, 0, 0);
  return raster;
}

function drawHeatmapAxes(ctx, box, columns, rows, step, isCorrelation) {
  const startX = isCorrelation ? -(columns - 1) * step / 2 : 0;
  const startY = isCorrelation ? -(rows - 1) * step / 2 : 0;
  // Measurements sit at bin centers, half a cell inside the raster edges.
  const project = ([x, y]) => [
    box.x + (x - startX + step / 2) * box.scale,
    box.y + box.height - (y - startY + step / 2) * box.scale
  ];
  const xTicks = ticks(startX, startX + (columns - 1) * step, 3);
  const yTicks = ticks(startY, startY + (rows - 1) * step, 3);
  const names = isCorrelation ? ["Δx", "Δy"] : ["x", "y"];
  flatAxes(ctx, box, xTicks, yTicks, project, names, false);
  return project;
}

function drawPositionMarker(ctx, project, marker) {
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

export function drawHeatmap(canvas, values, range, kind, step, marker) {
  const area = surface(canvas);
  if (!area || !values.length || !values[0].length) {
    return;
  }
  const { ctx, width, height } = area;
  const rows = values.length;
  const columns = values[0].length;
  const isCorrelation = kind === "sac";
  const colors = isCorrelation ? palettes.signed : palettes.place;
  const raster = heatmapRaster(canvas, values, range, colors);
  const box = fit(width, height, columns * step, rows * step, {
    left: 31, top: 14, right: 18, bottom: 19
  });

  // Nearest-neighbor scaling preserves missing bins and sampling resolution.
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(raster, box.x, box.y, box.width, box.height);
  const project = drawHeatmapAxes(ctx, box, columns, rows, step, isCorrelation);
  if (marker && !isCorrelation) {
    drawPositionMarker(ctx, project, marker);
  }
}
