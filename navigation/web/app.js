import { drawArena } from "./plots.js";
import { drawHeatmap } from "./heatmaps.js";

const byId = id => document.getElementById(id);
const arena = byId("arena");
const panels = {};
const view = { yaw: -0.6, pitch: 0.48 };

// Animation finishes before the next tick; the server gates ticks at 140 ms.
const animationDuration = 115;
const runningDelay = 145;
const pausedDelay = 1200;

let state;
let pollTimer;
let arenaAnimation;
let dragPosition;
let queue = Promise.resolve();

// Panel construction and controls.
function changeUnit(kind, direction) {
  send(kind, current => {
    const [index, count] = kind === "place"
      ? [current.placeUnit, current.placeCount]
      : [current.gridUnit, current.gridCount];
    return (index + count + direction) % count;
  });
}

function configureFullscreen(element) {
  const expand = element.querySelector(".expand");
  expand.hidden = !document.fullscreenEnabled;
  expand.onclick = () => document.fullscreenElement
    ? document.exitFullscreen()
    : element.requestFullscreen();

  element.addEventListener("fullscreenchange", () => {
    const label = document.fullscreenElement ? "Exit full screen" : "Expand maps";
    expand.setAttribute("aria-label", label);
    expand.title = label;
  });
}

function makePanel(kind, heading) {
  const element = byId("map-panel").content.firstElementChild.cloneNode(true);
  element.classList.add(kind);
  element.querySelector("h2 span").textContent = heading;

  const segments = element.querySelector(".segments");
  if (kind === "unit") {
    segments.remove();
    element.querySelector(".quantity").textContent =
      "Signed activity (per-unit scale)";
    element.querySelector(".map-note").textContent =
      "Does this unit respond at regularly spaced locations?";
  } else {
    for (const button of segments.children) {
      button.onclick = () => send("target", button.dataset.source === "target");
    }
  }

  configureFullscreen(element);
  for (const [selector, direction] of [[".prev", -1], [".next", 1]]) {
    const button = element.querySelector(selector);
    const label = (direction < 0 ? "Previous " : "Next ") + heading.toLowerCase();
    button.setAttribute("aria-label", label);
    button.onclick = () => changeUnit(kind, direction);
  }

  const [field, sac] = element.querySelectorAll("canvas");
  field.setAttribute("aria-label", heading + " spatial activity map");
  sac.setAttribute("aria-label", heading + " spatial autocorrelogram");
  byId("maps").append(element);
  return {
    field,
    sac,
    element,
    output: element.querySelector("output"),
    ticks: element.querySelectorAll(".field .scale span")
  };
}

panels.place = makePanel("place", "Place-cell output");
panels.unit = makePanel("unit", "Hidden unit");

// Drawing and labels from the latest server snapshot.
function format(value) {
  return Number(value.toPrecision(3)).toString();
}

function paintMaps() {
  const position = state.actual.at(-1);
  for (const kind of ["place", "unit"]) {
    const panel = panels[kind];
    const range = state[kind + "Range"];
    drawHeatmap(panel.field, state[kind + "Map"], range, kind, state.step, position);
    drawHeatmap(panel.sac, state[kind + "Sac"], [-1, 1], "sac", state.step);
    panel.ticks.forEach((label, index) => {
      label.textContent = format(range[index]);
    });
  }
}

function paintArena(previous) {
  cancelAnimationFrame(arenaAnimation);
  const moved = previous && previous.episode === state.episode &&
    previous.elapsed + 1 === state.elapsed;
  if (!moved || matchMedia("(prefers-reduced-motion: reduce)").matches) {
    drawArena(arena, state, view);
    return;
  }

  // Interpolate the moving markers only; map measurements use discrete steps.
  const start = performance.now();
  function frame(time) {
    const progress = Math.min(1, Math.max(0, (time - start) / animationDuration));
    const visible = { ...state };
    for (const key of ["actual", "decoded"]) {
      const path = state[key].slice();
      const last = path.at(-1);
      const before = previous[key].at(-1);
      path[path.length - 1] = last.map((position, axis) =>
        before[axis] + (position - before[axis]) * progress);
      visible[key] = path;
    }

    drawArena(arena, visible, view);
    if (progress < 1) {
      arenaAnimation = requestAnimationFrame(frame);
    }
  }
  arenaAnimation = requestAnimationFrame(frame);
}

function setupModelInfo() {
  byId("model-info").replaceChildren();
  const file = document.createElement("span");
  file.className = "file";
  file.textContent = state.checkpoint;
  byId("model-info").append(file, " · " + state.shape.join(" × ") + " positions");
  byId("map-help").textContent =
    `Each step records all ${state.placeCount} place-cell outputs and all ` +
    `${state.gridCount} hidden units. Use ‹ and › to see how another unit ` +
    "responded during the same walk.";

  const extent = state.shape.map(size => format((size - 1) * state.step));
  byId("extent").textContent = extent.join(" × ") + " room units";
  const is3D = state.shape.length === 3;
  byId("orbit-tip").hidden = !is3D;
  byId("z-keys").hidden = !is3D;
  arena.classList.toggle("orbit", is3D);
  byId("play").disabled = false;
  byId("new").disabled = false;
  byId("clear").disabled = false;
}

function updateStatus() {
  const running = state.running;
  byId("run-state").textContent = running ? "Running" : "Paused";
  byId("run-state").parentElement.classList.toggle("live", running);
  byId("play").innerHTML = running
    ? '<span class="play-icon" aria-hidden="true">Ⅱ</span>Pause'
    : '<span class="play-icon" aria-hidden="true">▶</span>Play random walk';
  byId("episode").textContent = state.episode;
  byId("step").innerHTML = state.elapsed + " <small>/ " + state.maxSteps + "</small>";
  byId("distance").innerHTML = state.error.toFixed(2) + " <small>units</small>";

  const plane = state.shape.length === 3
    ? "Z " + format(state.actual.at(-1)[2]) + " · "
    : "";
  const locations = state.shape[0] * state.shape[1];
  const coverage = plane + state.coverage + " / " + locations + " mapped locations";
  byId("room-note").textContent =
    [state.message, coverage].filter(Boolean).join(" · ");
}

function updatePanelLabels(previous) {
  const units = [
    ["place", state.placeUnit, state.placeCount],
    ["unit", state.gridUnit, state.gridCount]
  ];
  for (const [kind, index, count] of units) {
    const panel = panels[kind];
    const ordinal = (index + 1) + " of " + count;
    if (panel.output.value !== ordinal) {
      panel.output.value = ordinal;
    }
    const hasCorrelation = state[kind + "Sac"].some(row =>
      row.some(value => value !== null));
    panel.element.querySelector(".sac figcaption").textContent = hasCorrelation
      ? "Spatial autocorrelogram"
      : "Autocorrelogram · waiting for overlap";
  }

  const place = panels.place.element;
  if (previous?.showTarget !== state.showTarget) {
    place.querySelector(".quantity").textContent = state.showTarget
      ? "Target probability"
      : "Predicted probability";
    place.querySelector(".field .missing").hidden = state.showTarget;
    place.querySelector(".map-note").textContent = state.showTarget
      ? "Expected response at every location."
      : "Average response at each visited location, across episodes until you " +
        "clear the maps.";
  }

  const observationLabel = state.observations === 1 ? " observation" : " observations";
  byId("sampling").textContent = state.observations.toLocaleString() + observationLabel;
  for (const button of place.querySelectorAll(".segments button")) {
    const selected = (button.dataset.source === "target") === state.showTarget;
    button.setAttribute("aria-pressed", selected);
  }
}

function update(next) {
  const previous = state;
  state = next;
  if (!previous) {
    setupModelInfo();
  }
  updateStatus();
  updatePanelLabels(previous);
  paintMaps();
  paintArena(previous);
}

// Keep requests in order and poll only after the preceding response is drawn.
async function request(name, value) {
  let response;
  if (name) {
    response = await fetch("/api/command", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, value })
    });
  } else {
    response = await fetch("/api/state");
  }
  if (!response.ok) {
    throw new Error(await response.text());
  }
  update(await response.json());
}

function schedule() {
  clearTimeout(pollTimer);
  if (!state || document.hidden) {
    return;
  }
  pollTimer = state.running
    ? setTimeout(() => send("tick"), runningDelay)
    : setTimeout(() => send(), pausedDelay);
}

function send(name, value) {
  clearTimeout(pollTimer);
  // Serialize commands so a slow frame cannot supersede a pause or unit change.
  queue = queue.then(async () => {
    // Deferred arguments read the newest state when their queued request runs.
    const argument = typeof value === "function" ? value(state) : value;
    await request(name, argument);
    byId("error").hidden = true;
    schedule();
  }).catch(error => {
    clearTimeout(pollTimer);
    byId("error").hidden = false;
    byId("error").textContent =
      "Simulator connection failed. Refresh to reconnect. " + error.message;
    byId("run-state").textContent = "Disconnected";
    byId("run-state").parentElement.classList.remove("live");
  });
}

// Keyboard, camera, and page lifecycle events.
byId("play").onclick = () => send("play", current => !current.running);
byId("new").onclick = () => send("new");
byId("clear").onclick = () => send("clear");
const moves = [
  "ArrowRight", "ArrowLeft", "ArrowUp", "ArrowDown", "PageUp", "PageDown"
];
document.addEventListener("keydown", event => {
  if (!state || event.ctrlKey || event.metaKey || event.altKey) {
    return;
  }
  const action = moves.indexOf(event.key);
  if (action >= 0 && action < state.shape.length * 2) {
    send("move", action);
  } else if (event.key === " " && event.target.tagName !== "BUTTON") {
    send("play", current => !current.running);
  } else if (event.key === "n") {
    send("new");
  } else if (event.key === "m") {
    send("target", current => !current.showTarget);
  } else if (event.key === "[" || event.key === "]") {
    changeUnit("unit", event.key === "[" ? -1 : 1);
  } else if (event.key === "," || event.key === ".") {
    changeUnit("place", event.key === "," ? -1 : 1);
  } else {
    return;
  }
  event.preventDefault();
});

arena.addEventListener("pointerdown", event => {
  if (state?.shape.length !== 3) {
    return;
  }
  dragPosition = [event.clientX, event.clientY];
  arena.setPointerCapture(event.pointerId);
});
arena.addEventListener("pointermove", event => {
  if (!dragPosition) {
    return;
  }
  view.yaw += (event.clientX - dragPosition[0]) * 0.009;
  const pitch = view.pitch + (event.clientY - dragPosition[1]) * 0.008;
  view.pitch = Math.max(-1.32, Math.min(1.32, pitch));
  dragPosition = [event.clientX, event.clientY];
  drawArena(arena, state, view);
});
arena.addEventListener("lostpointercapture", () => {
  dragPosition = null;
});

const resize = new ResizeObserver(() => {
  if (state) {
    drawArena(arena, state, view);
    paintMaps();
  }
});
for (const element of [arena, panels.place.field, panels.unit.field]) {
  resize.observe(element);
}
document.addEventListener("visibilitychange", schedule);
send();
