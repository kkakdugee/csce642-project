import { drawArena, drawHeatmap } from "./plots.js";

const byId = id => document.getElementById(id);
const arena = byId("arena");
const panels = {};
const view = { yaw: -0.6, pitch: 0.48 };
let state, timer, animation, drag;
let queue = Promise.resolve();

function changeUnit(kind, direction) {
  send(kind, s => {
    const [index, count] = kind === "place"
      ? [s.placeUnit, s.placeCount] : [s.gridUnit, s.gridCount];
    return (index + count + direction) % count;
  });
}

function makePanel(kind, heading) {
  const el = byId("map-panel").content.firstElementChild.cloneNode(true);
  el.classList.add(kind);
  el.querySelector("h2 span").textContent = heading;
  const segments = el.querySelector(".segments");
  if (kind === "unit") {
    segments.remove();
    el.querySelector(".quantity").textContent = "Signed activity (per-unit scale)";
    el.querySelector(".map-note").textContent = "Does this unit respond at regularly spaced locations?";
  } else {
    for (const button of segments.children) {
      button.onclick = () => send("target", button.dataset.source === "target");
    }
  }
  const expand = el.querySelector(".expand");
  expand.hidden = !document.fullscreenEnabled;
  expand.onclick = () => document.fullscreenElement ? document.exitFullscreen() : el.requestFullscreen();
  el.addEventListener("fullscreenchange", () => {
    const label = document.fullscreenElement ? "Exit full screen" : "Expand maps";
    expand.setAttribute("aria-label", label);
    expand.title = label;
  });
  for (const [selector, delta] of [[".prev", -1], [".next", 1]]) {
    const button = el.querySelector(selector);
    button.setAttribute("aria-label", (delta < 0 ? "Previous " : "Next ") + heading.toLowerCase());
    button.onclick = () => changeUnit(kind, delta);
  }
  const [field, sac] = el.querySelectorAll("canvas");
  field.setAttribute("aria-label", heading + " spatial activity map");
  sac.setAttribute("aria-label", heading + " spatial autocorrelogram");
  byId("maps").append(el);
  return { field, sac, el, output: el.querySelector("output"), ticks: el.querySelectorAll(".field .scale span") };
}

panels.place = makePanel("place", "Place-cell output");
panels.unit = makePanel("unit", "Hidden unit");

function format(value) {
  return Number(value.toPrecision(3)).toString();
}

function paintMaps() {
  const at = state.actual.at(-1);
  for (const kind of ["place", "unit"]) {
    const panel = panels[kind];
    const range = state[kind + "Range"];
    drawHeatmap(panel.field, state[kind + "Map"], range, kind, state.step, at);
    drawHeatmap(panel.sac, state[kind + "Sac"], [-1, 1], "sac", state.step);
    panel.ticks.forEach((label, i) => { label.textContent = format(range[i]); });
  }
}

function paintArena(previous) {
  cancelAnimationFrame(animation);
  const moved = previous && previous.episode === state.episode && previous.elapsed + 1 === state.elapsed;
  if (!moved || matchMedia("(prefers-reduced-motion: reduce)").matches) {
    drawArena(arena, state, view);
    return;
  }
  // Interpolate the moving markers only. Spatial measurements use discrete model steps.
  const start = performance.now();
  function frame(time) {
    const t = Math.min(1, Math.max(0, (time - start) / 115));
    const visible = { ...state };
    for (const key of ["actual", "decoded"]) {
      const path = state[key].slice();
      const last = path.at(-1), before = previous[key].at(-1);
      path[path.length-1] = last.map((x, i) => before[i] + (x - before[i]) * t);
      visible[key] = path;
    }
    drawArena(arena, visible, view);
    if (t < 1) animation = requestAnimationFrame(frame);
  }
  animation = requestAnimationFrame(frame);
}

function update(next) {
  const previous = state;
  state = next;
  const dim = state.shape.length, depth = dim === 3;
  if (!previous) {
    byId("model-info").replaceChildren();
    const file = document.createElement("span");
    file.className = "file";
    file.textContent = state.checkpoint;
    byId("model-info").append(file, " · " + state.shape.join(" × ") + " positions");
    byId("map-help").textContent = `Each step records all ${state.placeCount} place-cell outputs and all ${state.gridCount} hidden units. Use ‹ and › to see how another unit responded during the same walk.`;
    const extent = state.shape.map(n => format((n-1) * state.step));
    byId("extent").textContent = extent.join(" × ") + " room units";
    byId("orbit-tip").hidden = byId("z-keys").hidden = !depth;
    arena.classList.toggle("orbit", depth);
    byId("play").disabled = byId("new").disabled = byId("clear").disabled = false;
  }
  const live = state.running;
  byId("run-state").textContent = live ? "Running" : "Paused";
  byId("run-state").parentElement.classList.toggle("live", live);
  byId("play").innerHTML = live ? '<span class="play-icon" aria-hidden="true">Ⅱ</span>Pause' : '<span class="play-icon" aria-hidden="true">▶</span>Play random walk';
  byId("episode").textContent = state.episode;
  byId("step").innerHTML = state.elapsed + " <small>/ " + state.maxSteps + "</small>";
  byId("distance").innerHTML = state.error.toFixed(2) + " <small>units</small>";
  const plane = depth ? "Z " + format(state.actual.at(-1)[2]) + " · " : "";
  const total = state.shape[0] * state.shape[1];
  byId("room-note").textContent = [state.message, plane + state.coverage + " / " + total + " mapped locations"].filter(Boolean).join(" · ");
  for (const [kind, index, count] of [["place", state.placeUnit, state.placeCount], ["unit", state.gridUnit, state.gridCount]]) {
    const ordinal = (index + 1) + " of " + count;
    if (panels[kind].output.value !== ordinal) panels[kind].output.value = ordinal;
    const hasCorrelation = state[kind + "Sac"].some(row => row.some(value => value !== null));
    panels[kind].el.querySelector(".sac figcaption").textContent =
      hasCorrelation ? "Spatial autocorrelogram" : "Autocorrelogram · waiting for overlap";
  }
  if (previous?.showTarget !== state.showTarget) {
    const place = panels.place.el;
    place.querySelector(".quantity").textContent = state.showTarget ? "Target probability" : "Predicted probability";
    place.querySelector(".field .missing").hidden = state.showTarget;
    place.querySelector(".map-note").textContent = state.showTarget
      ? "Expected response at every location."
      : "Average response at each visited location, across episodes until you clear the maps.";
  }
  byId("sampling").textContent = state.observations.toLocaleString() +
    (state.observations === 1 ? " observation" : " observations");
  for (const button of panels.place.el.querySelectorAll(".segments button")) {
    const selected = (button.dataset.source === "target") === state.showTarget;
    button.setAttribute("aria-pressed", selected);
  }
  paintMaps();
  paintArena(previous);
}

async function request(name, value) {
  let response;
  if (name) {
    response = await fetch("/api/command", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, value })
    });
  } else {
    response = await fetch("/api/state");
  }
  if (!response.ok) throw new Error(await response.text());
  update(await response.json());
}

function schedule() {
  clearTimeout(timer);
  if (!state || document.hidden) return;
  timer = state.running ? setTimeout(() => send("tick"), 145) : setTimeout(() => send(), 1200);
}

function send(name, value) {
  clearTimeout(timer);
  // Serialize commands so a slow frame cannot supersede a pause or unit change.
  queue = queue.then(async () => {
    const argument = typeof value === "function" ? value(state) : value;
    await request(name, argument);
    byId("error").hidden = true;
    schedule();
  }).catch(error => {
    clearTimeout(timer);
    byId("error").hidden = false;
    byId("error").textContent = "Simulator connection failed. Refresh to reconnect. " + error.message;
    byId("run-state").textContent = "Disconnected";
    byId("run-state").parentElement.classList.remove("live");
  });
}

byId("play").onclick = () => send("play", s => !s.running);
byId("new").onclick = () => send("new");
byId("clear").onclick = () => send("clear");
const moves = ["ArrowRight", "ArrowLeft", "ArrowUp", "ArrowDown", "PageUp", "PageDown"];
document.addEventListener("keydown", event => {
  if (!state || event.ctrlKey || event.metaKey || event.altKey) return;
  const action = moves.indexOf(event.key);
  if (action >= 0 && action < state.shape.length * 2) send("move", action);
  else if (event.key === " " && event.target.tagName !== "BUTTON") send("play", s => !s.running);
  else if (event.key === "n") send("new");
  else if (event.key === "m") send("target", s => !s.showTarget);
  else if (event.key === "[" || event.key === "]") changeUnit("unit", event.key === "[" ? -1 : 1);
  else if (event.key === "," || event.key === ".") changeUnit("place", event.key === "," ? -1 : 1);
  else return;
  event.preventDefault();
});

arena.addEventListener("pointerdown", event => {
  if (state?.shape.length !== 3) return;
  drag = [event.clientX, event.clientY];
  arena.setPointerCapture(event.pointerId);
});
arena.addEventListener("pointermove", event => {
  if (!drag) return;
  view.yaw += (event.clientX - drag[0]) * 0.009;
  view.pitch = Math.max(-1.32, Math.min(1.32, view.pitch + (event.clientY - drag[1]) * 0.008));
  drag = [event.clientX, event.clientY];
  drawArena(arena, state, view);
});
arena.addEventListener("lostpointercapture", () => { drag = null; });
const resize = new ResizeObserver(() => {
  if (state) { drawArena(arena, state, view); paintMaps(); }
});
for (const element of [arena, panels.place.field, panels.unit.field]) resize.observe(element);
document.addEventListener("visibilitychange", schedule);
send();
