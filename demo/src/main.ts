import "./style.css";
import { makeChart, type Chart } from "./chart";
import { drawPlay, makeView, viewHeight, type View } from "./field";
import { valueAt } from "./play";
import type { ModelResult, Play, PlayEntry } from "./types";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const canvas = $<HTMLCanvasElement>("field");
const ctx = canvas.getContext("2d")!;
const scrub = $<HTMLInputElement>("scrub");
const toggle = $<HTMLButtonElement>("toggle");

// Numbers measured on the real film; each is in docs/SHOWCASE.md with how it was checked.
const TILES: [string, string][] = [
  ["78 / 78", "runs and passes on three games read off the screen and matched to the play-by-play"],
  ["66 / 66", "quarterbacks picked out at the snap, checked against official charting"],
  ["0.89 yd", "between a tracked player and the same player clicked by hand, five plays"],
  ["89.7%", "of 1,531 hand-labelled player positions found"],
];

let play: Play | null = null;
let view: View | null = null;
let chart: Chart | null = null;
let t = 0;
let t0 = 0;
let t1 = 1;
let playing = true;
let last = 0;

async function json<T>(path: string): Promise<T | null> {
  const r = await fetch(path);
  return r.ok ? ((await r.json()) as T) : null;
}

function fmt(v: unknown): string {
  return v == null ? "" : String(v);
}

function row(dl: HTMLElement, k: string, v: unknown): void {
  if (v == null || v === "") return;
  const dt = document.createElement("dt");
  dt.textContent = k;
  const dd = document.createElement("dd");
  dd.textContent = fmt(v);
  dl.append(dt, dd);
}

function showRead(p: Play): void {
  const i = p.info;
  const dl = $("read");
  dl.replaceChildren();
  row(dl, "Offense", [i.offense_look, i.personnel].filter(Boolean).join(" · "));
  row(dl, "Defense", [i.defense_look, i.package].filter(Boolean).join(" · "));
  row(dl, "Coverage", i.coverage_read);
  row(dl, "Pass rush", i.rushers != null ? `${i.rushers} rushers` : null);
  row(dl, "Charted", i.charted);
  if (p.throw) {
    const firm = p.throw.firm ? "" : " (not firm)";
    row(dl, "Threw to", `${p.throw.target}, option ${p.throw.rank} of ${p.throw.of}${firm}`);
  }
  row(dl, "Field tied by", i.anchored_by);
  row(dl, "Source", p.source);

  const opts = $("options");
  opts.replaceChildren();
  if (p.throw?.options?.length) {
    const h = document.createElement("h2");
    h.textContent = "Options at the throw";
    const table = document.createElement("table");
    table.innerHTML = "<thead><tr><th>Receiver</th><th>Exp. yd</th><th>Catch</th><th>Space</th></tr></thead>";
    const body = document.createElement("tbody");
    for (const o of p.throw.options) {
      const tr = document.createElement("tr");
      if (o.label === p.throw.target) tr.className = "picked";
      for (const cell of [o.label, o.expected.toFixed(1), `${Math.round(o.catch * 100)}%`, `${o.separation.toFixed(1)} yd`]) {
        const td = document.createElement("td");
        td.textContent = cell;
        tr.append(td);
      }
      body.append(tr);
    }
    table.append(body);
    opts.append(h, table);
  }
}

function showNow(): void {
  const el = $("now");
  if (!play) return;
  if (t < 0) {
    el.textContent = `Lining up: ${(-t).toFixed(1)} s to the snap.`;
    return;
  }
  const v = valueAt(play, t);
  if (play.throw && t >= play.throw.thrown_at) {
    el.textContent = t < play.throw.arrived_at ? `Ball in the air to ${play.throw.target}.` : `Thrown to ${play.throw.target}.`;
    return;
  }
  if (!v) {
    el.textContent = play.info.play_type === "run" ? "A run: the read is the formation and the box." : "";
    return;
  }
  const typical = v[4] != null ? `, a typical play here ${v[4].toFixed(1)}` : "";
  const c = v[3] != null ? `, ${Math.round(v[3] * 100)}% to be caught` : "";
  el.innerHTML = "";
  const strong = document.createElement("strong");
  strong.textContent = `${v[1].toFixed(1)} yd`;
  el.append("Best throw ", strong, ` to ${v[2]}${c}${typical}.`);
}

function resize(): void {
  if (!play) return;
  canvas.style.width = "100%";
  const w = canvas.clientWidth;
  view = makeView(play, w);
  const h = viewHeight(view);
  canvas.style.height = `${h}px`;
  canvas.width = Math.round(w * devicePixelRatio);
  canvas.height = Math.round(h * devicePixelRatio);
  ctx.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0);
  draw();
}

function draw(): void {
  if (!play || !view) return;
  drawPlay(ctx, view, play, t, { trails: $<HTMLInputElement>("trails").checked, labels: $<HTMLInputElement>("labels").checked });
  chart?.setTime(t);
  scrub.value = String(Math.round(((t - t0) / (t1 - t0)) * 1000));
  $("clock").textContent = t < 0 ? `${t.toFixed(1)} s` : `+${t.toFixed(1)} s`;
  showNow();
}

function seek(to: number): void {
  t = Math.min(t1, Math.max(t0, to));
  draw();
}

function frame(now: number): void {
  const dt = last ? (now - last) / 1000 : 0;
  last = now;
  if (playing && play) {
    t += dt * ($<HTMLInputElement>("speed").checked ? 0.5 : 1);
    if (t > t1 + 1.2) t = t0; // hold the end for a moment, then go again
    draw();
  }
  requestAnimationFrame(frame);
}

async function load(entry: PlayEntry): Promise<void> {
  const p = await json<Play>(`./export/plays/${entry.id}.json`);
  if (!p) return;
  play = p;
  t0 = p.frames[0]?.t ?? 0;
  t1 = p.frames[p.frames.length - 1]?.t ?? 1;
  t = t0;
  document.querySelectorAll("#play-list li").forEach((li) => li.classList.toggle("on", li.getAttribute("data-id") === p.id));
  $("play-title").textContent = fmt(p.info.play);
  $("play-result").textContent = [p.info.offense && p.info.defense ? `${p.info.offense} offense, ${p.info.defense} defense` : "", p.info.result]
    .filter(Boolean)
    .join(" · ");
  $("badge").hidden = !p.synthetic;
  $("legend").innerHTML = "";
  for (const [name, color] of [[`${p.info.offense ?? "Offense"} (offense)`, p.colors.offense], [`${p.info.defense ?? "Defense"} (defense)`, p.colors.defense],
    ["line of scrimmage", "#eceef2"], ["line to gain", "#ffd23f"], ["best throw now", "#3ddc97"]] as [string, string][]) {
    const s = document.createElement("span");
    const dot = document.createElement("i");
    dot.style.background = color;
    s.append(dot, name);
    $("legend").append(s);
  }
  chart = makeChart(p, t0, t1, seek);
  $("chart").replaceChildren(chart.svg);
  showRead(p);
  resize();
}

async function results(): Promise<void> {
  const tiles = $("tiles");
  for (const [big, small] of TILES) {
    const d = document.createElement("div");
    d.className = "tile";
    const b = document.createElement("b");
    b.textContent = big;
    const s = document.createElement("span");
    s.textContent = small;
    d.append(b, s);
    tiles.append(d);
  }
  const models = await json<{ results: ModelResult[] }>("./export/models.json");
  if (!models) return;
  const shown = models.results.filter((r) => !r.bins && (!r.when || r.when === "at the snap" || r.when === "2 s after the snap") && r.metric !== "log loss" && r.metric !== "Brier score");
  const table = document.createElement("table");
  table.className = "models";
  table.innerHTML = "<thead><tr><th>Model (held-out Big Data Bowl plays)</th><th>Result</th><th>Baseline</th><th>Plays</th></tr></thead>";
  const body = document.createElement("tbody");
  for (const r of shown) {
    const pct = r.metric === "accuracy";
    const f = (x: number) => (pct ? `${(x * 100).toFixed(1)}%` : String(x));
    const tr = document.createElement("tr");
    for (const cell of [`${r.model}, ${r.metric}${r.when ? `, ${r.when}` : ""}`, f(r.value), r.baseline != null ? `${f(r.baseline)} (${r.baseline_is})` : r.baseline_is, r.plays.toLocaleString()]) {
      const td = document.createElement("td");
      td.textContent = cell;
      tr.append(td);
    }
    body.append(tr);
  }
  table.append(body);
  $("models").replaceChildren(table);
}

async function main(): Promise<void> {
  const index = await json<{ plays: PlayEntry[] }>("./export/index.json");
  const list = $("play-list");
  const plays = index?.plays ?? [];
  for (const e of plays) {
    const li = document.createElement("li");
    li.setAttribute("data-id", e.id);
    const b = document.createElement("button");
    b.type = "button";
    const title = document.createElement("span");
    title.className = "t";
    title.textContent = e.synthetic ? "Sample play (made up)" : `${e.offense} vs ${e.defense} · ${e.type}`;
    const sub = document.createElement("span");
    sub.className = "s";
    sub.textContent = e.synthetic ? "shows the format with no real play published" : `${e.play.replace(/\s+/g, " ")} · ${e.result}`;
    b.append(title, sub);
    b.addEventListener("click", () => load(e));
    li.append(b);
    list.append(li);
  }
  const first = plays.find((p) => !p.synthetic) ?? plays[0];
  if (first) await load(first);
  results();
  requestAnimationFrame(frame);
}

toggle.addEventListener("click", () => {
  playing = !playing;
  toggle.textContent = playing ? "Pause" : "Play";
});
scrub.addEventListener("input", () => {
  playing = false;
  toggle.textContent = "Play";
  seek(t0 + (Number(scrub.value) / 1000) * (t1 - t0));
});
for (const id of ["trails", "labels"]) $(id).addEventListener("change", draw);
new ResizeObserver(() => resize()).observe(canvas.parentElement!);
document.addEventListener("keydown", (e) => {
  if (e.key === " " && e.target === document.body) {
    e.preventDefault();
    toggle.click();
  }
});
main();
