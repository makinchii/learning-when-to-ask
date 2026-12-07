/* The stage: the recorded episodes (episodes.js, written by scripts/demo_turn.py) replayed side by side on one clock. */
(() => {
"use strict";
const COPY = {
  never:    ["No questions", "Waits until it can see for itself"],
  everyone: ["Asks everyone", "Every neighbour, again and again"],
  cheat:    ["One well-timed question", "The ceiling: this rule peeks at the future"],
  learner:  ["Learned policy", "Trained to decide what to ask, and when"],
};
const EP = window.EPISODES, D = window.DEMO, HZ = 5, FOCUS = { x0: -23, x1: 23, y0: -41, y1: 19.5 };
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const C = { road: css("--road"), mark: css("--mark"), centre: css("--centre"), you: css("--you"), car: css("--car"), block: css("--block"),
            cross: css("--cross"), stop: css("--stop"), go: css("--go"), ink: css("--ink"), white: css("--white"), fog: css("--fog") };
const MONO = css("--mono");
document.documentElement.style.setProperty("--n", EP.length);

const signed = v => (v < 0 ? "−" : "+") + Math.abs(v).toFixed(2);
const panes = EP.map(ep => {
  const el = document.createElement("article");
  el.className = "pane";
  el.innerHTML = `<h2>${COPY[ep.mode][0]}</h2><p class="sub">${COPY[ep.mode][1]}</p>
    <div class="road"><canvas></canvas>
      <dl class="read"><div><dt>Questions</dt><dd class="q">0</dd></div><div><dt>Cost of questions</dt><dd class="c">0.00</dd></div></dl></div>
    <div class="foot"><div class="risk"><span class="lbl">Driver’s model: crash risk if it goes now</span><span class="val"></span>
      <div class="bar"><i></i><u style="left:${D.line * 100}%"></u><em style="left:calc(${D.line * 100}% + .6em)">goes when under ${Math.round(D.line * 100)}%</em></div></div>
      <div class="verdict"><b></b><span></span></div></div>`;
  document.getElementById("panes").append(el);
  const q = s => el.querySelector(s);
  return { ep, el, cv: q("canvas"), verdict: q(".verdict"), q: q(".q"), c: q(".c"), risk: q(".risk"), val: q(".val"), fill: q(".bar i"), fog: document.createElement("canvas") };
});

/* ---------- drawing one pane at a fractional step ---------- */
const [GX, GY, CELL] = D.grid, NX = (GX[1] - GX[0]) / CELL, NY = (GY[1] - GY[0]) / CELL;
const lerp = (a, b, t) => a + (b - a) * t;
const turn = (a, b, t) => a + (((b - a + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI) * t;

function fogImage(p, hex) {
  if (p.fogKey === hex) return p.fog;
  p.fogKey = hex; p.fog.width = NX; p.fog.height = NY;
  const g = p.fog.getContext("2d"), img = g.createImageData(NX, NY), bits = hex.padStart(NX * NY / 4, "0");
  const [r, gr, b] = C.fog.split(",").map(Number);
  for (let k = 0; k < NX * NY; k++)
    if ((parseInt(bits[k >> 2], 16) >> (3 - (k & 3))) & 1) img.data.set([r, gr, b, 125], k * 4);
  g.putImageData(img, 0, 0);
  return p.fog;
}

function vehicle(g, x, y, h, L, W, fill, stroke) {
  g.save(); g.translate(x, y); g.rotate(h);
  g.beginPath(); g.roundRect(-L / 2, -W / 2, L, W, Math.min(W, L) * .22); g.fillStyle = fill; g.fill();
  if (stroke) { g.lineWidth = .35; g.strokeStyle = stroke; g.stroke(); }
  g.fillStyle = "rgba(255,255,255,.55)"; g.beginPath(); g.roundRect(L * .18, -W * .36, L * .16, W * .72, .2); g.fill();   /* windscreen: which way it faces */
  g.restore();
}

function label(g, text, x, y, px, color, bg, s) {         /* text in screen pixels at a world point */
  g.save(); g.translate(x, y); g.scale(1 / s, 1 / s);
  g.font = `700 ${px}px ${MONO}`; g.textAlign = "center"; g.textBaseline = "middle";
  const w = g.measureText(text).width + px * .9;
  if (bg) { g.fillStyle = bg; g.beginPath(); g.roundRect(-w / 2, -px * .78, w, px * 1.56, px * .78); g.fill(); }
  g.fillStyle = color; g.fillText(text, 0, px * .04);
  g.restore();
}

function draw(p, f) {
  const steps = p.ep.steps, last = steps.length - 1, i = Math.min(Math.floor(f), last), t = i < last ? f - i : 0;
  const A = steps[i], B = steps[Math.min(i + 1, last)];
  const cv = p.cv, w = cv.clientWidth, h = cv.clientHeight, dpr = window.devicePixelRatio || 1;
  if (!w || !h) return;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const g = cv.getContext("2d");
  const s = Math.min(w / (FOCUS.x1 - FOCUS.x0), h / (FOCUS.y1 - FOCUS.y0)), px = Math.max(13, w * .036);
  g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
  g.translate(w / 2, h / 2); g.scale(s, s); g.translate(-(FOCUS.x0 + FOCUS.x1) / 2, -(FOCUS.y0 + FOCUS.y1) / 2);
  const left = (FOCUS.x0 + FOCUS.x1) / 2 - w / 2 / s, right = (FOCUS.x0 + FOCUS.x1) / 2 + w / 2 / s;

  /* roads: four lanes each way, a 24 m box */
  const roads = new Path2D(); roads.rect(-8, -200, 16, 400); roads.rect(-200, -8, 400, 16);
  g.fillStyle = C.road; g.fill(roads);
  g.lineWidth = .28; g.strokeStyle = C.centre; g.setLineDash([]);
  for (const sg of [-1, 1]) { g.beginPath(); g.moveTo(0, sg * 12); g.lineTo(0, sg * 200); g.moveTo(sg * 12, 0); g.lineTo(sg * 200, 0); g.stroke(); }
  g.strokeStyle = C.mark; g.setLineDash([3, 3]);
  for (const sg of [-1, 1]) for (const o of [-4, 4]) { g.beginPath(); g.moveTo(o, sg * 12); g.lineTo(o, sg * 200); g.moveTo(sg * 12, o); g.lineTo(sg * 200, o); g.stroke(); }
  g.setLineDash([]); g.lineWidth = .6;
  g.beginPath(); g.moveTo(0, 12); g.lineTo(8, 12); g.moveTo(-8, -12); g.lineTo(0, -12); g.moveTo(-12, -8); g.lineTo(-12, 0); g.moveTo(12, 0); g.lineTo(12, 8); g.stroke();

  /* every other car, then what the driver cannot see laid over the roads */
  const then = new Map(B.cars.map(c => [c[0], c]));
  let truck = null;
  for (const c of A.cars) {
    const n = then.get(c[0]) || c, x = lerp(c[1], n[1], t), y = lerp(c[2], n[2], t), hd = turn(c[3], n[3], t);
    if (c[6] === "truck") truck = [x, y];
    vehicle(g, x, y, hd, c[4], c[5], c[6] === "truck" || c[6] === "van" ? C.block : c[6] === "cross" ? C.cross : C.car);
  }
  g.save(); g.clip(roads); g.imageSmoothingEnabled = true; g.filter = `blur(${Math.max(1, s * .5)}px)`;
  g.drawImage(fogImage(p, A.fog), GX[0], GY[0], GX[1] - GX[0], GY[1] - GY[0]); g.restore();
  if (truck) label(g, "truck", truck[0] - 9.5, truck[1], px, C.ink, null, s);

  /* the ego, its questions and the answers */
  const ex = lerp(A.ego[0], B.ego[0], t), ey = lerp(A.ego[1], B.ego[1], t);
  const clampX = x => Math.max(left + 3, Math.min(right - 3, x));
  for (let k = Math.max(0, i - 3); k <= i; k++) for (const a of steps[k].asks) {
    const age = (f - k) / 4, tx = clampX(a[1]), ty = a[2];
    if (age > 1) continue;
    g.globalAlpha = 1 - age; g.strokeStyle = C.you; g.lineWidth = .5; g.setLineDash([1.2, 1.2]);
    g.beginPath(); g.moveTo(ex, ey); g.lineTo(tx, ty); g.stroke(); g.setLineDash([]);
    g.lineWidth = .45; g.beginPath(); g.arc(tx, ty, 1.5 + age * 4, 0, 7); g.stroke();
    label(g, "?", tx + 3.4, ty - 3.4, px * 1.1, C.white, C.you, s); g.globalAlpha = 1;       /* beside the car asked, not on it */
  }
  if (A.risk !== null) label(g, "can’t see", -4, -34.5, px, C.ink, "rgba(242,244,245,.94)", s);
  const where = { truck: truck, west: [left + 7, 6], east: [right - 7, -6] };
  for (const [slot, m] of Object.entries(A.said)) {
    if (!m || m[1] > 9) continue;
    let at = where[slot];
    if (!at) for (let k = i; k >= 0 && !at; k--) for (const a of steps[k].asks) if (a[0] === "lane" || a[0] === "car") at = [a[1], a[2]];
    if (!at) continue;
    g.globalAlpha = Math.min(1, (10 - m[1]) / 3);
    label(g, m[0] ? "car coming" : "clear", clampX(at[0]) + (slot === "truck" ? 10 : 0), at[1] - (slot === "truck" ? 0 : 4), px, C.white, m[0] ? C.stop : C.go, s);
    g.globalAlpha = 1;
  }
  vehicle(g, ex, ey, turn(A.ego[2], B.ego[2], t), 5, 2, C.you, C.white);
  label(g, "you", ex - 5.6, ey, px * 1.1, C.you, null, s);

  /* the numbers under the road */
  const done = f >= last;
  if (p.shown !== `${A.q}|${A.cost}|${A.risk}|${done}`) {
    p.shown = `${A.q}|${A.cost}|${A.risk}|${done}`;
    p.q.textContent = A.q;
    p.c.textContent = A.cost.toFixed(2); p.c.classList.toggle("hot", A.cost >= 1);
    const going = A.risk === null, ok = going || A.risk < D.line;
    p.risk.classList.toggle("ok", ok);
    p.val.textContent = going ? "Going" : Math.round(A.risk * 100) + "%";
    p.fill.style.width = going ? "0%" : Math.min(100, A.risk * 100) + "%";
    const good = p.ep.reason === "arrive";
    p.el.classList.toggle("done", done); p.verdict.classList.toggle("good", good && p.ep.return > 0); p.verdict.classList.toggle("paid", good && p.ep.return <= 0);
    p.verdict.firstChild.textContent = good ? `Across in ${Math.round(p.ep.time)} s` : p.ep.reason === "crash" ? "Crashed" : "Out of time";
    p.verdict.lastChild.innerHTML = `<small>score</small>${signed(p.ep.return)}`;
  }
}

/* ---------- one clock for every pane ---------- */
const END = Math.max(...EP.map(e => e.steps.length - 1));
const HOLD = 10 * HZ;                /* the ending stays up for 10 s of episode time (5 s at 2x) before it starts over */
let frame = 0, speed = 2, before = performance.now(), inView = true;
let playing = !matchMedia("(prefers-reduced-motion: reduce)").matches;
const clock = document.getElementById("clock"), play = document.getElementById("play");
function render() { for (const p of panes) draw(p, frame); clock.textContent = (Math.min(frame, END) / HZ).toFixed(1); play.textContent = playing ? "Pause" : "Play"; }
function tick(now) {
  if (!playing || !inView) return;
  frame += Math.min(now - before, 100) / 1000 * HZ * speed; before = now;      /* a tab left in the background does not jump ahead */
  if (frame >= END + HOLD) frame = 0;
  render();
  requestAnimationFrame(tick);
}
function go() { before = performance.now(); if (playing && inView) requestAnimationFrame(tick); }
function toggle() { playing = !playing; render(); go(); }
play.addEventListener("click", toggle);
addEventListener("keydown", e => {
  if (e.target.closest("summary, a, button, input")) return;
  if (e.code === "Space" && inView) { e.preventDefault(); toggle(); }
  else if (e.key === "r" || e.key === "R") { frame = 0; render(); }
  else if (e.key === "s" || e.key === "S") { speed = speed === 2 ? 1 : 2; document.getElementById("speed").textContent = speed + "×"; }
});
new ResizeObserver(render).observe(document.getElementById("panes"));
new IntersectionObserver(([e]) => { inView = e.isIntersecting; go(); }, { threshold: .15 }).observe(document.querySelector(".stage"));   /* rests while scrolled away */
const at = new URLSearchParams(location.search).get("t");        /* ?t=12 opens on that second, for checking a frame */
if (at) { frame = Math.min(END, at * HZ); playing = false; }
render();
document.fonts.ready.then(render);
go();
})();
