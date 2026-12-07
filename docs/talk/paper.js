/* The research sections: every number, table and chart comes from results.js (written by scripts/talk_data.py). */
(() => {
"use strict";
const R = window.RESULTS, D = R.driver.rows, RM = R.room.rules;
const signed = (v, d = 2) => (+v.toFixed(d) === 0 ? "" : v < 0 ? "−" : "+") + Math.abs(v).toFixed(d);
const num = t => `<span class="n">${t}</span>`;
const pct = v => Math.round(v * 100) + "%", pct1 = v => (v * 100).toFixed(1) + "%";
const pm = ([m, h]) => `${signed(m)} ± ${h.toFixed(2)}`;
const $ = id => document.getElementById(id);

/* ---------- numbers inside sentences ---------- */
const one = window.EPISODES.find(e => e.mode === "cheat"), end = one.steps[one.steps.length - 1];
R.x = { fewer: D["hand/bold"].crash / D["risk/none"].crash, one_cost: end.cost / end.q,
        everyone_gain: RM.everyone.score - RM.never.score, random_gain: RM.random.score - RM.never.score };
const FMT = { s2: signed, pct, pct1, pm, n0: v => Math.round(v), n1: v => v.toFixed(1), n2: v => v.toFixed(2), int: v => v.toLocaleString("en-US"), raw: v => v };
for (const el of document.querySelectorAll("[data-v]"))
  el.textContent = FMT[el.dataset.f](el.dataset.v.split(".").reduce((o, k) => o[k], R));

/* ---------- tables with a bar in the cell ---------- */
const meter = (v, max, bad, text) => `<div class="meter${bad ? " bad" : ""}"><i style="width:${Math.min(100, v / max * 100)}%"></i><b>${text}</b></div>`;
$("drivers").innerHTML = `<table>
  <thead><tr><th>Driver</th><th class="r">Score</th><th>Gets across</th><th>Crashes</th><th class="r">Out of<br>time</th></tr></thead><tbody>` +
  [["hand/bold", "Hand-written, bold"], ["hand/never", "Hand-written, careful"], ["risk/none", "World-model driver"]].map(([k, name]) =>
    `<tr${k === "risk/none" ? ' class="me"' : ""}><td class="name">${name}</td><td class="r">${signed(D[k].score)}</td>
     <td>${meter(D[k].across, 1, false, pct(D[k].across))}</td><td>${meter(D[k].crash, .25, true, pct1(D[k].crash))}</td><td class="r">${pct(D[k].timeout)}</td></tr>`).join("") + `</tbody></table>`;
$("asks").innerHTML = `<table>
  <thead><tr><th>World-model driver</th><th class="r">Score</th><th>Crashes</th><th class="r">Out of<br>time</th><th class="r">Questions</th></tr></thead><tbody>` +
  [["risk/none", "Never asks"], ["risk/ask", "Asks everyone"]].map(([k, name]) =>
    `<tr><td class="name">${name}</td><td class="r">${signed(D[k].score)}</td><td>${meter(D[k].crash, .05, true, pct1(D[k].crash))}</td>
     <td class="r">${pct(D[k].timeout)}</td><td class="r">${D[k].questions.toFixed(1)}</td></tr>`).join("") + `</tbody></table>`;

/* ---------- score against price: straight lines for the rules, dots for the learned policy ---------- */
const NAMES = { never: "Never asks", bold: "Never asks", everyone: "Asks everyone", truck_lane: "Asks the truck and the first car",
                truck_then_lane: "Truck, then the first car", cheat: "Peeks at the future (the ceiling)" };
const SHORT = { never: "never asks", bold: "never asks", everyone: "everyone", truck_lane: "truck + first car", truck_then_lane: "truck, then first car", cheat: "peeks at the future" };
let charts = 0;
function chart(host, o) {         /* o: unit, rules {key: {score, bits}}, never, simple, points [{u, score, q}], about */
  const W = 880, H = 400, m = { l: 58, r: 132, t: 16, b: 58 }, U = 10, id = "clip" + charts++;
  const series = [[o.never, "--s-never"], ["everyone", "--s-everyone"], [o.simple, "--s-simple"], ["cheat", "--s-best"]].filter(([k]) => o.rules[k]);
  const at = (k, u) => o.rules[k].score - u * o.unit * o.rules[k].bits / 100;
  const pts = o.points || [];
  const vals = [at(o.never, 0), at("cheat", 0), at("cheat", U), ...pts.map(p => p.score)];
  const lo = Math.floor((Math.min(...vals) - .3) * 5) / 5, hi = Math.ceil((Math.max(...vals, at("everyone", 0)) + .06) * 5) / 5;
  const x = u => m.l + u / U * (W - m.l - m.r), y = v => m.t + (hi - v) / (hi - lo) * (H - m.t - m.b);
  let g = `<defs><clipPath id="${id}"><rect x="${m.l}" y="${m.t}" width="${W - m.l - m.r}" height="${H - m.t - m.b}"/></clipPath></defs>`;
  for (let v = lo; v <= hi + 1e-9; v += .2)
    g += `<line class="grid" x1="${m.l}" x2="${W - m.r}" y1="${y(v)}" y2="${y(v)}"/><text x="${m.l - 10}" y="${y(v) + 4.5}" text-anchor="end">${signed(v, 1)}</text>`;
  for (let u = 0; u <= U; u += 2)
    g += `<line class="axis" x1="${x(u)}" x2="${x(u)}" y1="${H - m.b}" y2="${H - m.b + 6}"/><text x="${x(u)}" y="${H - m.b + 22}" text-anchor="middle">${u ? u + "×" : "free"}</text>`;
  g += `<line class="axis" x1="${m.l}" x2="${W - m.r}" y1="${H - m.b}" y2="${H - m.b}"/>
        <text x="${m.l}" y="${H - 8}">Price of a question. 1× is ${o.about ? "about " : ""}the price where asking everyone stops being worth it.</text>
        <text x="${m.l}" y="${m.t - 4}" style="display:none">score</text>`;
  const steep = [];
  for (const [k, c] of series) {
    g += `<path class="line" clip-path="url(#${id})" style="stroke:var(${c})" d="M${x(0)} ${y(at(k, 0))}L${x(U)} ${y(at(k, U))}"/>`;
    if (at(k, U) >= lo) g += `<text class="name" x="${W - m.r + 10}" y="${y(at(k, U)) + 4.5}">${SHORT[k]}</text>`;
    else steep.push(k);
  }
  steep.forEach((k, j) => {        /* lines that leave through the floor are named beside themselves, the first on its left */
    const v = lo + (hi - lo) * (j ? .2 : .08), u = (o.rules[k].score - v) / (o.unit * o.rules[k].bits / 100);
    g += `<text class="name" x="${x(u) + (j ? 10 : -10)}" y="${y(v) + 4.5}" text-anchor="${j ? "start" : "end"}">${SHORT[k]}</text>`;
  });
  if (pts.length) {
    g += `<path class="line" style="stroke:var(--s-learned)" d="${pts.map((p, i) => (i ? "L" : "M") + x(p.u) + " " + y(p.score)).join("")}"/>` +
         pts.map(p => `<circle cx="${x(p.u)}" cy="${y(p.score)}" r="6.5" style="fill:var(--s-learned);stroke:var(--paper);stroke-width:2"/>`).join("") +
         `<text class="name" x="${x(pts[0].u) + 12}" y="${y(pts[0].score) - 12}">learned policy</text>`;
  }
  g += `<line class="cross" y1="${m.t}" y2="${H - m.b}"/><rect class="hit" x="${m.l}" y="${m.t}" width="${W - m.l - m.r}" height="${H - m.t - m.b}" fill="transparent"/>`;
  const key = (c, name, dot) => `<span><i class="${dot ? "dot" : ""}" style="background:var(${c})"></i>${name}</span>`;
  const cols = [0, 1, 2, 4, 8];
  host.innerHTML = `<div class="legend">${series.map(([k, c]) => key(c, NAMES[k])).join("")}${pts.length ? key("--s-learned", "Learned policy", true) : ""}</div>
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Score against the price of a question. The numbers are in the table below.">${g}</svg><div class="tip"></div>
    <details><summary>Show the numbers</summary><table><thead><tr><th>Score at price</th>${cols.map(u => `<th class="r">${u ? u + "×" : "free"}</th>`).join("")}</tr></thead><tbody>` +
    series.map(([k]) => `<tr><td>${NAMES[k]}</td>${cols.map(u => `<td class="r">${signed(at(k, u))}</td>`).join("")}</tr>`).join("") +
    (pts.length ? `<tr><td>Learned policy</td>${cols.map(u => { const p = pts.find(p => p.u === u); return `<td class="r">${p ? signed(p.score) : ""}</td>`; }).join("")}</tr>` : "") +
    `</tbody></table></details>`;
  const svg = host.querySelector("svg"), tip = host.querySelector(".tip"), cross = host.querySelector(".cross");
  const move = e => {
    const box = svg.getBoundingClientRect(), u = Math.max(0, Math.min(U, ((e.clientX - box.left) / box.width * W - m.l) / (W - m.l - m.r) * U));
    const near = pts.find(p => Math.abs(p.u - u) < .4), uu = near ? near.u : Math.round(u * 4) / 4;
    cross.setAttribute("x1", x(uu)); cross.setAttribute("x2", x(uu)); cross.style.opacity = .5;
    tip.innerHTML = `<b>${uu ? uu + "× the price" : "free"}</b>` + series.map(([k, c]) => `<div><i style="background:var(${c})"></i>${NAMES[k]}: ${signed(at(k, uu))}</div>`).join("") +
      (near ? `<div><i style="background:var(--s-learned)"></i>Learned policy: ${signed(near.score)}, ${near.q.toFixed(1)} questions</div>` : "");
    const left = x(uu) / W * box.width;
    tip.style.opacity = 1; tip.style.top = "56px";
    tip.style.left = left > box.width * .6 ? "" : left + 14 + "px"; tip.style.right = left > box.width * .6 ? box.width - left + 14 + "px" : "";
  };
  host.querySelector(".hit").addEventListener("pointermove", move);
  host.querySelector(".hit").addEventListener("pointerleave", () => { tip.style.opacity = 0; cross.style.opacity = 0; });
}
chart($("room-chart"), { unit: R.room.unit, rules: RM, never: "never", simple: "truck_lane" });

/* ---------- the learned policy: whichever results exist ---------- */
const RULE = { "never ask (bold)": "never asking", "never ask (cautious)": "never asking", "truck, then the first car in line": "truck, then first car" };
const WHO = { truck: "the truck", lane: "the first car in the hidden lane", car: "the car it already sees", west: "the cross street, west", east: "the cross street, east" };
function entry(e) {
  const tick = b => `<b class="${b ? "ok" : "no"}">${b ? "Met" : "Not met"}</b>`;
  const n2 = e.prices.filter(p => p.ok2).length, n3 = e.prices.filter(p => p.ok3).length;
  const simple = e.rules.truck_then_lane && e.prices.some(p => /then/.test(p.best_rule)) ? "truck_then_lane" : "truck_lane";
  const rows = e.prices.map(p => {
    const ceiling = p.cheat;                    /* the peeking rule's lead over the best simple rule */
    return `<tr><td>${Math.round(p.price / e.unit)}×</td><td class="r">${signed(p.learner)}</td><td class="r">${p.q.toFixed(1)}</td><td class="r">${pm(p.never)}</td><td class="r">${pm(p.random)}</td>
      <td class="r">${pm(p.best)}</td><td class="r">${ceiling > 0 ? pct(Math.max(0, p.best[0]) / ceiling) : ""}</td><td>${RULE[p.best_rule] || p.best_rule}</td></tr>`; }).join("");
  const who = Object.entries(e.share).sort((a, b) => b[1] - a[1]).map(([k, v]) =>
    `<tr><td class="name">${WHO[k][0].toUpperCase() + WHO[k].slice(1)}</td><td>${meter(v, 1, false, pct(v))}</td></tr>`).join("");
  const top1 = Object.entries(e.share).sort((a, b) => b[1] - a[1])[0];
  const box = document.createElement("div");
  box.innerHTML = `<figure>
      <h3>With the ${e.driver}: ${e.n.toLocaleString("en-US")} ${e.fresh ? "fresh" : "tuning"} episodes, ${e.runs} training runs</h3>
      <table class="spread"><thead><tr><th>Price</th><th class="r">Score</th><th class="r">Questions<br>an episode</th><th class="r">Over never<br>asking</th><th class="r">Over random<br>asking</th><th class="r">Over the best<br>simple rule</th>
        <th class="r">Share of<br>the gap</th><th>Best simple rule<br>at that price</th></tr></thead><tbody>${rows}</tbody></table>
      <figcaption>Seeds ${e.seeds}. Score is the mean of the ${e.runs} runs; differences are on the same episodes, &plusmn; a 95% interval. ${e.never === "bold" ? "Never asking means the bold hand-written driver with no questions: it scores better than the careful one, so it is the harder one to beat. " : ""}Random asking asks as often as the learned policy does. Share of the gap: how far the policy gets from the best simple rule towards the rule that peeks at the future.</figcaption>
      <ul class="checks" aria-label="Checks written before the run">
        <li>${tick(e.bars[0])} Crashes per crossing attempt: ${pct1(e.crash_l)}, against ${pct1(e.crash_n)} for the same driver never asking. The check allows a difference inside the margin of error.</li>
        <li>${tick(e.bars[1])} Beats never asking and random asking at 2 of 3 prices: ${n2} of 3.</li>
        <li>${tick(e.bars[2])} Beats the best simple rule at 2 of 3 prices: ${n3} of 3.</li>
      </ul>
    </figure>
    <figure><h3>The same result against price</h3><div class="chart"></div>${e.unit !== R.room.unit ? `<figcaption>Answers are worth more to the ${e.driver}, so it was tested at higher prices: a question at 1× here costs ${(e.unit / R.room.unit).toFixed(1)} times what it costs at 1× in the chart in the section above.</figcaption>` : ""}</figure>
    <div class="split" style="margin-top:48px"><div style="--track:150px"><h3>Whom it asks</h3><table><tbody>${who}</tbody></table></div>
      <p style="margin-top:2.2em">Most of its questions go to ${WHO[top1[0]]}: ${num(pct(top1[1]))} of them. It asks ${num(e.prices[e.prices.length - 1].q.toFixed(1))} to ${num(e.prices[0].q.toFixed(1))} times an episode, fewer as the price goes up, where asking everyone takes about ${num(Math.round(e.rules.everyone.questions))} with this driver.</p></div>`;
  chart(box.querySelector(".chart"), { unit: e.unit, rules: e.rules, never: e.never, simple, about: e.unit !== R.room.unit,
                                       points: e.prices.map(p => ({ u: Math.round(p.price / e.unit), score: p.learner, q: p.q })) });
  return box;
}
const L = R.learner, risk = L.filter(e => e.id.startsWith("risk")), final = risk.find(e => e.id === "risk_test"), tune = risk.find(e => e.id === "risk_tune");
const hand = L.find(e => e.id === "hand_test");
const show = final ? (final.passed ? [final] : [hand, final]) : tune ? [hand, tune] : [hand];
const met = e => e.bars.filter(Boolean).length;
const top = show[0], p0 = top.prices[0];
const status = final && final.passed ? `Trained against the world-model driver and tested once on ${final.n.toLocaleString("en-US")} fresh episodes, it met all three checks written down beforehand.`
  : final ? `Trained against the world-model driver, it met its checks on tuning episodes but only ${met(final)} of 3 on its one final test on fresh episodes. Those numbers are shown second. The result shown first is the earlier one, with the hand-written careful driver, which passed its final test.`
  : tune ? `Trained against the world-model driver, it has met ${met(tune)} of its 3 checks on tuning episodes${tune.passed ? "; its one final test on fresh episodes is not in yet" : ""}. Those numbers are shown second. The result shown first is the earlier one, with the hand-written careful driver, which passed its final test.`
  : `The version trained against the world-model driver is not on this page yet. The result below is the same method with the hand-written careful driver, which passed its final test.`;
$("learned-body").innerHTML = `<p class="lede">With the ${top.driver}, at the lowest price tested, the learned policy scores ${num(pm(p0.never))} over never asking and ${num(pm(p0.random))} over random asking at the same rate, with ${num(p0.q.toFixed(1))} questions an episode.</p>
  <p class="status"><b>Where this stands</b>${status}</p>`;
for (const e of show) $("learned-body").append(entry(e));

/* ---------- what holds, and what doesn't ---------- */
const wonIn = (e, k) => e.prices.filter(p => p[k][0] - p[k][1] > 0).length, won = k => wonIn(top, k);
const share = top.prices.map(p => Math.max(0, p.best[0]) / p.cheat).slice(0, 2);
$("holds").innerHTML = [
  `A driver that reads its risk from a learned world model beats both hand-written drivers when nobody asks (${num(pm(R.driver.over_bold))} over the better one, fresh episodes).`,
  `Answers are worth ${num(pm(R.driver.from_asking))} to that driver when they are free, and cut its crashes from ${num(pct1(D["risk/none"].crash))} to ${num(pct1(D["risk/ask"].crash))}.`,
  `On fresh episodes with the ${top.driver}, a learned request policy beats random asking at the same rate at ${won("random")} of 3 prices and never asking at ${won("never")} of 3.`,
].map(t => `<li>${t}</li>`).join("");
$("caveats").innerHTML = [
  `One road, and one that was adjusted until missing information mattered.`,
  `Only go-or-wait is model-based. The approach to the line is hand-written.`,
  `When both ask everyone, the careful hand-written driver still scores ${num(Math.abs(R.driver.behind_hand[0]).toFixed(2))} higher than the world-model driver.`,
  `The learned policy gets ${num(pct(share[1]))} to ${num(pct(share[0]))} of the way from the best simple rule to the peeking rule at the two lower prices, and almost none of it at the highest.`,
  top.id === "hand_test" ? `In the test with the hand-written driver, I changed the crash check from crashes per episode to crashes per crossing attempt after a tuning run, before the final test.` : "",
  final && final.passed ? "" : final ? `Together they fall short: with the world-model driver, on fresh episodes, the learned policy beats random asking at ${wonIn(final, "random")} of 3 prices but never asking at only ${wonIn(final, "never")} of 3, and the check needed 2.`
    : `The driver and the request policy have each passed with fresh episodes, but not yet together.`,
].filter(Boolean).map(t => `<li>${t}</li>`).join("");
})();
