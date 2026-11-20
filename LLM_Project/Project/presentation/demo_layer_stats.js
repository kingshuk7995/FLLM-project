// Per-layer copies of the demo answer (problem 2754), original vs trained routers, and how the per-layer gain relates
// to the L_miss layer weights of the main run. Uses the demo's own simulator (simLayer in demo/index.html), so the
// numbers are the ones the page shows. The speaker scripts quote them (demo parts 1 and 2).
//
//   node presentation/demo_layer_stats.js        (from Project/)
"use strict";
const fs = require("fs");
const path = require("path");

const ROOT = path.join(__dirname, "..");
global.window = {};
require(path.join(ROOT, "demo", "demo_data.js"));
const D = window.DEMO_DATA;
const L = D.layers, K = D.k, E = D.experts, CAP = D.slots; // read by simLayer

const html = fs.readFileSync(path.join(ROOT, "demo", "index.html"), "utf8");
const src = html.match(/function simLayer[\s\S]*?\n}\n/)[0];
const simLayer = new Function("L", "K", "E", "CAP", src + "return simLayer;")(L, K, E, CAP);

const R = {};
for (const key of ["original", "ours"]) {
  const t = D.traces[key];
  const routes = new Uint8Array(Buffer.from(t.routes, "base64"));
  for (let i = 0; i < routes.length; i += K) routes.subarray(i, i + K).sort(); // as the page does
  R[key] = { T: t.tokens, routes, think: t.think_tokens, ref: t.reference };
}
const weights = JSON.parse(fs.readFileSync(path.join(ROOT, "moe-cache", "kaggle", "data", "layer_weights.json"), "utf8"));

const policies = ["fifo", "lru", "belady"];
const per = {};
for (const p of policies) per[p] = [...Array(L).keys()].map((l) => [simLayer(R.original, l, p, false), simLayer(R.ours, l, p, false)]);

console.log(`problem ${D.problem.id} (${D.problem.difficulty}), sample ${D.problem.sample}: ` +
  `${R.original.T} / ${R.ours.T} tokens, ${R.original.think} thinking`);
console.log("layer  weight   LRU original  LRU trained  ratio   Belady original  Belady trained");
for (let l = 0; l < L; l++) {
  const [a, b] = per.lru[l], [c, d] = per.belady[l];
  console.log(`${String(l).padStart(5)}  ${weights[l].toFixed(2).padStart(6)}   ${String(a).padStart(12)}  ` +
    `${String(b).padStart(11)}  ${(a / b).toFixed(2).padStart(5)}   ${String(c).padStart(15)}  ${String(d).padStart(14)}`);
}
for (const p of policies) {
  const o = per[p].reduce((s, x) => s + x[0], 0), t = per[p].reduce((s, x) => s + x[1], 0);
  const ok = o === R.original.ref[p] && t === R.ours.ref[p];
  console.log(`all layers, ${p}: ${o} vs ${t} (${(o / t).toFixed(2)}x), Python simulator ${ok ? "matches" : "DIFFERS"}`);
}

// thinking vs answer copies on layer 15 (the page's default layer)
for (const key of ["original", "ours"]) {
  const s = simLayer(R[key], 15, "lru", true);
  const think = s.cum[R[key].think - 1];
  console.log(`layer 15, LRU, ${key}: ${s.total} copies, ${think} during thinking (${(100 * think / s.total).toFixed(0)}%)`);
}

// Spearman rank correlation between layer weight and LRU gain
const rank = (xs) => {
  const idx = xs.map((x, i) => [x, i]).sort((a, b) => a[0] - b[0]);
  const r = new Array(xs.length);
  for (let i = 0; i < idx.length;) {
    let j = i;
    while (j + 1 < idx.length && idx[j + 1][0] === idx[i][0]) j++;
    for (let k = i; k <= j; k++) r[idx[k][1]] = (i + j) / 2 + 1;
    i = j + 1;
  }
  return r;
};
const pearson = (a, b) => {
  const n = a.length, ma = a.reduce((s, x) => s + x, 0) / n, mb = b.reduce((s, x) => s + x, 0) / n;
  let sab = 0, saa = 0, sbb = 0;
  for (let i = 0; i < n; i++) { sab += (a[i] - ma) * (b[i] - mb); saa += (a[i] - ma) ** 2; sbb += (b[i] - mb) ** 2; }
  return sab / Math.sqrt(saa * sbb);
};
const gain = per.lru.map(([a, b]) => a / b);
console.log(`Spearman(layer weight, LRU gain) over ${L} layers: ${pearson(rank(weights), rank(gain)).toFixed(2)}`);
