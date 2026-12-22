#!/usr/bin/env node
/**
 * Single-thread V8 latency of the family C models exported by system0.py, feature extraction included.
 *
 *   node latency.mjs <models-dir> [--smoke-test]
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const dir = process.argv[2];
const smoke = process.argv.includes("--smoke-test");
const { texts, signals } = JSON.parse(fs.readFileSync(path.join(dir, "inputs.json"), "utf-8"));

function load(name) {
  const meta = JSON.parse(fs.readFileSync(path.join(dir, `${name}.json`), "utf-8"));
  const t = {};
  for (const [k, info] of Object.entries(meta.tensors)) {
    const buf = fs.readFileSync(path.join(dir, `${name}.${k}.bin`));
    const copy = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
    t[k] = { data: info.dtype === "int8" ? new Int8Array(copy) : new Float32Array(copy), scale: info.scale };
  }
  return { ...meta, t };
}

function predict(m, text, sig) {
  const { B, d, t } = m;
  const cps = [32];
  for (const ch of text) cps.push(ch.codePointAt(0));
  cps.push(32);
  const counts = new Map();
  for (let n = 3; n <= 5; n++) {
    for (let i = 0; i + n <= cps.length; i++) {
      let h = 2166136261;
      for (let k = i; k < i + n; k++) h = Math.imul(h ^ cps[k], 16777619);
      const b = (h >>> 0) % B;
      counts.set(b, (counts.get(b) || 0) + 1);
    }
  }
  let norm = 0;
  for (const c of counts.values()) norm += c * c;
  norm = Math.sqrt(norm);
  const din = d + (m.kw ? 8 : 0);
  const p = new Float32Array(din);
  const E = t.E.data;
  for (const [b, c] of counts) {
    const w = (c / norm) * t.E.scale;
    for (let j = 0, o = b * d; j < d; j++) p[j] += w * E[o + j];
  }
  if (m.kw) for (let j = 0; j < 8; j++) p[d + j] = sig[j];
  const h = new Float32Array(d);
  const W1 = t.W1.data;
  for (let i = 0; i < din; i++) {
    const v = p[i] * t.W1.scale;
    for (let j = 0, o = i * d; j < d; j++) h[j] += v * W1[o + j];
  }
  for (let j = 0; j < d; j++) h[j] = Math.max(0, h[j] + t.b1.data[j]);
  let best = -Infinity, top = 0;
  const W2 = t.W2.data;
  for (let c = 0; c < 8; c++) {
    let s = t.b2.data[c];
    for (let j = 0; j < d; j++) s += h[j] * W2[j * 8 + c] * t.W2.scale;
    if (s > best) { best = s; top = c; }
  }
  return top;
}

const q = (a, p) => a[Math.min(a.length - 1, Math.floor(p * a.length))];
const report = { node: process.version, cpu: os.cpus()[0].model, prompts: texts.length, max_chars: Math.max(...texts.map((x) => x.length)), models: {} };
const long = texts.join(" ").slice(0, 1500); // the longest text production would ever pass (normalised and truncated)
for (const file of fs.readdirSync(dir).filter((f) => /^(C|D-C)-.*\.json$/.test(f)).sort()) {
  const name = file.slice(0, -5);
  const m = load(name);
  let mismatches = 0;
  const t0 = performance.now();
  predict(m, texts[0], signals[0]);
  const coldMs = performance.now() - t0;
  texts.forEach((x, i) => { if (predict(m, x, signals[i]) !== m.expected[i]) mismatches++; });
  const times = [], worst = [];
  for (let r = 0; r < (smoke ? 1 : 20); r++) {
    texts.forEach((x, i) => { const a = performance.now(); predict(m, x, signals[i]); times.push(performance.now() - a); });
  }
  for (let r = 0; r < (smoke ? 5 : 1000); r++) { const a = performance.now(); predict(m, long, signals[0]); worst.push(performance.now() - a); }
  times.sort((a, b) => a - b);
  worst.sort((a, b) => a - b);
  const f = (x) => Number(x.toFixed(4));
  report.models[name] = { p50_ms: f(q(times, 0.5)), p99_ms: f(q(times, 0.99)), chars1500_p99_ms: f(q(worst, 0.99)), first_call_ms: f(coldMs), parity_mismatches: mismatches };
  console.log(name.padEnd(10), JSON.stringify(report.models[name]));
}
if (!smoke) fs.writeFileSync(new URL("./artifacts/latency.json", import.meta.url), JSON.stringify(report, null, 1) + "\n");
