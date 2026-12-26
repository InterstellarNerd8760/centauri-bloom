// Usage: node engine_parity.mjs <web-snapshot dir> <model.safetensors> <ids.json> <out.json>
// Loads weights the way web/chat-worker.js does (inferCfg from tensor shapes, headsForWidth),
// checks loadedParams == architectureParams, then runs the JS engine and the WASM engine:
// prefill on ids.prompt, then decode each of ids.next. Writes all logits.
import { readFileSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
const [dir, wPath, idsPath, outPath] = process.argv.slice(2);
const inf = await import(pathToFileURL(dir + '/inference.js').href);
const fast = await import(pathToFileURL(dir + '/fast-engine.js').href);
const buf = readFileSync(wPath);
const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
const W = inf.parseSafetensors(ab);
function inferCfg(weights) {   // copy of web/chat-worker.js inferCfg
  const width = weights['norm.weight'].length;
  const vocab = Math.round(weights['tokens.weight'].length / width);
  const context = Math.round(weights['positions.weight'].length / width);
  let layers = 0;
  while (weights[`blocks.layers.${layers}.norm1.weight`]) layers++;
  return { vocab_size: vocab, context, width, heads: inf.headsForWidth(width), layers };
}
const cfg = inferCfg(W);
const actual = inf.loadedParams(W), expected = inf.architectureParams(cfg);
const { prompt, next } = JSON.parse(readFileSync(idsPath, 'utf8'));
const run = s => { const out = [Array.from(s.forward(prompt))]; const ids = prompt.slice();
  for (const t of next) { ids.push(t); out.push(Array.from(s.forward(ids))); } return out; };
const js = run(inf.createSession(W, cfg));
let wasm = null, wasmError = null;
try { if (fast.wasmSupported()) { const s = fast.createWasmSession(W, cfg); wasm = run(s); s.dispose(); } else wasmError = 'unsupported'; }
catch (e) { wasmError = String(e.message || e); }
writeFileSync(outPath, JSON.stringify({ cfg, actual, expected, js, wasm, wasmError }));
