// Usage: node tokenizer_parity.mjs <web-snapshot dir> <tokenizer.json> <cases.json> <out.json>
// cases.json: [{text, ids}] from the Python tokenizer. Writes mismatches and decode checks.
import { readFileSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
const [dir, tokPath, casesPath, outPath] = process.argv.slice(2);
const { createBPE } = await import(pathToFileURL(dir + '/inference.js').href);
const bpe = createBPE(JSON.parse(readFileSync(tokPath, 'utf8')));
const cases = JSON.parse(readFileSync(casesPath, 'utf8'));
const mismatches = [];
let decodeFailures = 0;
for (const c of cases) {
  const ids = bpe.encode(c.text);
  if (ids.length !== c.ids.length || ids.some((x, i) => x !== c.ids[i])) {
    mismatches.push({ text: c.text.slice(0, 200), js: ids.slice(0, 40), py: c.ids.slice(0, 40) });
  }
  if (bpe.decode(ids) !== c.text) decodeFailures++;
}
writeFileSync(outPath, JSON.stringify({ cases: cases.length, mismatches, decodeFailures }));
