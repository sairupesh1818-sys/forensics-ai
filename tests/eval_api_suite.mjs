/**
 * FORENSICS.AI — Real Labeled Evaluation Suite (API-Powered Pipeline)
 * Posts labeled images directly to the running local server (/api/analyze/image),
 * records Sightengine + Reality Defender + final assessment, and computes
 * Precision, Recall, FPR, FNR, and F1 (highlighting genuine images falsely flagged!).
 *
 * Expected layout:
 *   --data-dir/
 *     real/       (ground truth = 0: genuine smartphone/DSLR/portrait/landscape/compressed)
 *     ai/         (ground truth = 1: SD/Midjourney/DALL-E/FLUX/Firefly)
 *     deepfake/   (ground truth = 1: face swaps / manipulated faces)
 *
 * Usage:
 *   node tests/eval_api_suite.mjs --data-dir path/to/labeled_dataset --out eval_api_results.json
 */
import fs from 'node:fs';
import path from 'node:path';

const args = process.argv.slice(2);
const getArg = (flag, def) => { const i = args.indexOf(flag); return i >= 0 && args[i + 1] ? args[i + 1] : def; };
const DATA_DIR = getArg('--data-dir', '');
const OUT_FILE = getArg('--out', 'eval_api_results.json');
const SERVER = getArg('--server', 'http://127.0.0.1:4173');
const EXTS = new Set(['.jpg', '.jpeg', '.png', '.webp']);

if (!DATA_DIR || !fs.existsSync(DATA_DIR)) {
  console.error('Usage: node tests/eval_api_suite.mjs --data-dir <folder with real/ ai/ deepfake/>');
  process.exit(1);
}

function collect(dir, gtLabel) {
  if (!fs.existsSync(dir)) return [];
  const out = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) out.push(...collect(full, gtLabel));
    else if (EXTS.has(path.extname(entry.name).toLowerCase())) out.push({ file: full, gt: gtLabel, rel: path.relative(DATA_DIR, full) });
  }
  return out;
}

const items = [
  ...collect(path.join(DATA_DIR, 'real'), 'real'),
  ...collect(path.join(DATA_DIR, 'ai'), 'ai'),
  ...collect(path.join(DATA_DIR, 'deepfake'), 'deepfake'),
];
if (!items.length) { console.error('No images found under real/, ai/, or deepfake/.'); process.exit(1); }

const rows = [];
let tp = 0, tn = 0, fp = 0, fn = 0, inc = 0;

for (const it of items) {
  const buf = fs.readFileSync(it.file);
  const ext = path.extname(it.file).toLowerCase();
  const mime = ext === '.png' ? 'image/png' : ext === '.webp' ? 'image/webp' : 'image/jpeg';
  const fd = new FormData();
  fd.append('file', new Blob([buf], { type: mime }), path.basename(it.file));
  const r = await fetch(`${SERVER}/api/analyze/image`, { method: 'POST', body: fd });
  const data = await r.json();
  const finalLabel = data?.finalAssessment?.category || 'API unavailable';
  const predPos = /Likely AI-generated|Likely deepfake/i.test(finalLabel);
  const predInc = /Inconclusive|Conflicting|unavailable|Not configured/i.test(finalLabel);
  const isPos = it.gt !== 'real';

  let outcome = 'inconclusive';
  if (predInc) inc++;
  else if (isPos && predPos) { tp++; outcome = 'TP'; }
  else if (!isPos && !predPos) { tn++; outcome = 'TN'; }
  else if (!isPos && predPos) { fp++; outcome = 'FP (FALSE POSITIVE!)'; }
  else { fn++; outcome = 'FN'; }

  rows.push({
    file: it.rel,
    groundTruth: it.gt,
    sightengine: data?.providers?.sightengine?.status === 'ok'
      ? { ai: data.providers.sightengine.aiGenerated, deepfake: data.providers.sightengine.deepfake }
      : data?.providers?.sightengine?.status,
    realityDefender: data?.providers?.realityDefender?.status === 'ok'
      ? { verdict: data.providers.realityDefender.verdict, score: data.providers.realityDefender.score }
      : data?.providers?.realityDefender?.status,
    finalAssessment: finalLabel,
    outcome,
  });
  console.log(`${outcome.padEnd(20)} | ${it.gt.padEnd(8)} | ${it.rel} -> ${finalLabel}`);
}

const prec = (tp + fp) ? tp / (tp + fp) : 0;
const rec = (tp + fn) ? tp / (tp + fn) : 0;
const f1 = (prec + rec) ? (2 * prec * rec) / (prec + rec) : 0;
const fpr = (fp + tn) ? fp / (fp + tn) : 0;
const fnr = (fn + tp) ? fn / (fn + tp) : 0;

const summary = {
  evaluatedAt: new Date().toISOString(),
  total: items.length,
  decided: tp + tn + fp + fn,
  inconclusiveOrUnavailable: inc,
  tp, tn, fp, fn,
  precision: Number(prec.toFixed(4)),
  recall: Number(rec.toFixed(4)),
  f1: Number(f1.toFixed(4)),
  falsePositiveRate: Number(fpr.toFixed(4)),
  falseNegativeRate: Number(fnr.toFixed(4)),
  falsePositives: rows.filter(x => x.outcome.startsWith('FP')),
  rows,
};
fs.writeFileSync(OUT_FILE, JSON.stringify(summary, null, 2));
console.log('\nSaved:', OUT_FILE);
console.log(`Precision=${summary.precision} Recall=${summary.recall} F1=${summary.f1} FPR=${summary.falsePositiveRate} FNR=${summary.falseNegativeRate} FP=${fp} Inconclusive=${inc}`);
