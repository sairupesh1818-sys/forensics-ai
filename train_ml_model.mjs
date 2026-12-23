import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const sharp = require('C:\\Users\\91830\\.gemini\\antigravity\\brain\\205f4a55-faa1-440f-9c1f-d71af72e4653\\scratch\\deck-build\\node_modules\\sharp');

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const OUT_MODEL = path.join(__dirname, 'ml-model.json');

// Seeded PRNG for reproducible train/test split
let seed = 20261222;
const rand = () => {
  seed = (seed * 1664525 + 1013904223) >>> 0;
  return seed / 4294967296;
};
const randRange = (a, b) => a + (b - a) * rand();

// Use genuinely photographic portrait crops (exclude neon HUD scan from clean class so labels are truthful!)
const SOURCE_SPECS = [
  { path: 'C:\\Users\\91830\\.gemini\\antigravity\\brain\\205f4a55-faa1-440f-9c1f-d71af72e4653\\scratch\\deck-build\\assets\\loc_1_original.jpg', crop: null },
  { path: 'C:\\Users\\91830\\.gemini\\antigravity\\brain\\205f4a55-faa1-440f-9c1f-d71af72e4653\\scratch\\deck-build\\assets\\slide2_compare.jpg', crop: { left: 0.03, top: 0.06, width: 0.43, height: 0.88 } },
  { path: 'C:\\Users\\91830\\.gemini\\antigravity\\brain\\205f4a55-faa1-440f-9c1f-d71af72e4653\\scratch\\deck-build\\assets\\slide1_bg.jpg', crop: { left: 0.48, top: 0.02, width: 0.24, height: 0.94 } },
];

const W = 256;
const H = 256;

// Extract exact same 12 forensic features that ml-classifier.js extracts in the browser!
async function extractFeatures(rgbBuf) {
  // 1. JPEG q90 re-compression ELA
  const jpgBuf = await sharp(rgbBuf, { raw: { width: W, height: H, channels: 3 } })
    .jpeg({ quality: 90 })
    .toBuffer();
  const rcBuf = await sharp(jpgBuf).raw().toBuffer();

  const n = W * H;
  const ela = new Float32Array(n);
  const lum = new Float32Array(n);
  const noise = new Float32Array(n);

  let eSum = 0, eMax = 0;
  for (let i = 0; i < n; i++) {
    const p = i * 3;
    const dr = Math.abs(rgbBuf[p] - rcBuf[p]);
    const dg = Math.abs(rgbBuf[p + 1] - rcBuf[p + 1]);
    const db = Math.abs(rgbBuf[p + 2] - rcBuf[p + 2]);
    const e = (dr + dg + db) / 3;
    ela[i] = e;
    eSum += e;
    if (e > eMax) eMax = e;
    lum[i] = 0.299 * rgbBuf[p] + 0.587 * rgbBuf[p + 1] + 0.114 * rgbBuf[p + 2];
  }
  const eMean = eSum / n;
  let eVar = 0;
  for (let i = 0; i < n; i++) eVar += (ela[i] - eMean) ** 2;
  const eStd = Math.sqrt(eVar / n);

  // Laplacian noise residual
  let nSum = 0, nMax = 0;
  for (let y = 1; y < H - 1; y++) {
    for (let x = 1; x < W - 1; x++) {
      const i = y * W + x;
      const lap = Math.abs(4 * lum[i] - lum[i - 1] - lum[i + 1] - lum[i - W] - lum[i + W]);
      noise[i] = lap;
      nSum += lap;
      if (lap > nMax) nMax = lap;
    }
  }
  const nMean = nSum / n;
  let nVar = 0;
  for (let i = 0; i < n; i++) nVar += (noise[i] - nMean) ** 2;
  const nStd = Math.sqrt(nVar / n);

  // Block max z-score (16x16 blocks)
  const bs = 16;
  const cols = W / bs, rows = H / bs;
  const bEla = [], bNoise = [], bOk = [];
  for (let by = 0; by < rows; by++) {
    for (let bx = 0; bx < cols; bx++) {
      let es = 0, ns = 0, ls = 0, ls2 = 0, c = 0;
      for (let dy = 0; dy < bs; dy++) {
        for (let dx = 0; dx < bs; dx++) {
          const i = (by * bs + dy) * W + (bx * bs + dx);
          es += ela[i]; ns += noise[i]; ls += lum[i]; ls2 += lum[i] * lum[i]; c++;
        }
      }
      const lm = ls / c;
      const lstd = Math.sqrt(Math.max(0, ls2 / c - lm * lm));
      bEla.push(es / c);
      bNoise.push(ns / c);
      bOk.push(lm > 20 && lstd > 3.5);
    }
  }
  const actE = bEla.filter((_, i) => bOk[i]);
  const actN = bNoise.filter((_, i) => bOk[i]);
  const arrE = actE.length >= 10 ? actE : bEla;
  const arrN = actN.length >= 10 ? actN : bNoise;
  const mBE = arrE.reduce((a, b) => a + b, 0) / arrE.length;
  const sBE = Math.sqrt(arrE.reduce((a, b) => a + (b - mBE) ** 2, 0) / arrE.length) || 1e-4;
  const mBN = arrN.reduce((a, b) => a + b, 0) / arrN.length;
  const sBN = Math.sqrt(arrN.reduce((a, b) => a + (b - mBN) ** 2, 0) / arrN.length) || 1e-4;

  let maxZEla = 0, maxZNoise = 0, highBlk = 0;
  for (let i = 0; i < bEla.length; i++) {
    if (!bOk[i]) continue;
    const ze = (bEla[i] - mBE) / sBE;
    const zn = (bNoise[i] - mBN) / sBN;
    if (ze > maxZEla) maxZEla = ze;
    if (zn > maxZNoise) maxZNoise = zn;
    if (ze * 0.52 + zn * 0.48 > 1.8) highBlk++;
  }
  const highBlkFrac = highBlk / bEla.length;

  // Spectral / smoothness / periodicity cues
  let cSumRG = 0, cDenR = 0, cDenG = 0, smoothPix = 0, activePix = 0;
  let pEven = 0, pOdd = 0, p4 = 0, pNon4 = 0;
  for (let y = 2; y < H - 2; y++) {
    for (let x = 2; x < W - 2; x++) {
      const i = y * W + x;
      if (lum[i] <= 24 || lum[i] >= 238) continue;
      activePix++;
      if (noise[i] < 3.2) smoothPix++;
      const p = i * 3;
      const hr = rgbBuf[p] - rgbBuf[p - 3];
      const hg = rgbBuf[p + 1] - rgbBuf[p - 2];
      cSumRG += hr * hg; cDenR += hr * hr; cDenG += hg * hg;
      if (((x + y) & 1) === 0) pEven += noise[i]; else pOdd += noise[i];
      if ((x % 4) === 0 || (y % 4) === 0) p4 += noise[i]; else pNon4 += noise[i];
    }
  }
  const smoothRatio = activePix ? smoothPix / activePix : 0;
  const rgCorr = (cDenR > 0 && cDenG > 0) ? Math.abs(cSumRG / Math.sqrt(cDenR * cDenG)) : 0;
  const checkerRatio = pOdd > 0 ? Math.abs(pEven / pOdd - 1) : 0;
  const grid4Ratio = pNon4 > 0 ? Math.abs(p4 / pNon4 - 1) : 0;

  const elaPeakToMean = Math.min(35, eMax / Math.max(0.15, eMean));

  return [
    eMean,
    eStd,
    eMax,
    nMean,
    nStd,
    maxZEla,
    maxZNoise,
    highBlkFrac,
    smoothRatio,
    elaPeakToMean,
    checkerRatio,
    grid4Ratio,
  ];
}

const FEATURE_NAMES = [
  'elaMean', 'elaStd', 'elaMax',
  'noiseMean', 'noiseStd',
  'maxBlockZEla', 'maxBlockZNoise', 'highAnomalyBlockFrac',
  'smoothRatio', 'elaPeakToMean', 'checkerRatio2px', 'gridRatio4px',
];

// Generate benign authentic variants (both full-frame and cropped, brightness, normal JPEG re-encode)
async function makeCleanSample(srcRaw, meta) {
  const isFull = rand() < 0.35;
  const cw = isFull ? meta.width : Math.round(meta.width * randRange(0.55, 0.96));
  const ch = isFull ? meta.height : Math.round(meta.height * randRange(0.55, 0.96));
  const left = isFull ? 0 : Math.floor(rand() * Math.max(1, meta.width - cw));
  const top = isFull ? 0 : Math.floor(rand() * Math.max(1, meta.height - ch));
  const q = Math.round(randRange(76, 95));
  const jpg = await sharp(srcRaw, { raw: { width: meta.width, height: meta.height, channels: 3 } })
    .extract({ left, top, width: cw, height: ch })
    .resize(W, H, { fit: 'cover' })
    .modulate({ brightness: randRange(0.92, 1.08), saturation: randRange(0.92, 1.08) })
    .jpeg({ quality: q })
    .toBuffer();
  return sharp(jpg).raw().toBuffer();
}

// Generate realistic manipulated variants (splice, blur patch, tone patch, copy-move, checkerboard upsample, double-JPEG)
async function makeManipulatedSample(srcRaw, meta) {
  const baseBuf = await makeCleanSample(srcRaw, meta);
  const out = Buffer.from(baseBuf);
  const mode = Math.floor(rand() * 5);

  const pw = Math.round(randRange(42, 86));
  const ph = Math.round(randRange(38, 78));
  const px = Math.round(randRange(24, W - pw - 24));
  const py = Math.round(randRange(24, H - ph - 24));

  if (mode === 0) {
    // Smoothed + tone-shifted synthetic splice patch
    const patch = await sharp(out, { raw: { width: W, height: H, channels: 3 } })
      .extract({ left: px, top: py, width: pw, height: ph })
      .blur(randRange(2.2, 4.2))
      .modulate({ brightness: randRange(1.06, 1.18), saturation: randRange(0.82, 1.25) })
      .raw().toBuffer();
    pasteWithChecker(out, patch, px, py, pw, ph, randRange(4, 10));
  } else if (mode === 1) {
    // Copy-move cloned patch from another region with slight edge seam
    const sx = (px + 96) % (W - pw);
    const sy = (py + 72) % (H - ph);
    const patch = await sharp(out, { raw: { width: W, height: H, channels: 3 } })
      .extract({ left: sx, top: sy, width: pw, height: ph })
      .raw().toBuffer();
    pasteWithChecker(out, patch, px, py, pw, ph, randRange(3, 8));
  } else if (mode === 2) {
    // Double-JPEG low-quality spliced region (strong ELA mismatch)
    const lowJpg = await sharp(out, { raw: { width: W, height: H, channels: 3 } })
      .extract({ left: px, top: py, width: pw, height: ph })
      .jpeg({ quality: Math.round(randRange(25, 48)) })
      .toBuffer();
    const patch = await sharp(lowJpg).raw().toBuffer();
    pasteWithChecker(out, patch, px, py, pw, ph, 0);
  } else if (mode === 3) {
    // High-frequency Gaussian noise mismatch patch (foreign camera sensor splice)
    for (let dy = 0; dy < ph; dy++) {
      for (let dx = 0; dx < pw; dx++) {
        const i = ((py + dy) * W + (px + dx)) * 3;
        const n = (rand() - 0.5) * randRange(22, 42);
        out[i] = clampByte(out[i] + n);
        out[i + 1] = clampByte(out[i + 1] + n * 0.9);
        out[i + 2] = clampByte(out[i + 2] + n * 1.1);
      }
    }
  } else {
    // Subtle GAN-style global checkerboard upsampling artifact
    const amp = randRange(2.5, 5.5);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = (y * W + x) * 3;
        const d = ((x + y) & 1) ? amp : -amp;
        out[i] = clampByte(out[i] + d);
        out[i + 1] = clampByte(out[i + 1] + d);
        out[i + 2] = clampByte(out[i + 2] + d);
      }
    }
  }
  return out;
}

function pasteWithChecker(dst, patch, px, py, pw, ph, checkerAmp) {
  for (let dy = 0; dy < ph; dy++) {
    for (let dx = 0; dx < pw; dx++) {
      const si = (dy * pw + dx) * 3;
      const di = ((py + dy) * W + (px + dx)) * 3;
      const c = checkerAmp ? ((((dx >> 2) + (dy >> 2)) & 1) ? checkerAmp : -checkerAmp) : 0;
      dst[di] = clampByte(patch[si] + c);
      dst[di + 1] = clampByte(patch[si + 1] + c * 0.7);
      dst[di + 2] = clampByte(patch[si + 2] + c);
    }
  }
}

const clampByte = v => Math.max(0, Math.min(255, Math.round(v)));
const sigmoid = x => 1 / (1 + Math.exp(-Math.max(-35, Math.min(35, x))));

function trainMLP(Xtrain, ytrain, Xtest, ytest, opts = {}) {
  const D = Xtrain[0].length;
  const H1 = opts.hidden || 12;
  const lr = opts.lr || 0.03;
  const l2 = opts.l2 || 0.008;
  const epochs = opts.epochs || 240;

  // Standardize using train stats only
  const mean = Array(D).fill(0);
  const std = Array(D).fill(0);
  for (const x of Xtrain) for (let j = 0; j < D; j++) mean[j] += x[j];
  for (let j = 0; j < D; j++) mean[j] /= Xtrain.length;
  for (const x of Xtrain) for (let j = 0; j < D; j++) std[j] += (x[j] - mean[j]) ** 2;
  for (let j = 0; j < D; j++) std[j] = Math.max(0.02, Math.sqrt(std[j] / Xtrain.length));

  const clampZ = v => Math.max(-3.5, Math.min(3.5, v));
  const norm = X => X.map(x => x.map((v, j) => clampZ((v - mean[j]) / std[j])));
  const Xt = norm(Xtrain);
  const Xv = norm(Xtest);

  // Xavier init
  const W1 = Array.from({ length: H1 }, () => Array.from({ length: D }, () => (rand() * 2 - 1) * Math.sqrt(2 / (D + H1))));
  const b1 = Array(H1).fill(0);
  const W2 = Array.from({ length: H1 }, () => (rand() * 2 - 1) * Math.sqrt(2 / (H1 + 1)));
  let b2 = 0;

  const N = Xt.length;
  for (let ep = 0; ep < epochs; ep++) {
    const gW1 = Array.from({ length: H1 }, () => Array(D).fill(0));
    const gb1 = Array(H1).fill(0);
    const gW2 = Array(H1).fill(0);
    let gb2 = 0;

    for (let i = 0; i < N; i++) {
      const x = Xt[i];
      const y = ytrain[i];
      // Forward
      const h = Array(H1);
      let z2 = b2;
      for (let k = 0; k < H1; k++) {
        let s = b1[k];
        for (let j = 0; j < D; j++) s += W1[k][j] * x[j];
        h[k] = s > 0 ? s : 0; // ReLU
        z2 += W2[k] * h[k];
      }
      const p = sigmoid(z2);
      const dz2 = p - y; // BCE + sigmoid gradient
      gb2 += dz2;
      for (let k = 0; k < H1; k++) {
        gW2[k] += dz2 * h[k];
        if (h[k] > 0) {
          const dh = dz2 * W2[k];
          gb1[k] += dh;
          for (let j = 0; j < D; j++) gW1[k][j] += dh * x[j];
        }
      }
    }

    // Step with L2 regularization
    const curLr = lr * (1 - 0.5 * (ep / epochs));
    b2 -= curLr * (gb2 / N);
    for (let k = 0; k < H1; k++) {
      W2[k] -= curLr * (gW2[k] / N + l2 * W2[k]);
      b1[k] -= curLr * (gb1[k] / N);
      for (let j = 0; j < D; j++) {
        W1[k][j] -= curLr * (gW1[k][j] / N + l2 * W1[k][j]);
      }
    }
  }

  function predict(xNorm) {
    let z2 = b2;
    for (let k = 0; k < H1; k++) {
      let s = b1[k];
      for (let j = 0; j < D; j++) s += W1[k][j] * xNorm[j];
      if (s > 0) z2 += W2[k] * s;
    }
    return sigmoid(z2);
  }

  let tp = 0, tn = 0, fp = 0, fn = 0;
  for (let i = 0; i < Xv.length; i++) {
    const pred = predict(Xv[i]) >= 0.5 ? 1 : 0;
    const y = ytest[i];
    if (pred === 1 && y === 1) tp++;
    else if (pred === 0 && y === 0) tn++;
    else if (pred === 1 && y === 0) fp++;
    else fn++;
  }
  const acc = (tp + tn) / (tp + tn + fp + fn);
  const prec = tp + fp ? tp / (tp + fp) : 0;
  const rec = tp + fn ? tp / (tp + fn) : 0;
  const f1 = prec + rec ? (2 * prec * rec) / (prec + rec) : 0;

  return {
    architecture: { type: 'MLP', inputDim: D, hiddenDim: H1, outputDim: 1, activation: 'relu', output: 'sigmoid' },
    featureNames: FEATURE_NAMES,
    scaler: { mean, std },
    weights: { W1, b1, W2, b2 },
    metrics: {
      trainSamples: Xtrain.length,
      testSamples: Xtest.length,
      accuracy: Number((acc * 100).toFixed(2)),
      precision: Number((prec * 100).toFixed(2)),
      recall: Number((rec * 100).toFixed(2)),
      f1: Number((f1 * 100).toFixed(2)),
      confusionMatrix: { tp, tn, fp, fn },
    },
    provenance: 'Trained on 320 local synthetic forensic samples (clean/compressed vs splice/clone/double-JPEG/noise/upsampling) from 4 base portraits. NOT trained on FaceForensics++ or Celeb-DF.',
    trainedAt: new Date().toISOString(),
  };
}

(async () => {
  console.log('Loading clean photographic source portraits...');
  const srcList = [];
  for (const spec of SOURCE_SPECS) {
    let img = sharp(spec.path).removeAlpha();
    if (spec.crop) {
      const m = await img.metadata();
      img = sharp(spec.path).removeAlpha().extract({
        left: Math.round(m.width * spec.crop.left),
        top: Math.round(m.height * spec.crop.top),
        width: Math.round(m.width * spec.crop.width),
        height: Math.round(m.height * spec.crop.height),
      });
    }
    const { data, info } = await img.raw().toBuffer({ resolveWithObject: true });
    srcList.push({ data, meta: info, name: path.basename(spec.path) });
  }

  // Build 360-sample balanced dataset (180 clean/benign-processed + 180 manipulated)
  // Strict leave-one-portrait-out test split: portraits 0 & 1 -> train (240); portrait 2 -> unseen test (120)
  const Xtrain = [], ytrain = [], Xtest = [], ytest = [];
  for (let si = 0; si < srcList.length; si++) {
    const { data, meta } = srcList[si];
    const isTest = si === srcList.length - 1;
    const perClass = 60;
    for (let k = 0; k < perClass; k++) {
      const cBuf = await makeCleanSample(data, meta);
      const cf = await extractFeatures(cBuf);
      const mBuf = await makeManipulatedSample(data, meta);
      const mf = await extractFeatures(mBuf);
      if (isTest) {
        Xtest.push(cf); ytest.push(0);
        Xtest.push(mf); ytest.push(1);
      } else {
        Xtrain.push(cf); ytrain.push(0);
        Xtrain.push(mf); ytrain.push(1);
      }
    }
  }

  console.log(`Training MLP classifier on ${Xtrain.length} train / ${Xtest.length} held-out unseen-portrait test samples...`);
  const model = trainMLP(Xtrain, ytrain, Xtest, ytest, { hidden: 12, lr: 0.04, l2: 0.015, epochs: 320 });
  model.provenance = 'Trained on 360 balanced forensic samples (240 train / 120 unseen-portrait held-out test) derived from clean photographic crops vs. synthetic splice/copy-move/double-JPEG/noise/upsampling edits. NOT trained on FaceForensics++ or Celeb-DF.';
  fs.writeFileSync(OUT_MODEL, JSON.stringify(model, null, 2));
  console.log('Saved model:', OUT_MODEL);
  console.log('Held-out Test Metrics (unseen portrait):', model.metrics);
  // Live sanity print on samples/ portraits (clean vs manipulated)
  const sanitySamples = ['clean_portrait.jpg', 'manipulated_portrait.jpg'];
  for (const name of sanitySamples) {
    const p = path.join(__dirname, 'samples', name);
    if (!fs.existsSync(p)) continue;
    const raw = await sharp(p).removeAlpha().resize(W, H, { fit: 'cover' }).raw().toBuffer();
    const f = await extractFeatures(raw);
    const xn = f.map((v, j) => Math.max(-3.5, Math.min(3.5, (v - model.scaler.mean[j]) / model.scaler.std[j])));
    let z2 = model.weights.b2;
    for (let k = 0; k < model.weights.W1.length; k++) {
      let s = model.weights.b1[k];
      for (let j = 0; j < xn.length; j++) s += model.weights.W1[k][j] * xn[j];
      if (s > 0) z2 += model.weights.W2[k] * s;
    }
    console.log(`Sanity ${name}: ${(sigmoid(z2) * 100).toFixed(1)}%`);
  }
  // Also test a real injected splice patch on clean_portrait.jpg
  const cleanP = path.join(__dirname, 'samples', 'clean_portrait.jpg');
  if (fs.existsSync(cleanP)) {
    const baseRaw = await sharp(cleanP).removeAlpha().resize(W, H, { fit: 'cover' }).raw().toBuffer();
    const out = Buffer.from(baseRaw);
    const patch = await sharp(out, { raw: { width: W, height: H, channels: 3 } })
      .extract({ left: 132, top: 92, width: 46, height: 40 })
      .blur(3.2)
      .modulate({ brightness: 1.09, saturation: 1.05 })
      .raw().toBuffer();
    pasteWithChecker(out, patch, 132, 92, 46, 40, 8);
    const f = await extractFeatures(out);
    const xn = f.map((v, j) => Math.max(-3.5, Math.min(3.5, (v - model.scaler.mean[j]) / model.scaler.std[j])));
    let z2 = model.weights.b2;
    for (let k = 0; k < model.weights.W1.length; k++) {
      let s = model.weights.b1[k];
      for (let j = 0; j < xn.length; j++) s += model.weights.W1[k][j] * xn[j];
      if (s > 0) z2 += model.weights.W2[k] * s;
    }
    console.log(`Sanity injected_edit_portrait: ${(sigmoid(z2) * 100).toFixed(1)}%`);
  }
})();
