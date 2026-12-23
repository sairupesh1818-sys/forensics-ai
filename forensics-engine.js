/* =====================================================================
 * FORENSICS.AI — Traditional Forensic Feature & Localization Engine
 * ===================================================================== */
(function (global) {
  'use strict';

  function formatBytes(bytes) {
    if (!bytes) return '—';
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  async function computeSha256(arrayBuffer) {
    if (!global.crypto?.subtle || !arrayBuffer) return 'Unavailable in this context';
    const digest = await global.crypto.subtle.digest('SHA-256', arrayBuffer);
    return Array.from(new Uint8Array(digest)).map(b => b.toString(16).padStart(2, '0')).join('');
  }

  function loadImg(src) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = reject;
      img.src = src;
    });
  }

  function makeHistogram(arr, bins, maxVal) {
    const out = new Uint32Array(bins);
    const scale = maxVal > 0 ? bins / maxVal : 1;
    for (let i = 0; i < arr.length; i++) {
      out[Math.min(bins - 1, Math.max(0, Math.floor(arr[i] * scale)))]++;
    }
    return Array.from(out);
  }

  function parseMetadata(arrayBuffer, fileInfo) {
    const findings = [];
    if (fileInfo) {
      findings.push({ key: 'File Type', value: fileInfo.type || 'Unknown', level: 'normal' });
      findings.push({ key: 'File Size', value: formatBytes(fileInfo.size), level: 'normal' });
    }
    if (!arrayBuffer) {
      findings.push({ key: 'Header', value: 'Raw file bytes unavailable', level: 'warn' });
      return { findings, aiHits: [], editorHits: [], hasExif: false };
    }
    const bytes = new Uint8Array(arrayBuffer);
    const maxScan = Math.min(bytes.length, 262144);
    let ascii = '';
    for (let i = 0; i < maxScan; i++) {
      const c = bytes[i];
      ascii += (c >= 32 && c <= 126) ? String.fromCharCode(c) : ' ';
    }
    const lower = ascii.toLowerCase();
    const isJpeg = bytes[0] === 0xFF && bytes[1] === 0xD8;
    const isPng = bytes[0] === 0x89 && bytes[1] === 0x50 && bytes[2] === 0x4E && bytes[3] === 0x47;
    const hasExif = ascii.includes('Exif\0') || ascii.includes('Exif  ') || lower.includes('http://ns.adobe.com/xap');
    let app1 = false;
    if (isJpeg) {
      for (let i = 2; i < Math.min(bytes.length - 4, 65536); i++) {
        if (bytes[i] === 0xFF && bytes[i + 1] === 0xE1) { app1 = true; break; }
        if (bytes[i] === 0xFF && bytes[i + 1] === 0xDA) break;
      }
    }
    findings.push({
      key: 'EXIF / XMP',
      value: isJpeg ? (app1 || hasExif ? 'Present' : 'Not present / stripped') : isPng ? (hasExif ? 'Metadata present' : 'Not present') : 'Container inspected',
      level: (!hasExif && !app1) ? 'warn' : 'normal',
    });

    const aiMap = [
      ['midjourney', 'Midjourney'], ['stable diffusion', 'Stable Diffusion'], ['automatic1111', 'Automatic1111'],
      ['comfyui', 'ComfyUI'], ['dall-e', 'DALL·E'], ['firefly', 'Adobe Firefly'],
      ['c2pa', 'C2PA Content Credentials'], ['trainedalgorithmicmedia', 'IPTC AI Tag'],
      ['generative fill', 'Generative Fill'], ['flux.1', 'FLUX'], ['imagen', 'Imagen'], ['leonardo.ai', 'Leonardo AI'],
    ];
    const aiHits = [];
    for (const [k, label] of aiMap) if (lower.includes(k) && !aiHits.includes(label)) aiHits.push(label);

    const edMap = [
      ['microsoft paint', 'Microsoft Paint'], ['mspaint', 'Microsoft Paint'], ['paint 3d', 'Paint 3D'],
      ['adobe photoshop', 'Adobe Photoshop'], ['photoshop', 'Photoshop'], ['lightroom', 'Lightroom'],
      ['gimp', 'GIMP'], ['canva', 'Canva'], ['snapseed', 'Snapseed'], ['picsart', 'PicsArt'],
      ['facetune', 'Facetune'], ['affinity photo', 'Affinity Photo'], ['photopea', 'Photopea'], ['procreate', 'Procreate'],
    ];
    const editorHits = [];
    for (const [k, label] of edMap) if (lower.includes(k) && !editorHits.includes(label)) editorHits.push(label);

    if (isPng) {
      let off = 8, cnt = 0; const td = new TextDecoder('latin1');
      while (off + 8 < bytes.length && cnt < 24) {
        const len = ((bytes[off] << 24) | (bytes[off + 1] << 16) | (bytes[off + 2] << 8) | bytes[off + 3]) >>> 0;
        const type = td.decode(bytes.subarray(off + 4, off + 8));
        if (type === 'tEXt' || type === 'iTXt') {
          const data = td.decode(bytes.subarray(off + 8, Math.min(off + 8 + len, off + 220)));
          const nul = data.indexOf('\0');
          const key = nul > 0 ? data.slice(0, nul) : type;
          if (/parameters|prompt|workflow|software|creator/i.test(key)) {
            findings.push({ key: `PNG ${key}`, value: data.slice(nul + 1, nul + 70).replace(/[^\x20-\x7E]/g, ' ').trim() || 'Present', level: /parameters|prompt|workflow/i.test(key) ? 'alert' : 'warn' });
          }
        }
        if (type === 'IEND') break; off += 12 + len; cnt++;
      }
    }
    if (aiHits.length) findings.push({ key: 'AI Provenance Tags', value: aiHits.join(', '), level: 'alert' });
    if (editorHits.length) findings.push({ key: 'Editing Software Tag', value: editorHits.join(', '), level: 'warn' });
    const cam = ascii.match(/(Canon|NIKON|SONY|Apple|iPhone|Samsung|Google|Pixel|Fujifilm|OnePlus|Xiaomi)\s*[A-Za-z0-9\- ]{0,22}/);
    if (cam) findings.push({ key: 'Camera Clue', value: cam[0].trim(), level: 'normal' });
    if (!aiHits.length && !editorHits.length) findings.push({ key: 'Software / AI Tags', value: 'None detected', level: 'normal' });
    return { findings, aiHits, editorHits, hasExif: hasExif || app1 };
  }

  async function detectFaces(canvas) {
    if ('FaceDetector' in global) {
      try {
        const fd = new global.FaceDetector({ fastMode: true, maxDetectedFaces: 6 });
        const raw = await fd.detect(canvas);
        if (raw.length) {
          return {
            method: 'Native FaceDetector API',
            faces: raw.map((f, i) => ({ id: `F${i + 1}`, x: Math.max(0, Math.round(f.boundingBox.x)), y: Math.max(0, Math.round(f.boundingBox.y)), w: Math.round(f.boundingBox.width), h: Math.round(f.boundingBox.height) })),
          };
        }
      } catch (_) {}
    }
    const w = canvas.width, h = canvas.height;
    const d = canvas.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, w, h).data;
    const step = 4, gw = Math.floor(w / step), gh = Math.floor(h / step);
    const mask = new Uint8Array(gw * gh); let skinCnt = 0;
    for (let gy = 0; gy < gh; gy++) for (let gx = 0; gx < gw; gx++) {
      const p = (gy * step * w + gx * step) * 4;
      const r = d[p], g = d[p + 1], b = d[p + 2];
      const y = 0.299 * r + 0.587 * g + 0.114 * b, cb = 128 - 0.1687 * r - 0.3313 * g + 0.5 * b, cr = 128 + 0.5 * r - 0.4187 * g - 0.0813 * b;
      if (y > 40 && cb >= 75 && cb <= 130 && cr >= 130 && cr <= 178 && r > g) { mask[gy * gw + gx] = 1; skinCnt++; }
    }
    if (skinCnt < gw * gh * 0.02) return { method: 'Offline YCbCr Skin-Region Estimator', faces: [] };
    const vis = new Uint8Array(gw * gh), faces = [];
    for (let i = 0; i < gw * gh; i++) {
      if (!mask[i] || vis[i]) continue;
      const q = [i]; vis[i] = 1; let minX = gw, maxX = 0, minY = gh, maxY = 0, cnt = 0;
      while (q.length) {
        const cur = q.pop(), cx = cur % gw, cy = (cur / gw) | 0; cnt++;
        if (cx < minX) minX = cx; if (cx > maxX) maxX = cx; if (cy < minY) minY = cy; if (cy > maxY) maxY = cy;
        for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
          const nx = cx + dx, ny = cy + dy;
          if (nx >= 0 && ny >= 0 && nx < gw && ny < gh) { const ni = ny * gw + nx; if (mask[ni] && !vis[ni]) { vis[ni] = 1; q.push(ni); } }
        }
      }
      const bw = (maxX - minX + 1) * step, bh = (maxY - minY + 1) * step, aspect = bh / (bw || 1), areaFrac = (bw * bh) / (w * h);
      if (cnt > 28 && aspect >= 0.65 && aspect <= 2.25 && areaFrac >= 0.028 && areaFrac <= 0.72) {
        faces.push({ x: minX * step, y: minY * step, w: bw, h: aspect > 1.38 ? Math.round(bw * 1.25) : bh, cnt });
      }
    }
    faces.sort((a, b) => b.cnt - a.cnt);
    return { method: 'Offline YCbCr Skin-Region Estimator', faces: faces.slice(0, 6).map((f, i) => ({ id: `F${i + 1}`, x: f.x, y: f.y, w: f.w, h: f.h })) };
  }

  function zoneLabel(r, faces, imgW, imgH) {
    const cx = r.x + r.w / 2, cy = r.y + r.h / 2;
    for (const face of faces) {
      if (cx >= face.x - face.w * 0.12 && cx <= face.x + face.w * 1.12 && cy >= face.y - face.h * 0.12 && cy <= face.y + face.h * 1.12) {
        const fx = (cx - face.x) / (face.w || 1), fy = (cy - face.y) / (face.h || 1);
        const pfx = faces.length > 1 ? `${face.id} · ` : '';
        if (fy < 0.22) return `${pfx}Upper Face / Hairline`;
        if (fy < 0.48) return fx < 0.36 ? `${pfx}Left Eye / Temple` : fx > 0.64 ? `${pfx}Right Eye / Temple` : `${pfx}Eye / Upper Nose`;
        if (fy < 0.72) return fx < 0.38 ? `${pfx}Left Cheek` : fx > 0.62 ? `${pfx}Right Cheek` : `${pfx}Mid-Face`;
        return fx < 0.32 || fx > 0.68 ? `${pfx}Jawline Boundary` : `${pfx}Mouth / Chin`;
      }
    }
    const col = cx < imgW * 0.34 ? 'Left' : cx > imgW * 0.66 ? 'Right' : 'Center';
    const row = cy < imgH * 0.34 ? 'Upper' : cy > imgH * 0.66 ? 'Lower' : 'Middle';
    return row === 'Middle' && col === 'Center' ? 'Center Region' : `${row}-${col} Background`;
  }

  function lerp(stops, t) {
    t = Math.max(0, Math.min(1, t));
    for (let i = 0; i < stops.length - 1; i++) {
      const [t0, c0] = stops[i], [t1, c1] = stops[i + 1];
      if (t >= t0 && t <= t1) { const f = (t - t0) / (t1 - t0); return [(c0[0] + (c1[0] - c0[0]) * f) | 0, (c0[1] + (c1[1] - c0[1]) * f) | 0, (c0[2] + (c1[2] - c0[2]) * f) | 0]; }
    }
    return stops[stops.length - 1][1];
  }
  const elaColor = t => lerp([[0, [11, 14, 28]], [0.3, [91, 33, 182]], [0.65, [236, 72, 153]], [1, [254, 240, 138]]], t);
  const noiseColor = t => lerp([[0, [6, 10, 26]], [0.4, [2, 132, 199]], [0.75, [167, 139, 250]], [1, [248, 250, 252]]], t);
  const manipHeatColor = t => t < 0.28 ? [0, 0, 0, 0] : t < 0.48 ? [250, 204, 21, Math.round(70 + ((t - 0.28) / 0.2) * 55)] : t < 0.72 ? [249, 115, 22, Math.round(115 + ((t - 0.48) / 0.24) * 55)] : [239, 68, 68, Math.round(150 + Math.min(1, (t - 0.72) / 0.28) * 55)];
  const aiHeatColor = t => t < 0.35 ? [0, 0, 0, 0] : t < 0.55 ? [56, 189, 248, Math.round(75 + ((t - 0.35) / 0.2) * 45)] : t < 0.75 ? [168, 85, 247, Math.round(110 + ((t - 0.55) / 0.2) * 55)] : [236, 72, 153, Math.round(145 + Math.min(1, (t - 0.75) / 0.25) * 60)];

  async function analyzeForensics(sourceEl, opts = {}) {
    const t0 = performance.now(), maxDim = opts.maxDim || 640, blockSize = 16;
    const srcW = sourceEl.naturalWidth || sourceEl.width, srcH = sourceEl.naturalHeight || sourceEl.height;
    const scale = Math.min(1, maxDim / Math.max(srcW, srcH));
    const w = Math.max(64, Math.round(srcW * scale)), h = Math.max(64, Math.round(srcH * scale));
    const scaleX = srcW / w, scaleY = srcH / h;

    const origCanvas = document.createElement('canvas'); origCanvas.width = w; origCanvas.height = h;
    const octx = origCanvas.getContext('2d', { willReadFrequently: true });
    octx.drawImage(sourceEl, 0, 0, w, h);
    const od = octx.getImageData(0, 0, w, h).data;

    const rcEl = await loadImg(origCanvas.toDataURL('image/jpeg', 0.90));
    const rc = document.createElement('canvas'); rc.width = w; rc.height = h;
    rc.getContext('2d', { willReadFrequently: true }).drawImage(rcEl, 0, 0, w, h);
    const rd = rc.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, w, h).data;

    const n = w * h, lum = new Float32Array(n), elaRaw = new Float32Array(n), noiseRaw = new Float32Array(n), edgeRaw = new Float32Array(n);
    let elaSum = 0, elaMax = 0;
    for (let i = 0; i < n; i++) {
      const p = i * 4, e = (Math.abs(od[p] - rd[p]) + Math.abs(od[p + 1] - rd[p + 1]) + Math.abs(od[p + 2] - rd[p + 2])) / 3;
      elaRaw[i] = e; elaSum += e; if (e > elaMax) elaMax = e;
      lum[i] = 0.299 * od[p] + 0.587 * od[p + 1] + 0.114 * od[p + 2];
    }
    const elaMean = elaSum / n;

    const elaCanvas = document.createElement('canvas'); elaCanvas.width = w; elaCanvas.height = h;
    const ectx = elaCanvas.getContext('2d'), eImg = ectx.createImageData(w, h), elaDenom = Math.max(10, elaMax * 0.85, elaMean * 4.5);
    for (let i = 0; i < n; i++) {
      const t = Math.min(1, Math.pow(elaRaw[i] / elaDenom, 0.78)), [cr, cg, cb] = elaColor(t), p = i * 4, base = lum[i] * 0.26, bl = 0.30 + t * 0.70;
      eImg.data[p] = (base * (1 - bl) + cr * bl) | 0; eImg.data[p + 1] = (base * (1 - bl) + cg * bl) | 0; eImg.data[p + 2] = (base * (1 - bl) + cb * bl) | 0; eImg.data[p + 3] = 255;
    }
    ectx.putImageData(eImg, 0, 0);

    let noiseSum = 0, noiseMax = 0, edgeSum = 0;
    for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
      const i = y * w + x, lap = Math.abs(4 * lum[i] - lum[i - 1] - lum[i + 1] - lum[i - w] - lum[i + w]);
      noiseRaw[i] = lap; noiseSum += lap; if (lap > noiseMax) noiseMax = lap;
      const gx = -lum[i - w - 1] + lum[i - w + 1] - 2 * lum[i - 1] + 2 * lum[i + 1] - lum[i + w - 1] + lum[i + w + 1];
      const gy = -lum[i - w - 1] - 2 * lum[i - w] - lum[i - w + 1] + lum[i + w - 1] + 2 * lum[i + w] + lum[i + w + 1];
      const mag = Math.hypot(gx, gy); edgeRaw[i] = mag; edgeSum += mag;
    }
    const noiseMean = noiseSum / n, edgeMean = edgeSum / n;

    const noiseCanvas = document.createElement('canvas'); noiseCanvas.width = w; noiseCanvas.height = h;
    const nctx = noiseCanvas.getContext('2d'), nImg = nctx.createImageData(w, h), nDenom = Math.max(16, noiseMean * 5, noiseMax * 0.65);
    for (let i = 0; i < n; i++) { const [cr, cg, cb] = noiseColor(Math.min(1, Math.pow(noiseRaw[i] / nDenom, 0.75))), p = i * 4; nImg.data[p] = cr; nImg.data[p + 1] = cg; nImg.data[p + 2] = cb; nImg.data[p + 3] = 255; }
    nctx.putImageData(nImg, 0, 0);

    let smoothPix = 0, actPix = 0, p2E = 0, p2O = 0, p4E = 0, p4O = 0, p8E = 0, p8O = 0;
    for (let y = 2; y < h - 2; y++) for (let x = 2; x < w - 2; x++) {
      const i = y * w + x; if (lum[i] <= 24 || lum[i] >= 238) continue; actPix++;
      const nr = noiseRaw[i]; if (nr < 3.2) smoothPix++;
      if (((x + y) & 1) === 0) p2E += nr; else p2O += nr;
      if ((x % 4) === 0 || (y % 4) === 0) p4E += nr; else p4O += nr;
      if ((x % 8) === 0 || (y % 8) === 0) p8E += nr; else p8O += nr;
    }
    const smoothRatio = actPix ? smoothPix / actPix : 0;
    const f2 = p2O > 0 ? Math.abs(p2E / p2O - 1) * 100 : 0, f4 = p4O > 0 ? Math.abs(p4E / p4O - 1) * 100 : 0, f8 = p8O > 0 ? Math.abs(p8E / p8O - 1) * 100 : 0;
    const freqBands = [{ label: '2px', value: Number(f2.toFixed(2)) }, { label: '4px', value: Number(f4.toFixed(2)) }, { label: '8px', value: Number(f8.toFixed(2)) }];
    const freqScore = Math.min(100, Math.round(f2 * 3.8 + f4 * 2.6 + f8 * 1.4));

    const cols = Math.floor(w / blockSize), rows = Math.floor(h / blockSize), blocks = [];
    for (let by = 0; by < rows; by++) for (let bx = 0; bx < cols; bx++) {
      let eS = 0, nS = 0, edS = 0, lS = 0, lS2 = 0, rS = 0, gS = 0, bS = 0, c = 0;
      const x0 = bx * blockSize, y0 = by * blockSize;
      for (let dy = 0; dy < blockSize; dy++) for (let dx = 0; dx < blockSize; dx++) {
        const i = (y0 + dy) * w + (x0 + dx), p = i * 4;
        eS += elaRaw[i]; nS += noiseRaw[i]; edS += edgeRaw[i]; lS += lum[i]; lS2 += lum[i] * lum[i]; rS += od[p]; gS += od[p + 1]; bS += od[p + 2]; c++;
      }
      const lm = lS / c;
      blocks.push({ bx, by, x: x0, y: y0, ela: eS / c, noise: nS / c, edge: edS / c, lum: lm, lumStd: Math.sqrt(Math.max(0, lS2 / c - lm * lm)), r: rS / c, g: gS / c, b: bS / c });
    }
    const active = blocks.filter(b => b.lum > 24 && b.lumStd > 4.2), ref = active.length >= 18 ? active : blocks, rl = ref.length || 1;
    const mE = ref.reduce((a, b) => a + b.ela, 0) / rl, sE = Math.sqrt(ref.reduce((a, b) => a + (b.ela - mE) ** 2, 0) / rl) || 1e-4;
    const mN = ref.reduce((a, b) => a + b.noise, 0) / rl, sN = Math.sqrt(ref.reduce((a, b) => a + (b.noise - mN) ** 2, 0) / rl) || 1e-4;
    const mEd = ref.reduce((a, b) => a + b.edge, 0) / rl, sEd = Math.sqrt(ref.reduce((a, b) => a + (b.edge - mEd) ** 2, 0) / rl) || 1e-4;
    const mSt = ref.reduce((a, b) => a + b.lumStd, 0) / rl, sSt = Math.sqrt(ref.reduce((a, b) => a + (b.lumStd - mSt) ** 2, 0) / rl) || 1e-4;

    const blockAnomaly = new Float32Array(cols * rows);
    for (let i = 0; i < blocks.length; i++) {
      const b = blocks[i];
      b.zEla = Math.max(0, (b.ela - mE) / sE); b.zNoise = Math.max(0, (b.noise - mN) / sN);
      b.zEdge = Math.max(0, (b.edge - mEd) / sEd); b.zTex = Math.max(0, Math.abs(b.lumStd - mSt) / sSt - 0.6);
      const bgFactor = (b.lum < 26 && b.lumStd < 6) ? 0.14 : (b.lumStd < 4 ? 0.36 : 1.0);
      b.score = Math.max(0, Math.min(1, ((b.zEla * 0.44 + b.zNoise * 0.30 + b.zEdge * 0.16 + b.zTex * 0.10) * bgFactor - 0.75) / 2.6));
      blockAnomaly[i] = b.score;
    }

    const clonePairs = [];
    const textured = blocks.filter(b => b.lumStd > Math.max(12, mSt * 0.75) && b.lum > 24 && b.lum < 235);
    const buckets = new Map();
    for (const b of textured) {
      const key = `${Math.round(b.r / 8)}_${Math.round(b.g / 8)}_${Math.round(b.b / 8)}_${Math.round(b.lumStd / 6)}`;
      if (!buckets.has(key)) buckets.set(key, []); buckets.get(key).push(b);
    }
    for (const grp of buckets.values()) {
      if (grp.length < 2 || grp.length > 14) continue;
      for (let i = 0; i < grp.length; i++) {
        for (let j = i + 1; j < grp.length; j++) {
          const a = grp[i], b = grp[j];
          if (Math.hypot(a.bx - b.bx, a.by - b.by) < 4) continue;
          if (Math.abs(a.r - b.r) + Math.abs(a.g - b.g) + Math.abs(a.b - b.b) < 8.5 && Math.abs(a.noise - b.noise) < 2.2) {
            clonePairs.push({ a, b }); if (clonePairs.length >= 10) break;
          }
        }
        if (clonePairs.length >= 10) break;
      }
      if (clonePairs.length >= 10) break;
    }

    const anomalyMap = new Float32Array(n);
    const manipHeatCanvas = document.createElement('canvas'); manipHeatCanvas.width = w; manipHeatCanvas.height = h;
    const mhctx = manipHeatCanvas.getContext('2d'), mhImg = mhctx.createImageData(w, h);
    const maskCanvas = document.createElement('canvas'); maskCanvas.width = w; maskCanvas.height = h;
    const mkctx = maskCanvas.getContext('2d'), mkImg = mkctx.createImageData(w, h);
    for (let y = 0; y < h; y++) {
      const fy = Math.max(0, Math.min(rows - 1.001, (y + 0.5) / blockSize - 0.5)), y0 = Math.floor(fy), y1 = Math.min(rows - 1, y0 + 1), wy = fy - y0;
      for (let x = 0; x < w; x++) {
        const fx = Math.max(0, Math.min(cols - 1.001, (x + 0.5) / blockSize - 0.5)), x0 = Math.floor(fx), x1 = Math.min(cols - 1, x0 + 1), wx = fx - x0;
        const v = (blockAnomaly[y0 * cols + x0] * (1 - wx) + blockAnomaly[y0 * cols + x1] * wx) * (1 - wy) + (blockAnomaly[y1 * cols + x0] * (1 - wx) + blockAnomaly[y1 * cols + x1] * wx) * wy;
        const idx = y * w + x, p = idx * 4; anomalyMap[idx] = v;
        const [cr, cg, cb, ca] = manipHeatColor(v); mhImg.data[p] = cr; mhImg.data[p + 1] = cg; mhImg.data[p + 2] = cb; mhImg.data[p + 3] = ca;
        if (v >= 0.48) { mkImg.data[p] = v >= 0.72 ? 239 : 249; mkImg.data[p + 1] = v >= 0.72 ? 68 : 115; mkImg.data[p + 2] = v >= 0.72 ? 68 : 22; mkImg.data[p + 3] = 255; }
        else if (v >= 0.28) { mkImg.data[p] = 250; mkImg.data[p + 1] = 204; mkImg.data[p + 2] = 21; mkImg.data[p + 3] = 175; }
        else { mkImg.data[p] = 11; mkImg.data[p + 1] = 14; mkImg.data[p + 2] = 26; mkImg.data[p + 3] = 255; }
      }
    }
    mhctx.putImageData(mhImg, 0, 0); mkctx.putImageData(mkImg, 0, 0);

    const faceResult = await detectFaces(origCanvas);
    const thresh = 0.46, vis = new Uint8Array(cols * rows), regions = [];
    for (let idx = 0; idx < cols * rows; idx++) {
      if (blockAnomaly[idx] < thresh || vis[idx]) continue;
      const q = [idx]; vis[idx] = 1; let minX = cols, maxX = 0, minY = rows, maxY = 0, cnt = 0, sMax = 0, sSum = 0, zE = 0, zN = 0, zEd = 0, zT = 0;
      while (q.length) {
        const cur = q.pop(), cx = cur % cols, cy = (cur / cols) | 0, b = blocks[cur];
        cnt++; sSum += b.score; if (b.score > sMax) sMax = b.score;
        zE += b.zEla; zN += b.zNoise; zEd += b.zEdge; zT += b.zTex;
        if (cx < minX) minX = cx; if (cx > maxX) maxX = cx; if (cy < minY) minY = cy; if (cy > maxY) maxY = cy;
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          if (!dx && !dy) continue;
          const nx = cx + dx, ny = cy + dy;
          if (nx >= 0 && ny >= 0 && nx < cols && ny < rows) { const ni = ny * cols + nx; if (blockAnomaly[ni] >= thresh && !vis[ni]) { vis[ni] = 1; q.push(ni); } }
        }
      }
      if (cnt < 2) continue;
      const sigs = [{ name: 'Compression (ELA)', z: zE / cnt }, { name: 'Noise residual', z: zN / cnt }, { name: 'Edge boundary', z: zEd / cnt }, { name: 'Texture variance', z: zT / cnt }].sort((a, b) => b.z - a.z);
      const rx = minX * blockSize, ry = minY * blockSize, rw = (maxX - minX + 1) * blockSize, rh = (maxY - minY + 1) * blockSize;
      const intensity = sMax >= 0.72 ? 'High' : sMax >= 0.48 ? 'Medium' : 'Low';
      const zone = zoneLabel({ x: rx, y: ry, w: rw, h: rh }, faceResult.faces, w, h);
      regions.push({
        id: '', category: 'manipulation', x: rx, y: ry, w: rw, h: rh,
        origX: Math.round(rx * scaleX), origY: Math.round(ry * scaleY), origW: Math.round(rw * scaleX), origH: Math.round(rh * scaleY),
        blocks: cnt, peakIntensity: Number(sMax.toFixed(2)), avgIntensity: Number((sSum / cnt).toFixed(2)),
        intensity, zone, dominantSignal: sigs[0].name,
        signals: sigs.map(s => ({ name: s.name, z: Number(s.z.toFixed(2)) })),
        anomalyType: sigs[1].z > 0.85 ? `${sigs[0].name} & ${sigs[1].name.toLowerCase()} inconsistency` : `Localized ${sigs[0].name.toLowerCase()} inconsistency`,
        explanation: `This region (${zone}) shows elevated ${sigs[0].name.toLowerCase()} difference compared with surrounding foreground areas. This may reflect editing or compositing, or benign resizing/re-compression.`,
      });
    }
    regions.sort((a, b) => b.peakIntensity - a.peakIntensity);
    regions.forEach((r, i) => { r.id = `R${i + 1}`; });
    const flaggedAreaPct = (regions.reduce((acc, r) => acc + r.blocks, 0) / (cols * rows || 1)) * 100;

    return {
      w, h, srcW, srcH, scaleX, scaleY, origCanvas, elaCanvas, noiseCanvas, manipHeatCanvas, maskCanvas,
      anomalyMap, faceResult, clonePairs, regions, flaggedAreaPct,
      indicators: { elaMean, elaMax, noiseMean, noiseMax, edgeMean, smoothRatio, freqScore, freqBands, isLowEvidence: (w < 96 || h < 96 || active.length / (blocks.length || 1) < 0.06) },
      histograms: { ela: makeHistogram(elaRaw, 10, Math.max(8, elaMax)), noise: makeHistogram(noiseRaw, 10, Math.max(20, noiseMean * 5)), blocks: makeHistogram(blockAnomaly, 10, 1.0) },
      elapsedMs: Math.round(performance.now() - t0),
    };
  }

  function buildAiPatchHeatmap(w, h, patches) {
    const c = document.createElement('canvas'); c.width = w; c.height = h;
    if (!patches?.length) return c;
    const ctx = c.getContext('2d'), img = ctx.createImageData(w, h), acc = new Float32Array(w * h), wt = new Float32Array(w * h);
    for (const p of patches) {
      const cx = p.x + p.w / 2, cy = p.y + p.h / 2, rx = p.w * 0.65, ry = p.h * 0.65;
      for (let y = Math.max(0, Math.floor(p.y)); y < Math.min(h, Math.ceil(p.y + p.h)); y++) {
        for (let x = Math.max(0, Math.floor(p.x)); x < Math.min(w, Math.ceil(p.x + p.w)); x++) {
          const dx = (x - cx) / rx, dy = (y - cy) / ry, k = Math.max(0.05, Math.exp(-(dx * dx + dy * dy) * 1.1)), i = y * w + x;
          acc[i] += p.probFake * k; wt[i] += k;
        }
      }
    }
    for (let i = 0; i < w * h; i++) {
      if (!wt[i]) continue;
      const [cr, cg, cb, ca] = aiHeatColor(acc[i] / wt[i]), q = i * 4;
      img.data[q] = cr; img.data[q + 1] = cg; img.data[q + 2] = cb; img.data[q + 3] = ca;
    }
    ctx.putImageData(img, 0, 0); return c;
  }

  function injectTestEdit(sourceCanvas) {
    const c = document.createElement('canvas'); c.width = sourceCanvas.width; c.height = sourceCanvas.height;
    const ctx = c.getContext('2d', { willReadFrequently: true }); ctx.drawImage(sourceCanvas, 0, 0);
    const pw = Math.max(46, Math.round(c.width * 0.16)), ph = Math.max(42, Math.round(c.height * 0.14));
    const px = Math.round(c.width * 0.52), py = Math.round(c.height * 0.37);
    const patch = document.createElement('canvas'); patch.width = pw; patch.height = ph;
    const pctx = patch.getContext('2d');
    pctx.filter = 'blur(3.2px) contrast(1.08) brightness(1.09)';
    pctx.drawImage(sourceCanvas, px, py, pw, ph, 0, 0, pw, ph); pctx.filter = 'none';
    const d = pctx.getImageData(0, 0, pw, ph);
    for (let y = 0; y < ph; y++) for (let x = 0; x < pw; x++) {
      const i = (y * pw + x) * 4, ch = (((x >> 2) + (y >> 2)) & 1) ? 11 : -11;
      d.data[i] = Math.min(255, Math.max(0, d.data[i] + 12 + ch)); d.data[i + 1] = Math.min(255, Math.max(0, d.data[i + 1] - 5)); d.data[i + 2] = Math.min(255, Math.max(0, d.data[i + 2] + 9 + ch * 0.7));
    }
    pctx.putImageData(d, 0, 0);
    ctx.save(); ctx.beginPath(); ctx.ellipse(px + pw / 2, py + ph / 2, pw / 2, ph / 2, -0.15, 0, Math.PI * 2); ctx.clip(); ctx.drawImage(patch, px, py); ctx.restore();
    return c;
  }

  global.ForensicsEngine = { formatBytes, computeSha256, parseMetadata, analyzeForensics, buildAiPatchHeatmap, injectTestEdit };
})(window);
