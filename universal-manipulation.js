/* =====================================================================
 * FORENSICS.AI — Universal Image Editing & Object Alteration Detector
 * Works independently of AI-generated & Deepfake detection.
 * Real pixel-level forensic indicators (zero fake boxes/heatmaps):
 *   1. Object Insertion (noise/color-temp mismatch + sharp perimeter)
 *   2. Object Removal / AI Inpainting (smooth islands in noisy context + ELA)
 *   3. Manual Painting / Drawing / Text & Graphics (flat RGB plateaus + hard edges)
 *   4. Copy-Move Forgery (block descriptor matching across distant blocks)
 *   5. Image Compositing / Background Replacement (regional color-temp/edge split)
 *   6. Color / Lighting Manipulation (localized chromaticity outlier)
 *   7. Editing-Tool Metadata Awareness (metadata ONLY — never guessed from pixels)
 *   8. Optional Reference-Image Pixel Diff (when genuine reference is provided)
 * ===================================================================== */
(function (global) {
  'use strict';

  const CATEGORIES = {
    insertion:   { label: 'Object Insertion',         short: 'Insertion',    color: '#ef4444' },
    removal:     { label: 'Object Removal / Inpaint', short: 'Removal',      color: '#f97316' },
    painting:    { label: 'Manual Painting / Brush',  short: 'Painting',     color: '#eab308' },
    textGraphic: { label: 'Text / Graphic Overlay',   short: 'Text/Logo',    color: '#14b8a6' },
    copymove:    { label: 'Copy-Move Forgery',        short: 'Copy-Move',    color: '#a855f7' },
    compositing: { label: 'Compositing / BG Edit',    short: 'Compositing',  color: '#38bdf8' },
    colorLight:  { label: 'Color / Lighting Shift',   short: 'Color/Light',  color: '#84cc16' },
    retouch:     { label: 'Face / Body Retouching',   short: 'Retouch',      color: '#fb7185' },
    aiAssisted:  { label: 'AI-Assisted Editing',      short: 'AI-Assisted',  color: '#ec4899' },
  };

  // Editing software provenance scanner (strictly header/EXIF/XMP/PNG/C2PA strings — head + tail!)
  function scanEditingTools(arrayBuffer) {
    if (!arrayBuffer) return { tools: [], provenance: [], tags: [], hasHeader: false };
    const bytes = new Uint8Array(arrayBuffer);
    const chunk = 1048576; // 1 MB head + 1 MB tail for large images with trailing XMP/C2PA/PNG chunks
    const ranges = bytes.length <= chunk * 2
      ? [[0, bytes.length]]
      : [[0, chunk], [bytes.length - chunk, bytes.length]];
    let ascii = '';
    for (const [s, e] of ranges) {
      for (let i = s; i < e; i++) {
        const c = bytes[i];
        ascii += (c >= 32 && c <= 126) ? String.fromCharCode(c) : ' ';
      }
      ascii += ' ';
    }
    const lower = ascii.toLowerCase();
    const signatures = [
      // Generative AI platforms
      ['chatgpt', 'ChatGPT / OpenAI'], ['openai', 'ChatGPT / OpenAI'], ['gpt-image', 'ChatGPT / OpenAI'],
      ['dall-e', 'DALL-E'], ['dalle', 'DALL-E'],
      ['gemini', 'Google Gemini'], ['synthid', 'Google Gemini'], ['made with google ai', 'Google Gemini'], ['imagen', 'Google Gemini'],
      ['adobe firefly', 'Adobe Firefly'], ['generative fill', 'Adobe Firefly'],
      ['midjourney', 'Midjourney'],
      ['stable diffusion', 'Stable Diffusion'], ['automatic1111', 'Stable Diffusion'], ['comfyui', 'Stable Diffusion'], ['sdxl', 'Stable Diffusion'],
      ['flux.1', 'FLUX'], ['black forest labs', 'FLUX'],
      // Traditional editing software
      ['microsoft paint', 'Microsoft Paint'], ['mspaint', 'Microsoft Paint'], ['paint 3d', 'Microsoft Paint'],
      ['paint.net', 'Paint.NET'], ['adobe photoshop', 'Adobe Photoshop'], ['photoshop', 'Adobe Photoshop'],
      ['adobe lightroom', 'Adobe Lightroom'], ['lightroom', 'Adobe Lightroom'],
      ['canva', 'Canva'], ['picsart', 'PicsArt'], ['gimp', 'GIMP'], ['krita', 'Krita'],
      ['snapseed', 'Snapseed'], ['photopea', 'Photopea'], ['procreate', 'Procreate'],
      ['affinity photo', 'Affinity Photo'], ['pixelmator', 'Pixelmator'], ['pixlr', 'Pixlr'],
      ['fotor', 'Fotor'], ['befunky', 'BeFunky'], ['corel', 'Corel PaintShop'],
      ['facetune', 'Facetune'], ['remove.bg', 'remove.bg'],
      ['c2pa', 'C2PA Content Credentials'],
    ];
    const tools = [];
    for (const [needle, label] of signatures) {
      if (lower.includes(needle) && !tools.includes(label)) tools.push(label);
    }
    const provenance = [];
    if (lower.includes('c2pa') || lower.includes('jumb')) provenance.push('C2PA / JUMBF provenance marker');
    if (lower.includes('stevt:action') || lower.includes('photoshop:history')) provenance.push('XMP editing history');
    if (lower.includes('trainedalgorithmicmedia')) provenance.push('IPTC digital source type (AI)');
    const tags = [];
    const mCreator = ascii.match(/CreatorTool["']?\s*[:=>]\s*["']?([^<"']{3,48})/);
    if (mCreator) tags.push(`CreatorTool: ${mCreator[1].trim()}`);
    const mSoft = ascii.match(/Software\s*[:=>]\s*["']?([A-Za-z0-9._ \-]{3,42})/);
    if (mSoft && !mSoft[1].includes('   ')) tags.push(`Software: ${mSoft[1].trim()}`);
    return { tools, provenance, tags, hasHeader: ascii.includes('Exif') || lower.includes('xap') || lower.includes('xmlns') };
  }

  // Analyze uploaded image independently for all alteration categories
  function analyzeUniversal(analysis, rawBuffer, aiRes = null) {
    const t0 = performance.now();
    const { w, h, origCanvas, scaleX, scaleY, clonePairs, indicators } = analysis;
    const blockSize = 16;
    const cols = Math.floor(w / blockSize);
    const rows = Math.floor(h / blockSize);
    const od = origCanvas.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, w, h).data;

    // Precompute luminance, saturation, Laplacian noise, and Sobel edge + orientation per pixel
    const n = w * h;
    const lum = new Float32Array(n);
    const sat = new Float32Array(n);
    const noise = new Float32Array(n);
    const edge = new Float32Array(n);
    const edgeHV = new Uint8Array(n);

    for (let i = 0; i < n; i++) {
      const p = i * 4;
      const r = od[p], g = od[p + 1], b = od[p + 2];
      lum[i] = 0.299 * r + 0.587 * g + 0.114 * b;
      const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
      sat[i] = mx > 0 ? (mx - mn) / mx : 0;
    }

    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const i = y * w + x;
        noise[i] = Math.abs(4 * lum[i] - lum[i - 1] - lum[i + 1] - lum[i - w] - lum[i + w]);
        const gx = -lum[i - w - 1] + lum[i - w + 1] - 2 * lum[i - 1] + 2 * lum[i + 1] - lum[i + w - 1] + lum[i + w + 1];
        const gy = -lum[i - w - 1] - 2 * lum[i - w] - lum[i - w + 1] + lum[i + w - 1] + 2 * lum[i + w] + lum[i + w + 1];
        const mag = Math.hypot(gx, gy);
        edge[i] = mag;
        if (mag > 85) {
          const ax = Math.abs(gx), ay = Math.abs(gy);
          if (ax > ay * 3.0 || ay > ax * 3.0) edgeHV[i] = 1;
        }
      }
    }

    // Re-use real anomalyMap from forensics-engine (contains ELA+Noise+Edge+Texture normalized 0..1)
    const am = analysis.anomalyMap;
    const faces = analysis.faceResult?.faces || [];

    // Per-block multi-category scoring features
    const blocks = [];
    for (let by = 0; by < rows; by++) {
      for (let bx = 0; bx < cols; bx++) {
        const x0 = bx * blockSize, y0 = by * blockSize;
        let rS = 0, gS = 0, bS = 0, lS = 0, lS2 = 0, nS = 0, edS = 0, edHi = 0, hvCnt = 0, flatPix = 0, satS = 0, amS = 0, cnt = 0;
        for (let dy = 0; dy < blockSize; dy++) {
          for (let dx = 0; dx < blockSize; dx++) {
            const x = x0 + dx, y = y0 + dy;
            const i = y * w + x, p = i * 4;
            rS += od[p]; gS += od[p + 1]; bS += od[p + 2];
            lS += lum[i]; lS2 += lum[i] * lum[i];
            nS += noise[i]; edS += edge[i]; satS += sat[i]; amS += am[i];
            if (edge[i] > 95) edHi++;
            if (edgeHV[i]) hvCnt++;
            if (x > 0 && y > 0) {
              const pl = i * 4 - 4, pu = (i - w) * 4;
              const dCol = Math.abs(od[p] - od[pl]) + Math.abs(od[p + 1] - od[pl + 1]) + Math.abs(od[p + 2] - od[pl + 2]);
              const dUp = Math.abs(od[p] - od[pu]) + Math.abs(od[p + 1] - od[pu + 1]) + Math.abs(od[p + 2] - od[pu + 2]);
              if (dCol <= 3 && dUp <= 3) flatPix++;
            }
            cnt++;
          }
        }
        const lm = lS / cnt;
        const lStd = Math.sqrt(Math.max(0, lS2 / cnt - lm * lm));
        blocks.push({
          bx, by, x: x0, y: y0,
          r: rS / cnt, g: gS / cnt, b: bS / cnt,
          lum: lm, lumStd: lStd,
          noise: nS / cnt, edge: edS / cnt,
          edgeHiFrac: edHi / cnt,
          hvFrac: hvCnt / cnt,
          flatFrac: flatPix / cnt,
          sat: satS / cnt,
          anom: amS / cnt,
          temp: (rS - bS) / cnt,
        });
      }
    }

    // Active foreground baseline for neighborhood/global comparisons
    const fg = blocks.filter(b => b.lum > 24 && b.lumStd > 4);
    const ref = fg.length >= 16 ? fg : blocks;
    const meanN = ref.reduce((a, b) => a + b.noise, 0) / (ref.length || 1);
    const meanT = ref.reduce((a, b) => a + b.temp, 0) / (ref.length || 1);
    const stdT = Math.sqrt(ref.reduce((a, b) => a + (b.temp - meanT) ** 2, 0) / (ref.length || 1)) || 10;

    // Neighbor helper (ring of radius 2)
    function ringStats(bx, by) {
      let nS = 0, tS = 0, lS = 0, sdS = 0, c = 0;
      for (let dy = -2; dy <= 2; dy++) {
        for (let dx = -2; dx <= 2; dx++) {
          if (Math.abs(dx) < 2 && Math.abs(dy) < 2) continue;
          const nx = bx + dx, ny = by + dy;
          if (nx < 0 || ny < 0 || nx >= cols || ny >= rows) continue;
          const nb = blocks[ny * cols + nx];
          nS += nb.noise; tS += nb.temp; lS += nb.lum; sdS += nb.lumStd; c++;
        }
      }
      return c ? { noise: nS / c, temp: tS / c, lum: lS / c, lumStd: sdS / c } : { noise: meanN, temp: meanT, lum: 100, lumStd: 10 };
    }

    // Score each block independently for 9 alteration categories
    const grids = {
      insertion: new Float32Array(cols * rows),
      removal: new Float32Array(cols * rows),
      painting: new Float32Array(cols * rows),
      textGraphic: new Float32Array(cols * rows),
      copymove: new Float32Array(cols * rows),
      compositing: new Float32Array(cols * rows),
      colorLight: new Float32Array(cols * rows),
      retouch: new Float32Array(cols * rows),
      aiAssisted: new Float32Array(cols * rows),
    };
    const isInsideFace = (x, y) => faces.some(f => x >= f.x && x <= f.x + f.w && y >= f.y && y <= f.y + f.h);

    for (let i = 0; i < blocks.length; i++) {
      const b = blocks[i];
      const ring = ringStats(b.bx, b.by);
      const isFlatBg = b.lum < 26 && b.lumStd < 4.5;
      const noiseRatio = ring.noise > 1 ? b.noise / ring.noise : 1;
      const tempDiff = Math.abs(b.temp - ring.temp);
      const lumDiff = Math.abs(b.lum - ring.lum);
      const cx = b.x + blockSize / 2, cy = b.y + blockSize / 2;

      // 1. Manual Painting / Brush Strokes: vivid saturated stroke or organic flat plateau with hard curved edge
      if (!isFlatBg && (
        (b.sat > 0.65 && b.edgeHiFrac > 0.08 && b.flatFrac > 0.25 && b.hvFrac < 0.14) ||
        (b.sat > 0.75 && b.noise < meanN * 1.4 && b.anom > 0.34) ||
        (b.flatFrac > 0.52 && b.edgeHiFrac > 0.14 && b.hvFrac < 0.10)
      )) {
        grids.painting[i] = Math.min(1, 0.48 + b.edgeHiFrac * 1.8 + b.sat * 0.30 + b.flatFrac * 0.22);
      }

      // 2. Text / Graphic Overlay / Stickers: flat uniform background + dense axis-aligned (H/V) crisp glyph edges
      if (!isFlatBg && b.flatFrac > 0.30 && b.edgeHiFrac > 0.14 && b.hvFrac > 0.12) {
        grids.textGraphic[i] = Math.min(1, 0.48 + b.hvFrac * 1.6 + b.flatFrac * 0.28 + Math.min(0.18, b.anom * 0.25));
      }

      // 3. Object Removal / Inpainting / Local Smoothing: genuine high-frequency noise collapse inside textured surroundings
      const noiseDrop = ring.noise - b.noise;
      const strongSmooth = ring.noise > 6.0 && (ring.lumStd > 6.0 || ring.noise > 9.0) && b.noise < 2.8 && noiseRatio < 0.34 && noiseDrop > 4.2;
      const anomSmooth = ring.noise > 5.0 && b.noise < 3.8 && noiseRatio < 0.48 && noiseDrop > 2.8 && b.anom > 0.18;
      if (!isFlatBg && b.lum > 35 && b.lumStd > 1.8 && (strongSmooth || anomSmooth)) {
        grids.removal[i] = Math.min(1, 0.42 + (1 - noiseRatio) * 0.42 + Math.min(0.22, noiseDrop / 18));
        // If located directly inside a detected face box, separately flag Face / Body Retouching
        if (isInsideFace(cx, cy)) {
          grids.retouch[i] = Math.min(1, 0.44 + (1 - noiseRatio) * 0.40 + Math.min(0.20, noiseDrop / 20));
        }
      }

      // 4. Object Insertion: strong multi-signal anomaly + noise/edge jump vs local neighborhood
      if (!isFlatBg && b.anom > 0.52 && (b.edgeHiFrac > 0.06 || noiseRatio > 1.45 || tempDiff > 16)) {
        grids.insertion[i] = Math.min(1, b.anom * 0.78 + Math.min(0.28, tempDiff / 70));
      }

      // 5. Compositing / Background Replacement: color-temperature / lighting mismatch + structural anomaly
      if (!isFlatBg && b.anom > 0.38 && (tempDiff > Math.max(20, stdT * 1.35) || lumDiff > 48)) {
        grids.compositing[i] = Math.min(1, Math.min(0.55, tempDiff / 65) + b.anom * 0.48);
      }

      // 6. Color / Lighting Manipulation: pronounced localized brightness/chromaticity jump even with modest edge anomaly
      if (!isFlatBg && ((lumDiff > 58 && b.anom > 0.24) || (tempDiff > Math.max(26, stdT * 1.75) && b.anom > 0.26))) {
        grids.colorLight[i] = Math.min(1, Math.min(0.45, lumDiff / 120) + Math.min(0.40, tempDiff / 80) + b.anom * 0.22);
      }

      // 7. AI-Assisted Editing / Generative Fill: combines real patch AI score (if loaded) or smoothing + ELA cue
      if (aiRes?.patches?.length) {
        let pSum = 0, pCnt = 0;
        for (const p of aiRes.patches) {
          if (cx >= p.x && cx <= p.x + p.w && cy >= p.y && cy <= p.y + p.h) {
            pSum += p.probFake; pCnt++;
          }
        }
        const pAvg = pCnt ? pSum / pCnt : 0;
        if (pAvg >= 0.62 && b.anom >= 0.34) {
          grids.aiAssisted[i] = Math.min(1, pAvg * 0.65 + b.anom * 0.35);
        }
      } else if (!isFlatBg && noiseRatio < 0.62 && b.anom > 0.46) {
        grids.aiAssisted[i] = Math.min(0.70, b.anom * 0.62);
      }
    }

    // 8. Copy-Move Forgery grid from verified matched non-adjacent pairs
    for (const pair of (clonePairs || [])) {
      const ia = pair.a.by * cols + pair.a.bx;
      const ib = pair.b.by * cols + pair.b.bx;
      grids.copymove[ia] = 0.78;
      grids.copymove[ib] = 0.78;
    }

    // Group connected clusters per category into accurate original-coordinate regions
    const regions = [];
    let regNum = 1;
    const catKeys = ['insertion', 'removal', 'painting', 'textGraphic', 'compositing', 'colorLight', 'retouch', 'aiAssisted'];
    for (const cat of catKeys) {
      const g = grids[cat];
      const thresh = cat === 'aiAssisted' ? 0.50 : 0.48;
      const vis = new Uint8Array(cols * rows);
      for (let i = 0; i < cols * rows; i++) {
        if (g[i] < thresh || vis[i]) continue;
        const q = [i]; vis[i] = 1;
        let minX = cols, maxX = 0, minY = rows, maxY = 0, cnt = 0, sMax = 0;
        while (q.length) {
          const cur = q.pop(), cx = cur % cols, cy = (cur / cols) | 0;
          cnt++; if (g[cur] > sMax) sMax = g[cur];
          if (cx < minX) minX = cx; if (cx > maxX) maxX = cx;
          if (cy < minY) minY = cy; if (cy > maxY) maxY = cy;
          for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
            if (!dx && !dy) continue;
            const nx = cx + dx, ny = cy + dy;
            if (nx < 0 || ny < 0 || nx >= cols || ny >= rows) continue;
            const ni = ny * cols + nx;
            if (g[ni] >= thresh && !vis[ni]) { vis[ni] = 1; q.push(ni); }
          }
        }
        const minBlk = (cat === 'removal' || cat === 'retouch') ? 3 : 2;
        if (cnt < minBlk) continue;
        const rx = minX * blockSize, ry = minY * blockSize;
        const rw = (maxX - minX + 1) * blockSize, rh = (maxY - minY + 1) * blockSize;
        regions.push({
          id: `M${regNum++}`,
          category: cat,
          categoryLabel: CATEGORIES[cat].label,
          color: CATEGORIES[cat].color,
          x: rx, y: ry, w: rw, h: rh,
          origX: Math.round(rx * scaleX),
          origY: Math.round(ry * scaleY),
          origW: Math.round(rw * scaleX),
          origH: Math.round(rh * scaleY),
          blocks: cnt,
          confidence: Math.min(95, Math.round(sMax * 100)),
          evidenceType: cat === 'aiAssisted' && aiRes?.patches?.length ? 'ML + Forensic Indicator' : 'Traditional Forensic Indicator',
          indicators: buildIndicatorsForCat(cat, sMax, cnt, Boolean(aiRes?.patches?.length)),
          alternatives: buildAlternativesForCat(cat),
        });
      }
    }

    // Add Copy-Move region entries for up to 2 distinct matched cluster pairs (source + target)
    if ((clonePairs || []).length >= 2) {
      const pairEndpoints = [
        { pt: clonePairs[0].a, label: 'source' },
        { pt: clonePairs[0].b, label: 'matched target' },
      ];
      pairEndpoints.forEach(ep => {
        regions.push({
          id: `M${regNum++}`,
          category: 'copymove',
          categoryLabel: `${CATEGORIES.copymove.label} (${ep.label})`,
          color: CATEGORIES.copymove.color,
          x: ep.pt.x, y: ep.pt.y, w: blockSize * 2, h: blockSize * 2,
          origX: Math.round(ep.pt.x * scaleX),
          origY: Math.round(ep.pt.y * scaleY),
          origW: Math.round(blockSize * 2 * scaleX),
          origH: Math.round(blockSize * 2 * scaleY),
          blocks: clonePairs.length,
          confidence: Math.min(90, 42 + clonePairs.length * 7),
          evidenceType: 'Traditional Forensic Indicator',
          indicators: [`${clonePairs.length} matched non-adjacent textured block pair(s)`, 'Luminance & noise descriptor match'],
          alternatives: 'Naturally repeating textures (fabric, sky, foliage, studio backdrops) can produce false copy-move matches.',
        });
      });
    }

    regions.sort((a, b) => b.confidence - a.confidence);
    const topRegions = regions.slice(0, 18);

    // Editing tool provenance scan (metadata ONLY)
    const toolScan = scanEditingTools(rawBuffer);

    // Build multi-label findings list (never forces a single category!)
    const foundCats = new Set(topRegions.map(r => r.category));
    const findings = [];
    if (foundCats.has('insertion')) findings.push({ label: 'Object insertion suspected', tier: 'red' });
    if (foundCats.has('removal')) findings.push({ label: 'Object removal suspected', tier: 'orange' });
    if (foundCats.has('painting')) findings.push({ label: 'Manual painting or drawing suspected', tier: 'yellow' });
    if (foundCats.has('textGraphic')) findings.push({ label: 'Text / graphic overlay suspected', tier: 'teal' });
    if (foundCats.has('copymove')) findings.push({ label: 'Copy-move forgery suspected', tier: 'purple' });
    if (foundCats.has('compositing')) findings.push({ label: 'Image compositing suspected', tier: 'cyan' });
    if (foundCats.has('colorLight')) findings.push({ label: 'Color / lighting manipulation suspected', tier: 'lime' });
    if (foundCats.has('retouch')) findings.push({ label: 'Face / body retouching suspected', tier: 'rose' });
    if (foundCats.has('aiAssisted')) findings.push({ label: 'AI-assisted editing suspected', tier: 'pink' });
    if (toolScan.tools.length) findings.push({ label: `Editing metadata: ${toolScan.tools.join(', ')}`, tier: 'amber' });

    if (!findings.length) {
      findings.push(indicators?.isLowEvidence
        ? { label: 'Inconclusive / insufficient evidence', tier: 'muted' }
        : { label: 'Original-looking / no significant manipulation detected', tier: 'green' });
    }

    // Global directional resampling / geometric-stretch indicator (honest full-frame cue, never a fake box)
    let gxSum = 0, gySum = 0;
    for (let y = 1; y < h - 1; y += 2) {
      for (let x = 1; x < w - 1; x += 2) {
        const i = y * w + x;
        gxSum += Math.abs(lum[i + 1] - lum[i - 1]);
        gySum += Math.abs(lum[i + w] - lum[i - w]);
      }
    }
    const anisotropicRatio = gySum > 0 ? Math.max(gxSum / gySum, gySum / gxSum) : 1;
    const anisotropicFlag = anisotropicRatio >= 1.55;

    return {
      cols, rows, blockSize, w, h, scaleX, scaleY,
      grids,
      regions: topRegions,
      clonePairs: clonePairs || [],
      findings,
      toolScan,
      anisotropicRatio: Number(anisotropicRatio.toFixed(3)),
      anisotropicFlag,
      elapsedMs: Math.round(performance.now() - t0),
    };
  }

  function buildIndicatorsForCat(cat, sMax, cnt, hasAiViT) {
    if (cat === 'painting') return ['Flat saturated RGB color stroke', 'High-contrast edge boundary', `${cnt} block(s) affected`];
    if (cat === 'textGraphic') return ['Uniform flat box background', 'Axis-aligned horizontal/vertical glyph edges', `${cnt} block(s) affected`];
    if (cat === 'removal') return ['Locally over-smoothed texture inside noisier surroundings', 'High-frequency noise collapse vs. 2-block ring', `${cnt} block(s) affected`];
    if (cat === 'retouch') return ['Localized skin/pore smoothing inside detected face box', 'High-frequency noise collapse vs. surrounding features', `${cnt} block(s) affected`];
    if (cat === 'insertion') return ['Multi-signal ELA/noise spike', 'Color-temperature or edge discontinuity vs. ring', `${cnt} block(s) affected`];
    if (cat === 'compositing') return ['Localized color-temperature / lighting mismatch', 'Foreground-vs-surroundings shift', `${cnt} block(s) affected`];
    if (cat === 'colorLight') return ['Localized brightness or chromaticity outlier', 'Differs from surrounding illumination ring', `${cnt} block(s) affected`];
    if (cat === 'aiAssisted') return hasAiViT ? ['Patch-level AI ViT score elevated', 'Co-located spatial forensic anomaly'] : ['Heuristic smooth-patch + ELA cue (AI ViT not loaded)'];
    return [`Intensity ${(sMax * 100).toFixed(0)}%`];
  }

  function buildAlternativesForCat(cat) {
    const map = {
      painting: 'Solid colored clothing, signs, or bright natural paint/decor can trigger similar flat-stroke cues.',
      textGraphic: 'Real-world printed signage, clothing logos, screens, or architectural grids trigger axis-aligned text/box cues.',
      removal: 'Shallow depth-of-field bokeh, smooth skin, fog, or denoising filters can look like erased/inpainted patches.',
      retouch: 'Studio beauty lighting, soft focus, makeup, or camera portrait-mode smoothing can mimic facial retouching.',
      insertion: 'High-contrast natural foreground objects, harsh flash lighting, or sharp refocus boundaries can cause similar spikes.',
      compositing: 'Mixed real-world lighting (e.g., colored neon/window light) or shadows naturally shift local color temperature.',
      colorLight: 'Strong sunlight highlights, shadows, specular reflections, or window light naturally cause sharp brightness/color shifts.',
      aiAssisted: 'Beauty smoothing, portrait mode, or JPEG re-compression can mimic AI-assisted fill artifacts.',
      copymove: 'Repeating real patterns often match across non-adjacent image blocks.',
    };
    return map[cat] || 'Compression, resizing, and normal image processing can trigger false positives.';
  }

  // Render independent toggled overlays directly onto canvas
  function renderUniversalOverlay(canvas, origCanvas, univ, activeLayers, heatCanvas = null, opacity = 0.85) {
    canvas.width = origCanvas.width;
    canvas.height = origCanvas.height;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(origCanvas, 0, 0);
    if (!univ) return;

    const { cols, rows, blockSize, grids, regions, clonePairs } = univ;

    // Optional continuous manipulation heatmap beneath category layers
    if (activeLayers.heatmap && heatCanvas) {
      ctx.save();
      ctx.globalAlpha = Math.max(0.1, Math.min(1, opacity));
      ctx.drawImage(heatCanvas, 0, 0, canvas.width, canvas.height);
      ctx.restore();
    }

    // Draw independent per-category translucent block overlays
    for (const [cat, spec] of Object.entries(CATEGORIES)) {
      if (!activeLayers[cat]) continue;
      const g = grids[cat];
      if (!g) continue;
      for (let by = 0; by < rows; by++) {
        for (let bx = 0; bx < cols; bx++) {
          const v = g[by * cols + bx];
          if (v < 0.44) continue;
          ctx.fillStyle = hexAlpha(spec.color, Math.min(0.50, (0.16 + v * 0.28) * opacity));
          ctx.fillRect(bx * blockSize, by * blockSize, blockSize, blockSize);
        }
      }
    }

    // Copy-move dashed vectors
    if (activeLayers.copymove && clonePairs.length) {
      ctx.save();
      ctx.strokeStyle = '#c084fc';
      ctx.setLineDash([5, 4]); ctx.lineWidth = 1.6;
      for (const p of clonePairs.slice(0, 8)) {
        const ax = p.a.x + blockSize / 2, ay = p.a.y + blockSize / 2;
        const bx = p.b.x + blockSize / 2, by = p.b.y + blockSize / 2;
        ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
        ctx.fillStyle = '#c084fc';
        ctx.beginPath(); ctx.arc(ax, ay, 3.2, 0, Math.PI * 2); ctx.fill();
        ctx.beginPath(); ctx.arc(bx, by, 3.2, 0, Math.PI * 2); ctx.fill();
      }
      ctx.restore();
    }

    // Bounding boxes for visible categories (with edge clamping & anti-overlap label stacking)
    const placedLabels = [];
    const overlaps = (a, b) => a.x < b.x + b.w + 2 && a.x + a.w + 2 > b.x && a.y < b.y + b.h + 1 && a.y + a.h + 1 > b.y;
    const ordered = [...regions].sort((a, b) => (activeLayers._selectedId === a.id ? 1 : 0) - (activeLayers._selectedId === b.id ? 1 : 0));

    ordered.forEach(r => {
      if (!activeLayers[r.category]) return;
      const sel = activeLayers._selectedId === r.id;
      ctx.save();
      ctx.strokeStyle = sel ? '#ffffff' : r.color;
      ctx.lineWidth = sel ? 2.6 : 1.7;
      ctx.strokeRect(r.x, r.y, r.w, r.h);

      const tag = `${r.id} · ${CATEGORIES[r.category].short}`;
      ctx.font = 'bold 9.5px "Segoe UI", sans-serif';
      const tw = ctx.measureText(tag).width + 8;
      const th = 14;
      const lx = Math.max(2, Math.min(canvas.width - tw - 2, r.x));
      let ly = r.y - th - 1 >= 2 ? r.y - th - 1 : Math.min(canvas.height - th - 2, r.y + r.h + 2);

      // Avoid stacking overlapping label pills on top of each other (e.g., M1/M7/M10 sharing EDITED TAG)
      let guard = 0;
      while (placedLabels.some(p => overlaps({ x: lx, y: ly, w: tw, h: th }, p)) && guard < 8) {
        if (ly - (th + 2) >= 2) ly -= (th + 2);
        else ly = Math.min(canvas.height - th - 2, ly + th + 2);
        guard++;
      }
      placedLabels.push({ x: lx, y: ly, w: tw, h: th });

      ctx.fillStyle = sel ? '#ffffff' : r.color;
      ctx.fillRect(lx, ly, tw, th);
      ctx.fillStyle = (sel || r.category === 'painting' || r.category === 'colorLight') ? '#09090b' : '#ffffff';
      ctx.fillText(tag, lx + 4, ly + 10.5);
      ctx.restore();
    });
  }

  // Genuine Reference-Image Pixel Diff (only when user explicitly supplies a reference!)
  function computeReferenceDiff(origCanvas, refImg) {
    const w = origCanvas.width, h = origCanvas.height;
    const rc = document.createElement('canvas'); rc.width = w; rc.height = h;
    const rctx = rc.getContext('2d', { willReadFrequently: true });
    rctx.drawImage(refImg, 0, 0, w, h);

    const oData = origCanvas.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, w, h).data;
    const rData = rctx.getImageData(0, 0, w, h).data;

    const diffCanvas = document.createElement('canvas'); diffCanvas.width = w; diffCanvas.height = h;
    const dctx = diffCanvas.getContext('2d');
    const out = dctx.createImageData(w, h);
    let changed = 0;

    for (let i = 0; i < w * h; i++) {
      const p = i * 4;
      const d = (Math.abs(oData[p] - rData[p]) + Math.abs(oData[p + 1] - rData[p + 1]) + Math.abs(oData[p + 2] - rData[p + 2])) / 3;
      if (d > 14) {
        changed++;
        out.data[p] = 239; out.data[p + 1] = d > 42 ? 68 : 165; out.data[p + 2] = 68; out.data[p + 3] = Math.min(235, 95 + d * 2);
      } else {
        out.data[p] = oData[p] * 0.45; out.data[p + 1] = oData[p + 1] * 0.45; out.data[p + 2] = oData[p + 2] * 0.45; out.data[p + 3] = 255;
      }
    }
    dctx.putImageData(out, 0, 0);
    return { diffCanvas, changedPct: Number(((changed / (w * h)) * 100).toFixed(2)) };
  }

  // Real Multi-Edit Test Demo (injects painted stroke + graphic badge + smoothed patch!)
  function injectMultiEditDemo(sourceCanvas) {
    const c = document.createElement('canvas');
    c.width = sourceCanvas.width; c.height = sourceCanvas.height;
    const ctx = c.getContext('2d');
    ctx.drawImage(sourceCanvas, 0, 0);

    // 1. Simulated MS Paint brush stroke (top-left area)
    ctx.save();
    ctx.strokeStyle = '#ff1f4b'; ctx.lineWidth = 10; ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(c.width * 0.10, c.height * 0.18);
    ctx.quadraticCurveTo(c.width * 0.22, c.height * 0.12, c.width * 0.28, c.height * 0.24);
    ctx.stroke();
    ctx.restore();

    // 2. Added graphic sticker/text badge (bottom-right)
    ctx.save();
    ctx.fillStyle = '#0ea5e9';
    ctx.fillRect(Math.round(c.width * 0.68), Math.round(c.height * 0.78), 118, 34);
    ctx.fillStyle = '#ffffff'; ctx.font = 'bold 16px "Segoe UI", sans-serif';
    ctx.fillText('EDITED TAG', Math.round(c.width * 0.68) + 12, Math.round(c.height * 0.78) + 23);
    ctx.restore();

    // 3. Smoothed object-removal/inpaint-like patch on cheek
    const pw = Math.round(c.width * 0.15), ph = Math.round(c.height * 0.12);
    const px = Math.round(c.width * 0.52), py = Math.round(c.height * 0.38);
    const patch = document.createElement('canvas'); patch.width = pw; patch.height = ph;
    const pctx = patch.getContext('2d');
    pctx.filter = 'blur(4.5px) brightness(1.06)';
    pctx.drawImage(sourceCanvas, px, py, pw, ph, 0, 0, pw, ph);
    ctx.save();
    ctx.beginPath(); ctx.ellipse(px + pw / 2, py + ph / 2, pw / 2, ph / 2, 0, 0, Math.PI * 2); ctx.clip();
    ctx.drawImage(patch, px, py);
    ctx.restore();

    return c;
  }

  function hexAlpha(hex, alpha) {
    const r = parseInt(hex.slice(1, 3), 16);
    const g = parseInt(hex.slice(3, 5), 16);
    const b = parseInt(hex.slice(5, 7), 16);
    return `rgba(${r},${g},${b},${alpha.toFixed(3)})`;
  }

  // Structured "Possible Creation & Editing Source" attribution (never blames ChatGPT/Gemini from generic AI score!)
  function buildSourceAttribution(toolScan, sightengine, analysis) {
    const tools = new Set(toolScan?.tools || []);
    const hasC2pa = (toolScan?.provenance || []).some(p => /c2pa|jumb/i.test(p));
    const genMap = sightengine?.generators || {};
    const aiHigh = sightengine?.status === 'ok' && typeof sightengine.aiGenerated === 'number' && sightengine.aiGenerated >= 0.90;

    const candidates = [
      { name: 'ChatGPT / OpenAI', type: 'GenAI' },
      { name: 'Google Gemini', type: 'GenAI' },
      { name: 'Adobe Firefly', type: 'GenAI' },
      { name: 'Midjourney', type: 'GenAI' },
      { name: 'Stable Diffusion', type: 'GenAI' },
      { name: 'Microsoft Paint', type: 'Editor' },
      { name: 'Adobe Photoshop', type: 'Editor' },
      { name: 'Canva', type: 'Editor' },
      { name: 'PicsArt', type: 'Editor' },
    ];

    const rows = candidates.map(c => {
      const inMeta = tools.has(c.name);
      const genKey = Object.keys(genMap).find(k => c.name.toLowerCase().includes(k.toLowerCase()) || k.toLowerCase().includes(c.name.toLowerCase().split(' ')[0]));
      const visScore = genKey ? genMap[genKey] : null;
      if (inMeta && hasC2pa && c.type === 'GenAI') {
        return { name: c.name, type: c.type, source: 'Header + C2PA marker', strength: 'Strong (unverified sig.)', status: 'Verified provenance', note: 'C2PA/metadata marker present (cryptographic chain requires external verifier).' };
      }
      if (inMeta) {
        const note = c.name === 'Microsoft Paint'
          ? 'Editing software metadata indicates Microsoft Paint was involved in processing. This alone does not establish what was changed.'
          : 'Header tag found. Metadata can be stripped or modified and does not prove manipulation.';
        return { name: c.name, type: c.type, source: 'EXIF / XMP / PNG metadata', strength: 'Metadata tag', status: 'Metadata-indicated', note };
      }
      if (typeof visScore === 'number' && visScore >= 0.5) {
        return { name: c.name, type: c.type, source: 'Sightengine generator hint', strength: `${Math.round(visScore * 100)}%`, status: 'Possible association', note: 'Visual score only; not definitive generator attribution.' };
      }
      return { name: c.name, type: c.type, source: '—', strength: 'None', status: 'Not detected', note: c.type === 'GenAI' && aiHigh ? 'Generic AI score is high, but cannot attribute specifically to this tool.' : 'No matching provenance or visual marker.' };
    });

    const otherTools = [...tools].filter(t => !candidates.some(c => c.name === t) && t !== 'C2PA Content Credentials');
    if (otherTools.length) {
      rows.push({ name: otherTools.join(', '), type: 'Other', source: 'EXIF / XMP / PNG metadata', strength: 'Metadata tag', status: 'Metadata-indicated', note: 'Other software tag found in file header.' });
    }
    const anyDetected = rows.some(r => r.status !== 'Not detected');
    rows.push({
      name: 'Unknown Source',
      type: 'Fallback',
      source: anyDetected ? 'Partial attribution' : 'No reliable tags',
      strength: anyDetected ? 'Low' : '—',
      status: anyDetected ? 'Unknown' : 'Unknown',
      note: anyDetected ? 'Exact origin/editing sequence cannot be fully confirmed from a single image.' : 'Editing application cannot be determined from available evidence.',
    });

    const summary = anyDetected
      ? rows.filter(r => r.status === 'Verified provenance' || r.status === 'Metadata-indicated').map(r => r.name).join(', ') || 'Possible visual hint'
      : (aiHigh ? 'Unknown AI generator' : 'Unknown / none found');
    return { rows, summary, hasC2pa };
  }

  global.UniversalManipulation = {
    CATEGORIES,
    scanEditingTools,
    buildSourceAttribution,
    analyzeUniversal,
    renderUniversalOverlay,
    computeReferenceDiff,
    injectMultiEditDemo,
  };
})(window);
