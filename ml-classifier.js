/* =====================================================================
 * FORENSICS.AI — Modular Multi-Model Inference Manager (ONNX ViT + Fusion)
 * ===================================================================== */
(function (global) {
  'use strict';

  const MODELS = {
    aiImage: {
      key: 'aiImage', role: 'Secondary / Legacy Browser AI Screening (demoted)',
      id: 'onnx-community/ai-image-detection-ONNX',
      name: 'ViT-Base ONNX (capcheck — Legacy)',
      source: 'Hugging Face · onnx-community',
      version: 'ai-image-detection-ONNX',
      license: 'Verify upstream card terms',
      pipe: null, device: null, dtype: null,
    },
    deepfake: {
      key: 'deepfake', role: 'Optional Face-Level Deepfake Screening',
      id: 'onnx-community/Deep-Fake-Detector-v2-Model-ONNX',
      name: 'Deep-Fake-Detector-v2 (ViT ONNX)',
      source: 'Hugging Face · onnx-community',
      version: 'Deep-Fake-Detector-v2-Model-ONNX',
      license: 'Verify upstream card terms',
      pipe: null, device: null, dtype: null,
    },
  };

  const MODEL_AUDIT = [
    { name: 'Smaug AI Image Detector', id: 'abacusai/Smaug-AI-Image-Detector', arch: 'EmbeddingGemma-2 Vision (439M)', license: 'Apache-2.0', runtime: 'Python Backend', role: 'Primary Candidate', status: 'Pending backend start', validated: 'Not yet evaluated locally' },
    { name: 'SMOGY AI Images Detector', id: 'Smogy/SMOGY-Ai-images-detector', arch: 'Swin Transformer', license: 'CC-BY-NC-4.0', runtime: 'Python Backend', role: 'Independent Comparison', status: 'Pending backend start', validated: 'Not yet evaluated locally' },
    { name: 'SigLIP AI vs Human', id: 'Ateeqq/ai-vs-human-image-detector', arch: 'SigLIP Classifier', license: 'Verify repo terms', runtime: 'Python / ONNX export', role: 'Alternative Secondary', status: 'Optional config', validated: 'Not yet evaluated locally' },
    { name: 'SDXL Detector', id: 'Organika/sdxl-detector', arch: 'Swin Transformer', license: 'CC-BY-NC-3.0', runtime: 'PyTorch', role: 'SDXL-era Baseline', status: 'Reference only', validated: 'Biased to SDXL-era generators' },
    { name: 'Browser ViT ONNX (Legacy)', id: 'onnx-community/ai-image-detection-ONNX', arch: 'ViT-Base (capcheck)', license: 'Verify upstream terms', runtime: 'Browser WASM/WebGPU', role: 'Demoted Secondary', status: 'Opt-in browser screening', validated: 'Weak on FLUX/Midjourney v6/Firefly' },
  ];

  const PLANNED_MODELS = [
    { role: 'Primary AI Classifier', name: 'Smaug-AI-Image-Detector (abacusai) + calibration', status: 'Ready in backend/server.py (needs Python)' },
    { role: 'Independent Vision Comparator', name: 'SMOGY / SigLIP (generator-disjoint eval)', status: 'Ready in backend/server.py (needs Python)' },
    { role: 'Custom Trained Detector', name: 'ConvNeXt / EfficientNet-B3 (backend/train_and_eval.py)', status: 'Pipeline ready (needs dataset + Python/GPU)' },
    { role: 'Primary Deepfake Classifier', name: 'XceptionNet (FaceForensics++ / Celeb-DF)', status: 'Planned (gated datasets + GPU required)' },
    { role: 'Pixel-Level Segmentation', name: 'U-Net / SegFormer (Ground-Truth Masks)', status: 'Planned (using spatial fusion)' },
  ];

  let operatingMode = 'online-setup';
  let tfjs = null;

  function setOperatingMode(mode) { operatingMode = mode === 'offline' ? 'offline' : 'online-setup'; }
  function getOperatingMode() { return operatingMode; }

  async function ensureRuntime() {
    if (tfjs) return tfjs;
    if (operatingMode === 'offline') throw new Error('Offline Mode active: external CDN runtime import blocked.');
    tfjs = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.4.0');
    tfjs.env.allowLocalModels = false;
    tfjs.env.useBrowserCache = true;
    return tfjs;
  }

  async function loadModel(key, onProgress = () => {}) {
    const m = MODELS[key];
    if (!m) throw new Error(`Unknown model: ${key}`);
    if (m.pipe) return m;
    if (operatingMode === 'offline') throw new Error('Offline Mode active — switch to Local Online Setup to download weights once.');

    onProgress({ pct: 6, text: 'Loading Transformers.js runtime…' });
    const { pipeline } = await ensureRuntime();
    const hasGpu = Boolean(navigator.gpu);
    const candidates = [...(hasGpu ? [{ dtype: 'fp32', device: 'webgpu' }] : []), { dtype: 'q8', device: 'wasm' }, { dtype: 'fp32', device: 'wasm' }];

    let lastErr = null;
    for (const cfg of candidates) {
      try {
        onProgress({ pct: 14, text: `Downloading ${m.name} (${cfg.device}/${cfg.dtype})…` });
        m.pipe = await pipeline('image-classification', m.id, {
          dtype: cfg.dtype, device: cfg.device,
          progress_callback: info => { if (info && typeof info.progress === 'number') onProgress({ pct: Math.min(99, Math.round(info.progress)), text: `Caching ${info.file || 'weights'}…` }); },
        });
        m.device = cfg.device; m.dtype = cfg.dtype;
        onProgress({ pct: 100, text: `${m.name} ready (${cfg.device}/${cfg.dtype})` });
        return m;
      } catch (err) { lastErr = err; console.warn(`${m.name} (${cfg.device}/${cfg.dtype}) failed:`, err); }
    }
    throw lastErr || new Error(`Failed to load ${m.name}`);
  }

  function extractProbFake(outputs) {
    const fakeObj = outputs.find(x => /deepfake|fake|ai|synthetic/i.test(x.label));
    const realObj = outputs.find(x => /real/i.test(x.label));
    return fakeObj ? fakeObj.score : (realObj ? 1 - realObj.score : null);
  }

  async function runAiDetection(canvas, opts = {}) {
    const m = MODELS.aiImage;
    if (!m.pipe) return { available: false, modelName: m.name, version: m.version };
    const t0 = performance.now();
    const globalOut = await m.pipe(canvas.toDataURL('image/jpeg', 0.92));
    const globalProb = extractProbFake(globalOut);
    const patches = [];
    if (opts.patchAnalysis !== false && !opts.signal?.aborted) {
      const pw = Math.round(canvas.width * 0.62), ph = Math.round(canvas.height * 0.62);
      const coords = [[0, 0], [canvas.width - pw, 0], [0, canvas.height - ph], [canvas.width - pw, canvas.height - ph], [Math.round((canvas.width - pw) / 2), Math.round((canvas.height - ph) / 2)]];
      const pc = document.createElement('canvas'); pc.width = pw; pc.height = ph;
      const pctx = pc.getContext('2d');
      for (let i = 0; i < coords.length; i++) {
        if (opts.signal?.aborted) break;
        const [x, y] = coords[i];
        pctx.clearRect(0, 0, pw, ph); pctx.drawImage(canvas, x, y, pw, ph, 0, 0, pw, ph);
        const pf = extractProbFake(await m.pipe(pc.toDataURL('image/jpeg', 0.90)));
        if (pf !== null) patches.push({ id: `P${i + 1}`, x, y, w: pw, h: ph, probFake: pf, pct: Math.round(pf * 100) });
        if (opts.onPatchProgress) opts.onPatchProgress(i + 1, coords.length);
      }
    }
    const ps = patches.map(p => p.probFake);
    return {
      available: true, modelName: m.name, version: m.version, device: m.device, dtype: m.dtype,
      globalProb, globalPct: globalProb !== null ? Math.round(globalProb * 100) : null,
      raw: globalOut, patches,
      spread: ps.length ? Number((Math.max(...ps) - Math.min(...ps)).toFixed(3)) : 0,
      ms: Math.round(performance.now() - t0),
    };
  }

  async function runDeepfakeDetection(canvas, faces, opts = {}) {
    const m = MODELS.deepfake;
    if (!faces.length) return { applicable: false, available: false, faces: [] };
    if (!m.pipe) return { applicable: true, available: false, modelName: m.name, version: m.version, faces: [] };
    const t0 = performance.now(), results = [];
    for (const f of faces) {
      if (opts.signal?.aborted) break;
      const padX = Math.round(f.w * 0.22), padY = Math.round(f.h * 0.22);
      const sx = Math.max(0, f.x - padX), sy = Math.max(0, f.y - padY);
      const sw = Math.min(canvas.width - sx, f.w + padX * 2), sh = Math.min(canvas.height - sy, f.h + padY * 2);
      const fc = document.createElement('canvas'); fc.width = Math.max(64, sw); fc.height = Math.max(64, sh);
      fc.getContext('2d').drawImage(canvas, sx, sy, sw, sh, 0, 0, fc.width, fc.height);
      const out = await m.pipe(fc.toDataURL('image/jpeg', 0.92)), pf = extractProbFake(out);
      results.push({ faceId: f.id, box: f, probFake: pf, pct: pf !== null ? Math.round(pf * 100) : null, raw: out });
    }
    const valid = results.filter(r => r.probFake !== null);
    const maxProb = valid.length ? Math.max(...valid.map(r => r.probFake)) : null;
    return {
      applicable: true, available: true, modelName: m.name, version: m.version, device: m.device, dtype: m.dtype,
      faces: results, maxProb, maxPct: maxProb !== null ? Math.round(maxProb * 100) : null, ms: Math.round(performance.now() - t0),
    };
  }

  function fuseEvidence(analysis, metadata, aiRes, dfRes) {
    const { indicators, regions, faceResult, flaggedAreaPct, clonePairs } = analysis;
    const hasAiMeta = Boolean(metadata?.aiHits?.length), hasEdMeta = Boolean(metadata?.editorHits?.length);

    let ai;
    if (aiRes?.available && aiRes.globalProb !== null) {
      const p = aiRes.globalProb, isPartial = aiRes.patches?.length >= 3 && aiRes.spread >= 0.35;
      const ev = [{ title: 'Whole-image ViT', observed: `${aiRes.globalPct}% AI-generated likelihood`, where: 'Entire image', method: aiRes.modelName, why: 'Global synthetic signature', alt: 'Heavy filtering or CIFAKE domain shift' }];
      if (aiRes.patches?.length) ev.push({ title: 'Patch-level analysis', observed: `${aiRes.patches.filter(x => x.probFake >= 0.65).length}/${aiRes.patches.length} patches ≥65%`, where: '5 overlapping patches', method: aiRes.modelName, why: isPartial ? 'Large spread suggests possible partial AI / edit' : 'Consistent across frame', alt: 'Uniform low-detail patches may skew scores' });
      if (hasAiMeta) ev.push({ title: 'AI metadata tag', observed: metadata.aiHits.join(', '), where: 'File header', method: 'Binary scan', why: 'Provenance clue', alt: 'Metadata alone never confirms AI generation' });
      if (p >= 0.65 || (isPartial && Math.max(...aiRes.patches.map(x => x.probFake)) >= 0.72)) ai = { state: isPartial && p < 0.65 ? 'Likely partial AI indicators' : 'Likely detected', tier: 'flagged', likelihood: `${aiRes.globalPct}% AI`, model: `${aiRes.modelName} (${aiRes.device}/${aiRes.dtype})`, inferenceMs: `${aiRes.ms} ms`, interpretation: 'Classifier identified patterns associated with AI-generated imagery. Model prediction, not definitive proof.', evidence: ev };
      else if (p <= 0.35) ai = { state: 'No strong evidence detected', tier: 'clean', likelihood: `${aiRes.globalPct}% AI`, model: `${aiRes.modelName} (${aiRes.device}/${aiRes.dtype})`, inferenceMs: `${aiRes.ms} ms`, interpretation: 'No strong AI-generated patterns detected. Newer generators may still evade CIFAKE-trained models.', evidence: ev };
      else ai = { state: 'Inconclusive', tier: 'inconclusive', likelihood: `${aiRes.globalPct}% AI`, model: `${aiRes.modelName} (${aiRes.device}/${aiRes.dtype})`, inferenceMs: `${aiRes.ms} ms`, interpretation: 'Classifier confidence lies in an uncertain band.', evidence: ev };
    } else {
      const ev = [];
      if (hasAiMeta) ev.push({ title: 'AI metadata clue', observed: metadata.aiHits.join(', '), where: 'File header', method: 'Binary scan', why: 'Provenance tag', alt: 'Editable/spoofable' });
      if (indicators.freqScore >= 20) ev.push({ title: 'Frequency grid cue', observed: `Score ${indicators.freqScore}/100`, where: 'Global high-pass', method: 'Periodicity check', why: 'Possible upsampling cue', alt: 'JPEG/resizing creates similar peaks' });
      ai = { state: 'Model unavailable', tier: 'inconclusive', likelihood: '—', model: 'ViT-Base ONNX not loaded', inferenceMs: '—', interpretation: hasAiMeta ? 'AI-related metadata found, but metadata alone cannot confirm AI generation. Load AI-Image ViT for visual inference.' : 'Click Load on AI-Image ViT for real client-side whole-image & 5-patch AI detection.', evidence: ev };
    }

    let deepfake;
    if (!faceResult.faces.length) {
      deepfake = { state: 'Not applicable', tier: 'inconclusive', faceCount: 0, likelihood: '—', model: faceResult.method, inferenceMs: '—', interpretation: 'No face detected — face-specific deepfake detection is not applicable.', evidence: [{ title: 'Face check', observed: '0 faces found', where: 'Full frame', method: faceResult.method, why: 'Prevents misapplying face model to non-faces', alt: 'Extreme angles/lighting may be missed' }] };
    } else if (dfRes?.available && dfRes.maxProb !== null) {
      const p = dfRes.maxProb;
      const ev = dfRes.faces.map(f => ({ title: `Face ${f.faceId} crop`, observed: `${f.pct}% deepfake likelihood`, where: `X:${f.box.x}, Y:${f.box.y}`, method: dfRes.modelName, why: 'Face-level classifier output', alt: 'Blur, makeup, or lighting shift scores' }));
      deepfake = { state: p >= 0.65 ? 'Likely detected' : p <= 0.35 ? 'No strong evidence detected' : 'Inconclusive', tier: p >= 0.65 ? 'flagged' : p <= 0.35 ? 'clean' : 'inconclusive', faceCount: faceResult.faces.length, likelihood: `${dfRes.maxPct}% deepfake`, model: `${dfRes.modelName} (${dfRes.device}/${dfRes.dtype})`, inferenceMs: `${dfRes.ms} ms`, interpretation: p >= 0.65 ? 'Strong synthetic/deepfake indicators on a cropped face. Face-level result only.' : p <= 0.35 ? 'No strong deepfake indicators on cropped face(s).' : 'Deepfake classifier is uncertain.', evidence: ev };
    } else {
      deepfake = { state: 'Model unavailable', tier: 'inconclusive', faceCount: faceResult.faces.length, likelihood: '—', model: `${faceResult.method} · Deepfake ViT not loaded`, inferenceMs: '—', interpretation: `${faceResult.faces.length} face(s) detected. A detected face never indicates a deepfake — click Load on Deepfake ViT for real inference.`, evidence: faceResult.faces.map(f => ({ title: `Face ${f.id}`, observed: `${f.w}×${f.h}px`, where: `X:${f.x}, Y:${f.y}`, method: faceResult.method, why: 'Ready for face crop inference', alt: 'Heuristic fallback when native API unavailable' })) };
    }

    let manip;
    const evC = [];
    if (regions.length) evC.push({ title: 'Localized anomalies', observed: `${regions.length} region(s) (${flaggedAreaPct.toFixed(1)}% area)`, where: regions.slice(0, 3).map(r => `${r.id} (${r.zone})`).join(', '), method: 'ELA+Noise+Edge+Texture', why: 'Differs from surrounding foreground', alt: 'Resizing/re-compression' });
    if (clonePairs.length >= 2) evC.push({ title: 'Similar distant blocks', observed: `${clonePairs.length} pair(s)`, where: 'Across blocks', method: 'Block matching', why: 'Possible copy-move cue', alt: 'Repeating textures' });
    if (hasEdMeta) evC.push({ title: 'Editing software tag', observed: metadata.editorHits.join(', '), where: 'File header', method: 'Binary scan', why: 'Direct provenance clue', alt: 'Color adjustment ≠ forgery' });
    if (!evC.length) evC.push({ title: 'Spatial consistency', observed: 'No outlier clusters', where: 'Full frame', method: 'Spatial Forensic Fusion', why: 'Consistent baseline', alt: 'Re-compression erases cues' });

    if (indicators.isLowEvidence) manip = { state: 'Inconclusive', tier: 'inconclusive', regionCount: 0, areaPct: 0, interpretation: 'Insufficient visual detail for reliable spatial analysis.', evidence: evC };
    else if (regions.length && (regions[0].peakIntensity >= 0.72 || flaggedAreaPct >= 3.5)) manip = { state: 'Likely detected', tier: 'flagged', regionCount: regions.length, areaPct: Number(flaggedAreaPct.toFixed(1)), interpretation: 'Multiple forensic irregularities compared with nearby areas. Consistent with editing/compositing, or benign resizing/compression.', evidence: evC };
    else if (regions.length || hasEdMeta || clonePairs.length >= 3) manip = { state: 'Inconclusive', tier: 'review', regionCount: regions.length, areaPct: Number(flaggedAreaPct.toFixed(1)), interpretation: 'Moderate irregularities detected — verify manually.', evidence: evC };
    else manip = { state: 'No strong evidence detected', tier: 'clean', regionCount: 0, areaPct: 0, interpretation: 'No major localized manipulation signs found. Does not prove authenticity.', evidence: evC };

    let disagreement = null;
    if (aiRes?.available && dfRes?.available && faceResult.faces.length && Math.abs(aiRes.globalProb - dfRes.maxProb) >= 0.40) {
      disagreement = `Model Disagreement: AI-Image ViT scored ${aiRes.globalPct}% AI while Deepfake ViT scored ${dfRes.maxPct}% deepfake. Inspect both independently.`;
    } else if (aiRes?.available && aiRes.globalProb <= 0.30 && manip.tier === 'flagged') {
      disagreement = `Signal Disagreement: Whole-image AI detector leans camera-origin (${100 - aiRes.globalPct}% real), while spatial forensics flagged ${regions.length} localized region(s) — typical of an edited real photograph.`;
    }
    return { ai, deepfake, manip, disagreement };
  }

  async function checkBackendHealth() {
    if (operatingMode === 'offline') return { status: 'offline', message: 'Offline Mode active.' };
    try {
      const r = await fetch('/api/ml-backend/health', { cache: 'no-store' });
      return await r.json();
    } catch {
      return { status: 'offline', message: 'Proxy unavailable.' };
    }
  }

  async function runBackendAiDetection(canvas, fileName, opts = {}) {
    if (operatingMode === 'offline') return { available: false, reason: 'Offline Mode active.' };
    try {
      const blob = await new Promise(res => canvas.toBlob(res, 'image/jpeg', 0.94));
      if (!blob) return { available: false, reason: 'Canvas encode failed.' };
      const fd = new FormData();
      fd.append('file', blob, fileName || 'image.jpg');
      fd.append('run_patches', opts.patchAnalysis === false ? 'false' : 'true');
      const r = await fetch('/api/ml-backend/analyze', { method: 'POST', body: fd, signal: opts.signal });
      if (!r.ok) {
        const d = await r.json().catch(() => ({}));
        return { available: false, reason: d.error || `HTTP ${r.status}` };
      }
      return { available: true, ...(await r.json()) };
    } catch (err) {
      return { available: false, reason: err?.message || 'Backend unreachable.' };
    }
  }

  function buildDetectorComparison(backendRes, browserAiRes) {
    const entries = [];
    if (backendRes?.available && Array.isArray(backendRes.detectors)) {
      for (const d of backendRes.detectors) {
        const prob = d.calibratedProb ?? d.rawScore;
        entries.push({
          label: d.id?.includes('Smaug') ? 'Smaug (Primary)' : 'Secondary Vision',
          role: d.role, id: d.id, arch: d.arch || '—', license: d.license || '—',
          status: d.status, calibrated: Boolean(d.calibrated),
          pct: typeof prob === 'number' ? Math.round(prob * 100) : null,
          rawScore: d.rawScore, error: d.error || null, inferenceMs: d.inferenceMs || null,
        });
      }
    } else {
      entries.push({ label: 'Smaug (Primary)', role: 'Primary Backend', id: 'abacusai/Smaug-AI-Image-Detector', arch: 'EmbeddingGemma-2 Vision', license: 'Apache-2.0', status: 'offline', pct: null, error: backendRes?.reason || 'Python backend offline' });
      entries.push({ label: 'SMOGY / SigLIP', role: 'Independent Comparison', id: 'Smogy/SMOGY-Ai-images-detector', arch: 'Swin Transformer', license: 'CC-BY-NC-4.0', status: 'offline', pct: null, error: backendRes?.reason || 'Python backend offline' });
    }
    entries.push({
      label: 'Browser ViT (Legacy)',
      role: 'Secondary / Legacy Screening',
      id: MODELS.aiImage.id,
      arch: 'ViT-Base ONNX',
      license: MODELS.aiImage.license,
      status: browserAiRes?.available ? 'ok' : 'not-loaded',
      calibrated: false,
      pct: browserAiRes?.available ? browserAiRes.globalPct : null,
      error: browserAiRes?.available ? null : 'Not loaded (click Load in left panel)',
      inferenceMs: browserAiRes?.ms || null,
    });

    const active = entries.filter(e => typeof e.pct === 'number');
    let agreement = 'No detectors active', verdict = 'Inconclusive', reason = 'Start backend/server.py (Smaug + SMOGY/SigLIP) or opt-in load Browser ViT ONNX for screening.';
    if (backendRes?.available && backendRes.verdict) {
      verdict = backendRes.verdict.category;
      agreement = backendRes.verdict.agreement;
      reason = backendRes.verdict.reason;
    } else if (active.length === 1) {
      const p = active[0].pct / 100;
      verdict = p >= 0.72 ? 'Likely AI-generated image' : p <= 0.28 ? 'Likely authentic photograph' : 'Inconclusive';
      agreement = 'Single legacy detector (uncalibrated)';
      reason = 'Legacy browser ViT only — cannot verify against modern generators (FLUX, Midjourney v6, Firefly) without backend models.';
    } else if (active.length >= 2) {
      const spread = Math.max(...active.map(x => x.pct)) - Math.min(...active.map(x => x.pct));
      agreement = spread >= 35 ? 'Model Disagreement' : 'Consistent';
      verdict = spread >= 35 ? 'Inconclusive' : (active[0].pct >= 72 ? 'Likely AI-generated image' : active[0].pct <= 28 ? 'Likely authentic photograph' : 'Inconclusive');
      reason = spread >= 35 ? `Independent models diverged by ${spread} pts — scores are NOT averaged.` : `Active detectors agree within ${spread} pts.`;
    }
    return { entries, agreement, verdict, reason, calibrated: Boolean(backendRes?.calibrated), lastValidationDate: backendRes?.lastValidationDate || null };
  }

  global.MLPipeline = { MODELS, MODEL_AUDIT, PLANNED_MODELS, setOperatingMode, getOperatingMode, loadModel, runAiDetection, runDeepfakeDetection, checkBackendHealth, runBackendAiDetection, buildDetectorComparison, fuseEvidence };
})(window);
