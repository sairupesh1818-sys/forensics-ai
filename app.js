/* =====================================================================
 * FORENSICS.AI — Main Controller (with Universal Object & Manipulation)
 * ===================================================================== */
(function () {
  'use strict';

  const E = window.ForensicsEngine;
  const U = window.UniversalManipulation;
  const ML = window.MLPipeline;
  const HS = window.HistoryStore;
  const CH = window.ForensicsCharts;

  const SAMPLES = {
    clean:       { src: 'samples/clean_portrait.jpg',       name: 'clean_portrait.jpg',       type: 'image/jpeg' },
    manipulated: { src: 'samples/manipulated_portrait.jpg', name: 'manipulated_portrait.jpg', type: 'image/jpeg' },
  };
  const PIPE_LABELS = ['Preprocess', 'Metadata', 'AI Detect', 'Deepfake', 'ELA', 'Noise/Edge', 'Universal', 'Fuse', 'Save'];

  const state = {
    route: 'lab', invId: null, fileName: null, fileInfo: null, rawBuffer: null, sha256: null,
    sourceEl: null, previewUrl: null, metadata: null, analysis: null, univ: null,
    aiRes: null, backendRes: null, aiCompare: null, dfRes: null, aiHeatCanvas: null, fused: null,
    refImg: null, refDiff: null,
    activeLayers: { heatmap: false, insertion: true, removal: true, painting: true, textGraphic: true, copymove: true, compositing: true, colorLight: true, retouch: true, aiAssisted: true, _selectedId: null },
    univOpacity: 0.85,
    view: 'combined', opacity: 0.85, zoom: 1, panX: 0, panY: 0, compare: false, selectedIdx: -1, abortCtrl: null,
  };

  const $ = id => document.getElementById(id);
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  let toastTimer = null;
  function toast(msg) { const el = $('toast'); el.textContent = msg; el.hidden = false; clearTimeout(toastTimer); toastTimer = setTimeout(() => { el.hidden = true; }, 2800); }
  const makeInvId = () => `INV-${new Date().toISOString().slice(0, 10).replace(/-/g, '')}-${Math.random().toString(36).slice(2, 6).toUpperCase()}`;
  const loadImg = url => new Promise((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = () => rej(new Error('Decode failed')); i.src = url; });

  function navigate(route) {
    state.route = route;
    document.querySelectorAll('.nav-btn').forEach(b => b.classList.toggle('is-active', b.dataset.route === route));
    document.querySelectorAll('.route-view').forEach(v => { v.hidden = v.id !== `view-${route}`; });
    if (route === 'dashboard') refreshDashboard();
    if (route === 'history') refreshHistory();
    if (route === 'reports') refreshReportsHub();
    if (route === 'about') renderAboutModels();
  }
  document.querySelectorAll('.nav-btn').forEach(b => b.addEventListener('click', () => navigate(b.dataset.route)));
  document.querySelectorAll('[data-goto]').forEach(b => b.addEventListener('click', () => navigate(b.dataset.goto)));

  function setPipeStage(i, text) {
    $('pipelineBar').hidden = false;
    $('pipeStageText').textContent = `${Math.min(9, i + 1)}/9 · ${text}`;
    $('pipePct').textContent = `${Math.round((i / 9) * 100)}%`;
    $('pipeFill').style.width = `${Math.round((i / 9) * 100)}%`;
    $('pipeSteps').innerHTML = PIPE_LABELS.map((l, k) => `<span class="pipe-chip ${k < i ? 'is-done' : k === i ? 'is-active' : ''}">${k + 1}. ${l}</span>`).join('');
  }
  function hidePipe() { $('pipelineBar').hidden = true; $('scanBeam').hidden = true; }

  function resetLab() {
    if (state.abortCtrl) { state.abortCtrl.abort(); state.abortCtrl = null; }
    if (state.previewUrl?.startsWith('blob:')) URL.revokeObjectURL(state.previewUrl);
    Object.assign(state, {
      invId: null, fileName: null, fileInfo: null, rawBuffer: null, sha256: null,
      sourceEl: null, previewUrl: null, metadata: null, analysis: null, univ: null,
      aiRes: null, backendRes: null, aiCompare: null, patchScanRes: null, sourceAttr: null, dfRes: null, aiHeatCanvas: null, fused: null, refImg: null, refDiff: null,
      selectedIdx: -1, zoom: 1, panX: 0, panY: 0,
    });
    state.activeLayers._selectedId = null;
    ['previewBox', 'hashMini', 'canvasViewport', 'compareGrid', 'zoomCard', 'univZoomBox', 'disagreeBox', 'btnCancel', 'btnClearRef'].forEach(id => { $(id).hidden = true; });
    $('labEmpty').hidden = false;
    $('univEmptyHint').hidden = false;
    $('univCanvas').hidden = true;
    $('chkRefDiff').checked = false; $('chkRefDiff').disabled = true;
    ['btnStart', 'btnTestEdit', 'btnRemove', 'btnMultiEditDemo', 'btnDeepPatchScan', 'refImageInput', 'btnPdf', 'btnJson', 'btnPng', 'repBtnPdf', 'repBtnJson', 'repBtnPng'].forEach(id => { $(id).disabled = true; });
    $('patchScanStatus').hidden = true;
    $('sourceAttrTable').innerHTML = '<div class="empty-inline">Analyze an image to inspect tool-attribution evidence across metadata, C2PA markers, and provider outputs.</div>';
    $('srcSummaryBadge').textContent = 'Unknown';
    ['sumAuth', 'sumAi', 'sumAiEdit', 'sumDf', 'sumTrad'].forEach(id => { $(id).textContent = 'Awaiting'; });
    $('sumSrc').textContent = 'Unknown'; $('sumLoc').textContent = '0 regions';
    $('univFindings').innerHTML = '<span class="pill pill--slate">Run analysis to screen all manipulation categories</span>';
    $('univRegionsList').innerHTML = '<div class="hint">Click any highlighted box to inspect coordinates, category, supporting signals, alternatives, and zoomed view.</div>';
    $('univRegCount').textContent = '0';
    $('univToolBox').textContent = 'Inspected strictly from EXIF/XMP/PNG metadata — never guessed from pixels alone.';
    $('stageInfo').textContent = '';
    $('regSummaryBadge').textContent = '0 regions';
    $('regionsList').innerHTML = '<div class="empty-inline">Run an analysis to populate suspicious regions and structured evidence explanations.</div>';
    $('structuredEvidence').innerHTML = '<span class="muted">No analysis yet.</span>';
    $('evGroupStrip').innerHTML = '';
    $('aiVerdictCat').textContent = 'Inconclusive';
    $('aiAgreementTxt').textContent = 'No detectors active';
    $('aiVerdictReason').textContent = 'Start the Python backend or opt-in load the legacy Browser ViT ONNX model to compare independent detectors.';
    $('aiDetectorCards').innerHTML = '<div class="empty-inline">Analyze an image to compare primary backend models (Smaug, SMOGY/SigLIP) against the optional browser ViT.</div>';
    CH.drawEmpty($('chDetectorCmp'), 'Run analysis to compare detectors');
    applyTransform(); clearAnalyticsCharts();
  }

  function clearAnalyticsCharts() {
    ['chElaHist', 'chNoiseHist', 'chBlockHist', 'chFreqBands', 'chAiPatches', 'chRegionCmp'].forEach(id => CH.drawEmpty($(id), 'Run analysis to generate chart'));
  }

  async function stageFile(file) {
    if (!file || !file.type.startsWith('image/')) { toast('Unsupported file. Upload JPG, JPEG, PNG, or WebP.'); return; }
    resetLab();
    try {
      const buf = await file.arrayBuffer(), url = URL.createObjectURL(file), img = await loadImg(url);
      state.fileName = file.name; state.fileInfo = { type: file.type, size: file.size };
      state.rawBuffer = buf; state.sourceEl = img; state.previewUrl = url;
      showStaged();
    } catch (err) { console.error(err); resetLab(); toast('Could not decode image.'); }
  }

  async function stageSample(key) {
    const s = SAMPLES[key]; if (!s) return; resetLab();
    try {
      const img = await loadImg(s.src); let buf = null;
      try { const r = await fetch(s.src); if (r.ok) buf = await r.arrayBuffer(); } catch (_) {}
      state.fileName = s.name; state.fileInfo = { type: s.type, size: buf ? buf.byteLength : 0 };
      state.rawBuffer = buf; state.sourceEl = img; state.previewUrl = s.src;
      showStaged(); await runPipeline();
    } catch (err) { console.error(err); toast('Could not load sample.'); }
  }

  function showStaged() {
    const w = state.sourceEl.naturalWidth || state.sourceEl.width, h = state.sourceEl.naturalHeight || state.sourceEl.height;
    $('previewImg').src = state.previewUrl; $('prevName').textContent = state.fileName;
    $('prevDims').textContent = `${w} × ${h} px`; $('prevSize').textContent = E.formatBytes(state.fileInfo?.size);
    $('previewBox').hidden = false; $('btnStart').disabled = false; $('btnRemove').disabled = false;
    $('labEmpty').hidden = true; $('canvasViewport').hidden = false;
    const c = $('mainCanvas'), sc = Math.min(1, 640 / Math.max(w, h));
    c.width = Math.max(64, Math.round(w * sc)); c.height = Math.max(64, Math.round(h * sc));
    c.getContext('2d').drawImage(state.sourceEl, 0, 0, c.width, c.height);
    $('stageInfo').textContent = `${w} × ${h} px`;
  }

  async function runPipeline() {
    if (!state.sourceEl) return;
    state.abortCtrl = new AbortController(); const sig = state.abortCtrl.signal;
    $('btnStart').disabled = true; $('btnCancel').hidden = false; $('scanBeam').hidden = false;
    try {
      state.invId = makeInvId();
      setPipeStage(0, 'Preprocessing & SHA-256 hash…');
      state.sha256 = await E.computeSha256(state.rawBuffer);
      if (sig.aborted) throw new Error('Cancelled');
      $('hashMini').hidden = false; $('prevHash').textContent = state.sha256;

      setPipeStage(1, 'Scanning EXIF/XMP/PNG metadata…');
      state.metadata = E.parseMetadata(state.rawBuffer, state.fileInfo);

      setPipeStage(4, 'Computing ELA, noise, edge, texture & localization…');
      const analysis = await E.analyzeForensics(state.sourceEl, { maxDim: 640 });
      if (sig.aborted) throw new Error('Cancelled');
      state.analysis = analysis;

      // Authoritative API-powered detection (Sightengine genai+deepfake + optional Reality Defender)
      // Legacy weak CIFAKE/capcheck ViT is intentionally DISABLED from final verdict pipeline.
      let apiRes = null;
      if (ML.getOperatingMode() !== 'offline' && window.ApiDetector) {
        const mb = $('mlBackendBadge');
        if (mb) { mb.className = 'pill pill--cyan'; mb.textContent = 'Analyzing…'; }
        setPipeStage(2, 'Analyzing via Sightengine / Reality Defender APIs…');
        const imgBlob = state.rawBuffer
          ? new Blob([state.rawBuffer], { type: state.fileInfo?.type || 'image/jpeg' })
          : await new Promise(res => analysis.origCanvas.toBlob(res, 'image/jpeg', 0.94));
        apiRes = await window.ApiDetector.analyzeImage(imgBlob, state.fileName, state.fileInfo?.type || 'image/jpeg', sig);
      } else {
        apiRes = { ok: false, status: 'offline', providers: { sightengine: { status: 'offline', error: 'Offline Local Only mode active' }, realityDefender: { status: 'offline', error: 'Offline Local Only mode active' } }, comparison: { state: 'Offline Local Only', detail: 'External API calls blocked.' }, finalAssessment: { category: 'API unavailable — offline mode', tier: 'inconclusive', explanation: 'Switch to API + Local mode to query Sightengine / Reality Defender.' } };
      }
      state.backendRes = apiRes;
      state.aiRes = { available: false, disabled: true };
      state.aiHeatCanvas = null;
      state.aiCompare = {
        verdict: apiRes?.finalAssessment?.category || 'API unavailable',
        agreement: apiRes?.comparison?.state || 'Insufficient evidence',
        reason: apiRes?.finalAssessment?.explanation || apiRes?.error || 'Configure .env credentials to enable API detection.',
        calibrated: false,
        apiRes,
      };
      if (sig.aborted) throw new Error('Cancelled');

      setPipeStage(3, 'Processing face & deepfake evidence…');
      state.dfRes = { applicable: analysis.faceResult.faces.length > 0, available: false, faces: [] };

      setPipeStage(6, 'Running Universal Object & Manipulation detector…');
      state.univ = U.analyzeUniversal(analysis, state.rawBuffer, null);

      setPipeStage(7, 'Comparing provider results & forensic checks…');
      state.fused = ML.fuseEvidence(analysis, state.metadata, { available: false }, state.dfRes);

      // Override Cards A & B with strictly authoritative API outputs (never weak CIFAKE!)
      const se = apiRes?.providers?.sightengine;
      const rd = apiRes?.providers?.realityDefender;
      const fa = apiRes?.finalAssessment || {};
      if (se?.status === 'ok') {
        const aiB = window.ApiDetector.bandLabel(se.aiGenerated);
        const dfB = window.ApiDetector.bandLabel(se.deepfake);
        state.fused.ai = {
          state: se.aiGenerated >= 0.90 ? 'Likely AI-generated' : (se.aiGenerated >= 0.50 ? 'Uncertain — review needed' : 'Lower model suspicion'),
          tier: aiB.tier === 'red' ? 'flagged' : (aiB.tier === 'amber' ? 'review' : 'clean'),
          likelihood: typeof se.aiGenerated === 'number' ? `${Math.round(se.aiGenerated * 100)}% AI` : '—',
          model: 'Sightengine (genai)',
          inferenceMs: `${se.elapsedMs || 0} ms`,
          interpretation: aiB.label + (Object.keys(se.generators || {}).length ? ` · Generators: ${Object.entries(se.generators).slice(0, 3).map(([k, v]) => `${k} ${Math.round(v * 100)}%`).join(', ')}` : '') + '. Not definitive proof of authenticity.',
          evidence: [{ title: 'Sightengine genai', observed: `${Math.round((se.aiGenerated || 0) * 100)}% AI`, where: 'Whole image', method: 'Sightengine API', why: 'Authoritative API detection', alt: 'Heavy editing/re-compression may shift scores' }],
        };
        state.fused.deepfake = {
          state: se.deepfake >= 0.90 ? 'Likely deepfake or manipulated media' : (se.deepfake >= 0.50 ? 'Uncertain — review needed' : 'Lower model suspicion'),
          tier: dfB.tier === 'red' ? 'flagged' : (dfB.tier === 'amber' ? 'review' : 'clean'),
          faceCount: analysis.faceResult.faces.length,
          likelihood: typeof se.deepfake === 'number' ? `${Math.round(se.deepfake * 100)}% DF` : '—',
          model: 'Sightengine (deepfake)',
          inferenceMs: `${se.elapsedMs || 0} ms`,
          interpretation: dfB.label + (se.faces?.length ? ` · ${se.faces.length} API face score(s)` : '') + '. Local face boxes shown separately.',
          evidence: [{ title: 'Sightengine deepfake', observed: `${Math.round((se.deepfake || 0) * 100)}% deepfake`, where: se.faces?.length ? 'Detected face(s)' : 'Whole image', method: 'Sightengine API', why: 'Authoritative API detection', alt: 'Severe blur/filters can cause uncertainty' }],
        };
      } else {
        const msg = se?.error || fa.explanation || apiRes?.error || 'Configure SIGHTENGINE_API_USER / SIGHTENGINE_API_SECRET in .env.';
        state.fused.ai = { state: se?.status === 'not_configured' ? 'API not configured' : 'API unavailable', tier: 'inconclusive', likelihood: '—', model: 'Sightengine (genai)', inferenceMs: '—', interpretation: msg, evidence: [{ title: 'Sightengine API', observed: se?.status || 'unavailable', where: 'Backend /api/analyze/image', method: 'REST API', why: 'Legacy weak CIFAKE classifier is disabled', alt: 'Add keys to .env and restart serve.js' }] };
        state.fused.deepfake = { state: se?.status === 'not_configured' ? 'API not configured' : 'API unavailable', tier: 'inconclusive', faceCount: analysis.faceResult.faces.length, likelihood: '—', model: 'Sightengine (deepfake)', inferenceMs: '—', interpretation: msg, evidence: [] };
      }
      if (apiRes?.comparison?.state === 'Both disagree') {
        state.fused.disagreement = `Inconclusive — providers disagree: Sightengine and Reality Defender returned conflicting findings. Scores are NOT averaged.`;
      }
      if (rd?.status === 'ok' && typeof rd.score === 'number') {
        state.fused.ai.evidence.push({ title: 'Reality Defender', observed: `${rd.verdict || 'Scored'} (${Math.round(rd.score * 100)}%)`, where: 'Whole image', method: 'Reality Defender REST API', why: 'Independent second opinion', alt: 'Provider thresholds differ; never averaged' });
      }

      setPipeStage(8, 'Saving local IndexedDB record…');
      await saveCurrentToHistory();

      renderAllLab();
      ['btnPdf', 'btnJson', 'btnPng', 'btnTestEdit', 'btnMultiEditDemo', 'btnDeepPatchScan', 'refImageInput', 'repBtnPdf', 'repBtnJson', 'repBtnPng'].forEach(id => { $(id).disabled = false; });
      toast(`Analysis ${state.invId} complete (${analysis.elapsedMs + state.univ.elapsedMs} ms)`);
    } catch (err) {
      if (err.message === 'Cancelled') toast('Analysis cancelled.'); else { console.error(err); toast('Analysis error.'); }
    } finally {
      hidePipe(); $('btnCancel').hidden = true; $('btnStart').disabled = !state.sourceEl; state.abortCtrl = null;
    }
  }

  async function saveCurrentToHistory() {
    if (!state.analysis || !state.fused) return;
    let thumb = null;
    if ($('chkSaveThumb').checked) {
      const tc = document.createElement('canvas'); tc.width = 96; tc.height = 96;
      tc.getContext('2d').drawImage(state.analysis.origCanvas, 0, 0, 96, 96);
      thumb = tc.toDataURL('image/jpeg', 0.72);
    }
    try {
      await HS.save({
        id: state.invId, timestamp: new Date().toISOString(), fileName: state.fileName,
        dimensions: `${state.analysis.srcW}×${state.analysis.srcH}`, sha256: state.sha256,
        aiState: state.fused.ai.state, dfState: state.fused.deepfake.state, manipState: state.fused.manip.state,
        aiCompareVerdict: state.aiCompare?.verdict || 'Inconclusive',
        agreement: state.aiCompare?.agreement || 'No detectors active',
        regionCount: state.analysis.regions.length,
        univRegionCount: state.univ?.regions?.length || 0,
        regionsCoords: state.analysis.regions.slice(0, 8).map(r => `${r.id} (${r.zone}) X:${r.origX},Y:${r.origY} ${r.origW}×${r.origH}px`),
        univRegionsCoords: (state.univ?.regions || []).slice(0, 8).map(r => `${r.id} (${r.categoryLabel}) X:${r.origX},Y:${r.origY} ${r.origW}×${r.origH}px`),
        universalFindings: state.univ?.findings?.map(f => f.label) || [],
        categories: state.analysis.regions.map(r => r.dominantSignal),
        models: state.aiCompare?.entries?.map(e => `${e.label}: ${typeof e.pct === 'number' ? `${e.pct}%` : e.status}`) || [],
        thumbnail: thumb,
      });
    } catch (_) {}
  }

  function renderAllLab() {
    renderMainCanvas(); renderResultCards(); renderAiComparison(); renderSourceAttribution(); renderSummaryStrip(); renderUniversalSection(); renderRegions(); renderStructuredEvidence(); renderLabCharts();
  }

  function renderSourceAttribution() {
    const se = state.backendRes?.providers?.sightengine || null;
    const attr = U.buildSourceAttribution(state.univ?.toolScan, se, state.analysis);
    state.sourceAttr = attr;
    $('srcSummaryBadge').textContent = attr.summary;
    const statusTier = st => st === 'Verified provenance' ? 'pill--green' : st === 'Metadata-indicated' ? 'pill--amber' : st === 'Possible association' ? 'pill--cyan' : 'pill--slate';
    $('sourceAttrTable').innerHTML = `<table class="ev-table"><thead><tr><th>Tool / Platform</th><th>Type</th><th>Evidence Source</th><th>Strength</th><th>Attribution Status</th><th>Notes</th></tr></thead><tbody>` +
      attr.rows.map(r => `<tr><td><strong>${esc(r.name)}</strong></td><td>${esc(r.type)}</td><td>${esc(r.source)}</td><td>${esc(r.strength)}</td><td><span class="pill ${statusTier(r.status)}">${esc(r.status)}</span></td><td class="muted">${esc(r.note)}</td></tr>`).join('') + `</tbody></table>`;
  }

  function renderSummaryStrip() {
    const se = state.backendRes?.providers?.sightengine;
    const seOk = se?.status === 'ok';
    const aiHigh = seOk && typeof se.aiGenerated === 'number' && se.aiGenerated >= 0.90;
    const dfHigh = seOk && typeof se.deepfake === 'number' && se.deepfake >= 0.90;
    const manipHigh = state.fused?.manip?.tier === 'flagged' || (state.univ?.regions?.length || 0) >= 3;
    const patchHits = state.patchScanRes?.filter(p => p.probFake >= 0.90).length || 0;
    const aiEditFlag = patchHits >= 1 && patchHits < (state.patchScanRes?.length || 0);
    const flags = [aiHigh, dfHigh, manipHigh, aiEditFlag].filter(Boolean).length;
    let overall = 'Inconclusive';
    if (!seOk && !manipHigh) overall = 'Inconclusive (API off)';
    else if (flags >= 2) overall = 'Multiple manipulation types';
    else if (dfHigh) overall = 'Likely deepfake';
    else if (aiEditFlag) overall = 'Likely AI-edited';
    else if (aiHigh) overall = 'Likely AI-generated';
    else if (manipHigh) overall = 'Likely traditionally manipulated';
    else if (seOk && se.aiGenerated < 0.50 && se.deepfake < 0.50) overall = 'Likely authentic / low signal';

    $('sumAuth').textContent = overall;
    $('sumAi').textContent = seOk ? `${Math.round(se.aiGenerated * 100)}% (${se.aiGenerated >= 0.9 ? 'High' : se.aiGenerated >= 0.5 ? 'Review' : 'Low'})` : 'Unavailable';
    $('sumAiEdit').textContent = state.patchScanRes ? `${patchHits}/${state.patchScanRes.length} patches ≥90%` : (state.univ?.regions?.some(r => r.category === 'aiAssisted') ? 'Heuristic cue' : 'Run patch scan');
    $('sumDf').textContent = seOk ? `${Math.round(se.deepfake * 100)}% (${se.deepfake >= 0.9 ? 'High' : se.deepfake >= 0.5 ? 'Review' : 'Low'})` : 'Unavailable';
    $('sumTrad').textContent = state.fused?.manip?.state || '—';
    $('sumSrc').textContent = state.sourceAttr?.summary || 'Unknown';
    $('sumLoc').textContent = `${state.analysis?.regions?.length || 0} R · ${state.univ?.regions?.length || 0} M`;
  }

  function fmtStatus(st) {
    if (st === 'ok') return 'Analysis completed';
    if (st === 'connected') return 'Connected';
    if (st === 'configured') return 'Configured (not yet verified)';
    if (st === 'not_configured') return 'API not configured';
    if (st === 'auth_error') return 'Authentication failed';
    if (st === 'rate_limited') return 'Rate limited';
    if (st === 'timeout') return 'Provider unavailable (timeout)';
    return 'Provider unavailable';
  }

  function renderAiComparison() {
    const api = state.backendRes;
    if (!api) return;
    const se = api.providers?.sightengine || { status: 'unavailable' };
    const rd = api.providers?.realityDefender || { status: 'not_configured' };
    $('aiVerdictCat').textContent = api.finalAssessment?.category || 'Provider unavailable';
    $('aiAgreementTxt').textContent = api.comparison?.state || 'Insufficient evidence';
    $('aiCalTxt').textContent = '<0.50 low · 0.50–0.89 review · ≥0.90 high';
    $('aiVerdictReason').textContent = api.finalAssessment?.explanation || api.error || '';
    if (api.localizationNote) $('apiLocNote').textContent = api.localizationNote;

    const badge = $('mlBackendBadge'), sbSe = $('sbSe'), sbRd = $('sbRd');
    if (sbSe) { sbSe.textContent = se.status === 'ok' ? 'Connected' : fmtStatus(se.status); sbSe.className = se.status === 'ok' ? 'is-ready' : ''; }
    if (sbRd) { sbRd.textContent = rd.status === 'ok' ? 'Connected' : fmtStatus(rd.status); sbRd.className = rd.status === 'ok' ? 'is-ready' : ''; }
    if (badge) {
      if (se.status === 'ok') { badge.className = 'pill pill--green'; badge.textContent = 'Analysis completed (Sightengine)'; }
      else if (se.status === 'auth_error') { badge.className = 'pill pill--red'; badge.textContent = 'Authentication failed'; }
      else if (se.status === 'not_configured') { badge.className = 'pill pill--amber'; badge.textContent = 'API not configured'; }
      else { badge.className = 'pill pill--amber'; badge.textContent = 'Provider unavailable'; }
    }

    const seGenStr = se.generators && Object.keys(se.generators).length
      ? Object.entries(se.generators).slice(0, 4).map(([k, v]) => `${k}: ${Math.round(v * 100)}%`).join(' · ')
      : '';
    const seAiPct = typeof se.aiGenerated === 'number' ? Math.round(se.aiGenerated * 100) : null;
    const seDfPct = typeof se.deepfake === 'number' ? Math.round(se.deepfake * 100) : null;
    const rdPct = typeof rd.score === 'number' ? Math.round(rd.score * 100) : null;

    $('aiDetectorCards').innerHTML = `
      <div class="det-tile">
        <div class="det-tile__head"><h4>Sightengine · GenAI Detection</h4><span class="badge">${se.status === 'ok' && seAiPct !== null ? `${seAiPct}%` : esc(fmtStatus(se.status))}</span></div>
        <div class="det-tile__meta">POST api.sightengine.com/1.0/check.json (model: genai)</div>
        ${se.status === 'ok' ? `
          <div class="hint">Raw score: <strong>${se.aiGenerated !== null ? se.aiGenerated.toFixed(4) : '—'}</strong> · ${esc(window.ApiDetector.bandLabel(se.aiGenerated).label)}</div>
          ${seGenStr ? `<div class="hint">Generators: ${esc(seGenStr)}</div>` : ''}
          <div class="hint">${se.elapsedMs || 0} ms · Request: ${esc(se.requestId || '—')}</div>
        ` : `<div class="hint" style="color:#fbbf24">${esc(se.error || fmtStatus(se.status))}</div>`}
      </div>
      <div class="det-tile">
        <div class="det-tile__head"><h4>Sightengine · Deepfake Detection</h4><span class="badge">${se.status === 'ok' && seDfPct !== null ? `${seDfPct}%` : esc(fmtStatus(se.status))}</span></div>
        <div class="det-tile__meta">POST api.sightengine.com/1.0/check.json (model: deepfake)</div>
        ${se.status === 'ok' ? `
          <div class="hint">Raw score: <strong>${se.deepfake !== null ? se.deepfake.toFixed(4) : '—'}</strong> · ${esc(window.ApiDetector.bandLabel(se.deepfake).label)}</div>
          ${se.faces?.length ? `<div class="hint">Faces: ${se.faces.map(f => `${f.id} ${typeof f.deepfake === 'number' ? `${Math.round(f.deepfake * 100)}%` : '—'}`).join(', ')}</div>` : '<div class="hint">No separate per-face box array returned by API.</div>'}
          <div class="hint">${se.elapsedMs || 0} ms · Request: ${esc(se.requestId || '—')}</div>
        ` : `<div class="hint" style="color:#fbbf24">${esc(se.error || fmtStatus(se.status))}</div>`}
      </div>
      <div class="det-tile">
        <div class="det-tile__head"><h4>Reality Defender · Secondary Verification (Optional)</h4><span class="badge">${rd.status === 'ok' ? (rdPct !== null ? `${rdPct}% · ${esc(rd.verdict || '')}` : esc(rd.verdict || 'ok')) : esc(fmtStatus(rd.status))}</span></div>
        <div class="det-tile__meta">api.prd.realitydefender.xyz (presigned REST)</div>
        ${rd.status === 'ok' ? `
          <div class="hint">Assessment: <strong>${esc(rd.verdict || '—')}</strong> · ${esc(window.ApiDetector.bandLabel(rd.score).label)}</div>
          <div class="hint">${rd.elapsedMs || 0} ms · Request: ${esc(rd.requestId || '—')}</div>
        ` : `<div class="hint" style="color:#94a3b8">${esc(rd.error || 'Optional second opinion')}</div>`}
      </div>`;

    const labels = [], vals = [], cols = [];
    if (seAiPct !== null) { labels.push('SE GenAI'); vals.push(seAiPct); cols.push('#ec4899'); }
    if (seDfPct !== null) { labels.push('SE Deepfake'); vals.push(seDfPct); cols.push('#f97316'); }
    if (rdPct !== null) { labels.push('Reality Def.'); vals.push(rdPct); cols.push('#38bdf8'); }
    if (vals.length) CH.barChart($('chDetectorCmp'), labels, vals, { maxVal: 100, colors: cols, showValues: true, valueSuffix: '%' });
    else CH.drawEmpty($('chDetectorCmp'), 'No live API scores returned');
  }

  function drawOverlayOnto(canvas, viewMode) {
    const a = state.analysis; canvas.width = a.w; canvas.height = a.h;
    const ctx = canvas.getContext('2d'), alpha = state.opacity;
    if (viewMode === 'original') { ctx.drawImage(a.origCanvas, 0, 0); return; }
    if (viewMode === 'ela') { ctx.drawImage(a.elaCanvas, 0, 0); return; }
    if (viewMode === 'noise') { ctx.drawImage(a.noiseCanvas, 0, 0); return; }
    if (viewMode === 'mask') { ctx.drawImage(a.maskCanvas, 0, 0); drawRegionBoxes(ctx, a.regions, state.selectedIdx); return; }
    ctx.drawImage(a.origCanvas, 0, 0);
    if (viewMode === 'ai') { if (state.aiHeatCanvas) { ctx.save(); ctx.globalAlpha = alpha; ctx.drawImage(state.aiHeatCanvas, 0, 0); ctx.restore(); } else drawNotice(ctx, a.w, a.h, 'Load AI-Image ViT for spatial AI patch heatmap'); return; }
    if (viewMode === 'deepfake') { drawFaceBoxes(ctx, a.faceResult.faces, state.dfRes); if (!a.faceResult.faces.length) drawNotice(ctx, a.w, a.h, 'No face detected — deepfake check N/A'); return; }
    ctx.save(); ctx.globalAlpha = alpha; ctx.drawImage(a.manipHeatCanvas, 0, 0);
    if (state.aiHeatCanvas) { ctx.globalAlpha = alpha * 0.45; ctx.drawImage(state.aiHeatCanvas, 0, 0); }
    ctx.restore(); drawFaceBoxes(ctx, a.faceResult.faces, state.dfRes); drawRegionBoxes(ctx, a.regions, state.selectedIdx);
  }
  function drawNotice(ctx, w, h, m) { ctx.save(); ctx.fillStyle = 'rgba(8,11,20,0.82)'; ctx.fillRect(16, h - 42, w - 32, 30); ctx.fillStyle = '#e2e8f0'; ctx.font = '600 11px "Segoe UI",sans-serif'; ctx.textAlign = 'center'; ctx.fillText(m, w / 2, h - 23); ctx.restore(); }
  function drawFaceBoxes(ctx, faces, dfRes) {
    faces.forEach(f => {
      const fr = dfRes?.faces?.find(x => x.faceId === f.id), col = fr && fr.probFake >= 0.65 ? '#ef4444' : '#38bdf8';
      ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 1.8; ctx.setLineDash([6, 4]); ctx.strokeRect(f.x, f.y, f.w, f.h);
      const lbl = fr ? `${f.id} · ${fr.pct}% DF` : `${f.id} · Face`; ctx.font = 'bold 10px "Segoe UI",sans-serif';
      ctx.fillStyle = col; ctx.fillRect(f.x, Math.max(0, f.y - 16), ctx.measureText(lbl).width + 10, 15);
      ctx.fillStyle = '#07090f'; ctx.fillText(lbl, f.x + 5, Math.max(11, f.y - 5)); ctx.restore();
    });
  }
  function drawRegionBoxes(ctx, regions, selIdx) {
    regions.forEach((r, i) => {
      const sel = i === selIdx, col = r.intensity === 'High' ? '#ef4444' : r.intensity === 'Medium' ? '#f97316' : '#facc15';
      ctx.save(); ctx.strokeStyle = sel ? '#fff' : col; ctx.lineWidth = sel ? 2.6 : 1.7; ctx.strokeRect(r.x, r.y, r.w, r.h);
      ctx.font = 'bold 10px "Segoe UI",sans-serif'; ctx.fillStyle = sel ? '#fff' : col; ctx.fillRect(r.x, Math.max(0, r.y - 16), ctx.measureText(r.id).width + 10, 15);
      ctx.fillStyle = sel || r.intensity === 'Low' ? '#09090b' : '#fff'; ctx.fillText(r.id, r.x + 5, Math.max(11, r.y - 5)); ctx.restore();
    });
  }
  function renderMainCanvas() {
    if (!state.analysis) return;
    $('stageInfo').textContent = `${state.analysis.srcW}×${state.analysis.srcH}px · ${state.analysis.elapsedMs} ms`;
    if (state.compare) { $('canvasViewport').hidden = true; $('compareGrid').hidden = false; drawOverlayOnto($('cmpLeft'), 'original'); drawOverlayOnto($('cmpRight'), state.view === 'original' ? 'combined' : state.view); }
    else { $('compareGrid').hidden = true; $('canvasViewport').hidden = false; drawOverlayOnto($('mainCanvas'), state.view); }
  }
  function renderResultCards() {
    const { ai, deepfake, manip, disagreement } = state.fused;
    const db = $('disagreeBox'); if (disagreement) { db.textContent = disagreement; db.hidden = false; } else db.hidden = true;
    const fill = (cid, pfx, obj, sc, ft) => { $(cid).className = `res-card res-card--${obj.tier}`; $(`${pfx}State`).textContent = obj.state; $(`${pfx}Score`).textContent = sc; $(`${pfx}Interp`).textContent = obj.interpretation; $(`${pfx}Meta`).textContent = ft; };
    fill('cardAi', 'rAi', ai, ai.likelihood, `Model: ${ai.model} · ${ai.inferenceMs}`);
    fill('cardDf', 'rDf', deepfake, deepfake.faceCount ? (deepfake.likelihood !== '—' ? deepfake.likelihood : `${deepfake.faceCount} face(s)`) : '0 faces', `Model: ${deepfake.model}`);
    fill('cardMan', 'rMan', manip, `${manip.regionCount} region(s)`, `Suspicious area: ${manip.areaPct}% · Spatial Forensic Fusion`);
  }

  // ★ Render Universal Object & Manipulation Analysis Section ★
  function renderUniversalSection() {
    if (!state.univ || !state.analysis) return;
    $('univEmptyHint').hidden = true;
    $('univCanvas').hidden = false;

    // Multi-label findings chips
    $('univFindings').innerHTML = state.univ.findings.map(f => `<span class="pill pill--${f.tier}">${esc(f.label)}</span>`).join('');

    // Editing tool provenance (metadata ONLY!)
    const ts = state.univ.toolScan;
    $('univToolBox').innerHTML = ts.tools.length || ts.tags?.length
      ? `${ts.tools.length ? `<strong style="color:#fbbf24">Metadata reports: ${esc(ts.tools.join(', '))}</strong><br>` : ''}${ts.provenance.length ? esc(ts.provenance.join(' · ')) + '<br>' : ''}${ts.tags?.length ? esc(ts.tags.join(' · ')) : 'Header tag found.'}`
      : 'No editing software tag found in EXIF/XMP/PNG/C2PA headers (head + tail scan). Software is never guessed from pixels alone.';

    renderUniversalCanvas();
    renderUniversalRegions();
  }

  function renderUniversalCanvas() {
    if (!state.analysis || !state.univ) return;
    const c = $('univCanvas');
    if ($('chkRefDiff').checked && state.refDiff) {
      c.width = state.refDiff.diffCanvas.width; c.height = state.refDiff.diffCanvas.height;
      c.getContext('2d').drawImage(state.refDiff.diffCanvas, 0, 0);
      return;
    }
    U.renderUniversalOverlay(c, state.analysis.origCanvas, state.univ, state.activeLayers, state.analysis.manipHeatCanvas, state.univOpacity);
  }

  function renderUniversalRegions() {
    const regs = state.univ.regions;
    $('univRegCount').textContent = String(regs.length);
    const list = $('univRegionsList');
    if (!regs.length) {
      list.innerHTML = '<div class="hint">No multi-category editing clusters crossed detection thresholds.</div>';
      return;
    }
    list.innerHTML = regs.map(r => `
      <div class="reg-card${state.activeLayers._selectedId === r.id ? ' is-selected' : ''}" data-mid="${r.id}">
        <div class="reg-card__head"><strong style="color:${r.color}">${r.id} · ${esc(U.CATEGORIES[r.category].short)}</strong><span class="badge">${r.confidence}%</span></div>
        <p>${esc(r.categoryLabel)}</p>
        <code>X:${r.origX}, Y:${r.origY} · ${r.origW}×${r.origH}px</code>
      </div>`).join('');
    list.querySelectorAll('.reg-card').forEach(el => el.addEventListener('click', () => openUnivZoom(el.dataset.mid)));
  }

  function openUnivZoom(mid) {
    const r = state.univ?.regions?.find(x => x.id === mid);
    if (!r || !state.analysis) return;
    state.activeLayers._selectedId = mid;
    const pad = 32, sx = Math.max(0, r.x - pad), sy = Math.max(0, r.y - pad - 18);
    const sw = Math.min(state.analysis.w - sx, r.w + pad * 2), sh = Math.min(state.analysis.h - sy, r.h + pad * 2 + 18);
    $('uzTitle').textContent = `${r.id} — ${r.categoryLabel}`;
    $('uzCoords').textContent = `X:${r.origX}, Y:${r.origY} · ${r.origW}×${r.origH}px`;
    $('uzCat').textContent = `${r.categoryLabel} (${r.confidence}% heuristic indicator)`;
    $('uzInd').textContent = r.indicators.join(' · ');
    $('uzAlt').textContent = r.alternatives;
    const zo = $('uzOrig'); zo.getContext('2d').clearRect(0, 0, zo.width, zo.height);
    zo.getContext('2d').drawImage(state.analysis.origCanvas, sx, sy, sw, sh, 0, 0, zo.width, zo.height);
    const tmp = document.createElement('canvas'); U.renderUniversalOverlay(tmp, state.analysis.origCanvas, state.univ, state.activeLayers, state.analysis.manipHeatCanvas, state.univOpacity);
    const za = $('uzAnno'); za.getContext('2d').clearRect(0, 0, za.width, za.height);
    za.getContext('2d').drawImage(tmp, sx, sy, sw, sh, 0, 0, za.width, za.height);
    $('univZoomBox').hidden = false;
    renderUniversalCanvas(); renderUniversalRegions();
  }

  function renderRegions() {
    const regs = state.analysis.regions; $('regSummaryBadge').textContent = `${regs.length} region(s)`;
    const box = $('regionsList');
    if (!regs.length) { box.innerHTML = '<div class="empty-inline">No concentrated suspicious regions crossed the localization threshold.</div>'; return; }
    box.innerHTML = regs.map((r, i) => `
      <div class="reg-card${state.selectedIdx === i ? ' is-selected' : ''}" data-i="${i}">
        <div class="reg-card__head"><strong>${r.id} — ${esc(r.zone)}</strong><span class="tier tier--${r.intensity}">${r.intensity}</span></div>
        <p>${esc(r.anomalyType)}.</p><code>X:${r.origX}, Y:${r.origY} · ${r.origW}×${r.origH}px · ${Math.round(r.peakIntensity * 100)}%</code>
      </div>`).join('');
    box.querySelectorAll('.reg-card').forEach(el => el.addEventListener('click', () => selectRegion(Number(el.dataset.i))));
  }

  function selectRegion(idx) {
    const a = state.analysis; if (!a || idx < 0 || idx >= a.regions.length) return;
    state.selectedIdx = idx; const r = a.regions[idx], pad = 22;
    const sx = Math.max(0, r.x - pad), sy = Math.max(0, r.y - pad), sw = Math.min(a.w - sx, r.w + pad * 2), sh = Math.min(a.h - sy, r.h + pad * 2);
    $('ziTitle').textContent = `${r.id} — ${r.zone}`; $('ziCoords').textContent = `X:${r.origX}, Y:${r.origY} · ${r.origW}×${r.origH}px`;
    $('ziInt').textContent = `${r.intensity} (${Math.round(r.peakIntensity * 100)}%)`; $('ziType').textContent = r.anomalyType; $('ziExp').textContent = r.explanation;
    const zo = $('ziOrig'); zo.getContext('2d').clearRect(0, 0, zo.width, zo.height); zo.getContext('2d').drawImage(a.origCanvas, sx, sy, sw, sh, 0, 0, zo.width, zo.height);
    const tmp = document.createElement('canvas'); drawOverlayOnto(tmp, 'combined');
    const za = $('ziAnno'); za.getContext('2d').clearRect(0, 0, za.width, za.height); za.getContext('2d').drawImage(tmp, sx, sy, sw, sh, 0, 0, za.width, za.height);
    $('zoomCard').hidden = false; renderMainCanvas(); renderRegions(); renderRegionCmp(r);
  }

  function renderStructuredEvidence() {
    const metaRows = state.metadata.findings.map(f => ({ cat: 'Direct Metadata', title: f.key, observed: f.value, where: 'File header', method: 'Binary scan', why: 'Provenance', alt: 'Missing or editable' }));
    const mlRows = [
      ...state.fused.ai.evidence.map(e => ({ cat: 'ML / AI Prediction', ...e })),
      ...state.fused.deepfake.evidence.map(e => ({ cat: 'ML / Deepfake', ...e })),
    ];
    const foreRows = state.fused.manip.evidence.map(e => ({ cat: 'Traditional Forensic', ...e }));
    const univRows = (state.univ?.regions || []).slice(0, 8).map(r => ({ cat: r.evidenceType || 'Universal Edit', title: r.categoryLabel, observed: `${r.id} (${r.confidence}%)`, where: `X:${r.origX}, Y:${r.origY} · ${r.origW}×${r.origH}px`, method: 'Category detector', why: r.indicators[0] || 'Pixel cue', alt: r.alternatives }));
    const geoRow = state.univ?.anisotropicRatio != null
      ? [{ cat: 'Traditional Forensic', title: 'Directional Resampling Ratio (H/V)', observed: `${state.univ.anisotropicRatio.toFixed(2)}×${state.univ.anisotropicFlag ? ' (elevated asymmetry)' : ''}`, where: 'Full frame', method: 'Directional gradient ratio', why: 'Screens stretching/warping/anisotropic resize', alt: 'Scenes rich in vertical buildings or horizontal horizons naturally skew H/V ratio' }]
      : [];
    $('evGroupStrip').innerHTML = [
      `<span class="pill pill--amber">Direct Metadata: ${metaRows.length}</span>`,
      `<span class="pill pill--pink">ML Predictions: ${mlRows.length}</span>`,
      `<span class="pill pill--cyan">Traditional Forensics: ${foreRows.length + geoRow.length}</span>`,
      `<span class="pill pill--orange">Universal Edits: ${univRows.length}</span>`,
    ].join('');
    const rows = [...metaRows, ...mlRows, ...foreRows, ...geoRow, ...univRows];
    $('structuredEvidence').innerHTML = `<table class="ev-table"><thead><tr><th>Evidence Class</th><th>Evidence</th><th>Observed</th><th>Where</th><th>Method</th><th>Alternative</th></tr></thead><tbody>` +
      rows.map(r => `<tr><td>${esc(r.cat)}</td><td><strong>${esc(r.title)}</strong></td><td>${esc(r.observed)}</td><td>${esc(r.where)}</td><td>${esc(r.method)}</td><td class="muted">${esc(r.alt)}</td></tr>`).join('') + `</tbody></table>`;
  }

  function renderLabCharts() {
    const a = state.analysis;
    CH.barChart($('chElaHist'), ['1','2','3','4','5','6','7','8','9','10'], a.histograms.ela, { colors: '#ec4899' });
    CH.barChart($('chNoiseHist'), ['1','2','3','4','5','6','7','8','9','10'], a.histograms.noise, { colors: '#38bdf8' });
    CH.barChart($('chBlockHist'), ['.1','.2','.3','.4','.5','.6','.7','.8','.9','1'], a.histograms.blocks, { colors: '#f97316' });
    CH.barChart($('chFreqBands'), a.indicators.freqBands.map(b => b.label), a.indicators.freqBands.map(b => b.value), { colors: ['#a78bfa','#818cf8','#38bdf8'], showValues: true, valueSuffix: '%' });
    if (state.aiRes?.patches?.length) CH.barChart($('chAiPatches'), state.aiRes.patches.map(p => p.id), state.aiRes.patches.map(p => p.pct), { maxVal: 100, colors: '#ec4899', showValues: true, valueSuffix: '%' });
    else CH.drawEmpty($('chAiPatches'), 'Load AI-Image ViT for patch scores');
    if (a.regions.length) renderRegionCmp(a.regions[0]); else CH.drawEmpty($('chRegionCmp'), 'No suspicious regions flagged');
  }
  function renderRegionCmp(r) { CH.barChart($('chRegionCmp'), r.signals.map(s => s.name.split(' ')[0]), r.signals.map(s => s.z), { colors: ['#ef4444','#f97316','#facc15','#38bdf8'], showValues: true }); }

  function applyTransform() { $('panLayer').style.transform = `translate(${state.panX}px, ${state.panY}px) scale(${state.zoom})`; $('zoomReadout').textContent = `${Math.round(state.zoom * 100)}%`; }
  $('btnZoomIn').addEventListener('click', () => { state.zoom = Math.min(4, state.zoom + 0.25); applyTransform(); });
  $('btnZoomOut').addEventListener('click', () => { state.zoom = Math.max(0.5, state.zoom - 0.25); applyTransform(); });
  $('btnZoomReset').addEventListener('click', () => { state.zoom = 1; state.panX = 0; state.panY = 0; applyTransform(); });
  $('btnFullscreen').addEventListener('click', () => { if (document.fullscreenElement) document.exitFullscreen(); else $('stageContainer').requestFullscreen?.(); });

  async function refreshDashboard() {
    let all = []; try { all = await HS.getAll(); } catch (_) {}
    const flt = $('dashDateFilter').value, now = Date.now();
    const list = flt === 'all' ? all : all.filter(r => (now - new Date(r.timestamp).getTime()) <= Number(flt) * 86400000);
    const aiD = list.filter(r => /Likely AI|Likely detected/i.test(r.aiState)).length;
    const authD = list.filter(r => r.manipState === 'No strong evidence detected' && !/Likely/i.test(r.aiState) && r.dfState !== 'Likely detected').length;
    const dfD = list.filter(r => r.dfState === 'Likely detected').length;
    const mD = list.filter(r => r.manipState === 'Likely detected').length;
    const partD = list.filter(r => /partial|Mixed|AI-assisted/i.test(`${r.aiState} ${r.aiCompareVerdict || ''}`) || (r.regionCount > 0 && r.regionCount <= 5 && r.manipState === 'Likely detected')).length;
    const inc = list.filter(r => r.manipState === 'Inconclusive').length;
    $('kpiTotal').textContent = list.length; $('kpiAuth').textContent = authD; $('kpiAi').textContent = aiD; $('kpiDf').textContent = dfD; $('kpiMan').textContent = mD; $('kpiPart').textContent = partD; $('kpiInc').textContent = inc; $('kpiRegs').textContent = list.reduce((a, r) => a + (r.regionCount || 0), 0);
    $('dashEmpty').hidden = list.length > 0; $('dashCharts').hidden = !list.length; $('dashRecentCard').hidden = !list.length;
    if (!list.length) return;
    CH.donutChart($('chDashAi'), [{ label: 'Likely AI', value: aiD, color: '#ec4899' }, { label: 'Camera', value: list.filter(r => r.aiState === 'No strong evidence detected').length, color: '#22c55e' }, { label: 'Unavail./Inc.', value: list.length - aiD - list.filter(r => r.aiState === 'No strong evidence detected').length, color: '#64748b' }]);
    CH.donutChart($('chDashDf'), [{ label: 'Likely DF', value: dfD, color: '#f97316' }, { label: 'No Strong', value: list.filter(r => r.dfState === 'No strong evidence detected').length, color: '#22c55e' }, { label: 'N/A / Unavail.', value: list.length - dfD - list.filter(r => r.dfState === 'No strong evidence detected').length, color: '#64748b' }]);
    CH.donutChart($('chDashMan'), [{ label: 'Likely Manip.', value: mD, color: '#ef4444' }, { label: 'No Strong', value: list.filter(r => r.manipState === 'No strong evidence detected').length, color: '#22c55e' }, { label: 'Inconclusive', value: inc, color: '#94a3b8' }]);
    const agCons = list.filter(r => /Consistent/i.test(r.agreement || '')).length;
    const agDis = list.filter(r => /Disagreement|Divergence/i.test(r.agreement || '')).length;
    CH.donutChart($('chDashAgree'), [{ label: 'Consistent', value: agCons, color: '#22c55e' }, { label: 'Disagreement', value: agDis, color: '#f59e0b' }, { label: 'Single / Offline', value: Math.max(0, list.length - agCons - agDis), color: '#64748b' }]);
    const byDay = {}; list.forEach(r => { const d = r.timestamp.slice(5, 10); byDay[d] = (byDay[d] || 0) + 1; }); const days = Object.keys(byDay).sort();
    CH.lineChart($('chDashAct'), days, days.map(d => byDay[d]), { color: '#818cf8' });
    const cats = {}; list.forEach(r => (r.categories || []).forEach(c => { const sh = c.replace(' (ELA)','').replace(' residual','').replace(' boundary','').replace(' variance',''); cats[sh] = (cats[sh] || 0) + 1; }));
    const ck = Object.keys(cats); CH.barChart($('chDashCat'), ck, ck.map(k => cats[k]), { colors: ['#ef4444','#f97316','#facc15','#38bdf8'] });
    $('dashModelTable').innerHTML = [['AI-Image ViT (ONNX)', ML.MODELS.aiImage.pipe ? 'Loaded' : 'Available'], ['Deepfake ViT (ONNX)', ML.MODELS.deepfake.pipe ? 'Loaded' : 'Available'], ['Universal Manipulation Engine', 'Active'], ['EfficientNet-B3 / Xception / U-Net', 'Planned']].map(([k, v]) => `<div class="kv-row"><span>${esc(k)}</span><strong>${esc(v)}</strong></div>`).join('');
    $('dashRecentList').innerHTML = list.slice(0, 5).map(r => `<div class="hist-item"><div><div class="hist-title">${esc(r.fileName)}</div><div class="hist-sub">${r.id} · ${r.dimensions} · ${r.regionCount} region(s)</div></div><span class="badge">${esc(r.manipState)}</span></div>`).join('');
  }
  $('dashDateFilter').addEventListener('change', refreshDashboard);

  async function refreshHistory() {
    let list = []; try { list = await HS.getAll(); } catch (_) {}
    const q = $('histSearch').value.trim().toLowerCase(), flt = $('histFilter').value, srt = $('histSort').value;
    list = list.filter(r => (!q || `${r.id} ${r.fileName} ${r.sha256}`.toLowerCase().includes(q)) && (flt === 'all' || (flt === 'ai' && /Likely/i.test(r.aiState)) || (flt === 'deepfake' && r.dfState === 'Likely detected') || (flt === 'manip' && r.manipState === 'Likely detected') || (flt === 'inconclusive' && r.manipState === 'Inconclusive')));
    if (srt === 'oldest') list.reverse(); if (srt === 'regions') list.sort((a, b) => (b.regionCount || 0) - (a.regionCount || 0));
    const box = $('historyContainer');
    if (!list.length) { box.innerHTML = '<div class="card empty-box"><h3>No matching investigations</h3><p>Saved analyses appear here.</p></div>'; return; }
    box.innerHTML = list.map(r => `<div class="hist-item"><div class="hist-item__left">${r.thumbnail ? `<img class="hist-thumb" src="${r.thumbnail}" alt="thumb"/>` : ''}<div><div class="hist-title">${esc(r.fileName)}</div><div class="hist-sub">${r.id} · ${new Date(r.timestamp).toLocaleString()} · ${r.regionCount} region(s)</div></div></div><div class="hist-badges"><span class="badge">AI: ${esc(r.aiState)}</span><span class="badge">Manip: ${esc(r.manipState)}</span><button class="btn btn--xs btn--primary" data-hopen="${r.id}" type="button">Open</button><button class="btn btn--xs btn--ghost" data-hjson="${r.id}" type="button">JSON</button><button class="btn btn--xs btn--ghost btn--danger" data-hdel="${r.id}" type="button">Delete</button></div></div>`).join('');
    box.querySelectorAll('[data-hopen]').forEach(b => b.addEventListener('click', async () => {
      const rec = await HS.getById(b.dataset.hopen); if (!rec) return;
      $('hdTitle').textContent = `${rec.fileName} (${rec.id})`;
      $('hdSub').textContent = `${new Date(rec.timestamp).toLocaleString()} · ${rec.dimensions || '—'}`;
      const kv = (k, v) => `<div class="kv-row"><span>${esc(k)}</span><strong>${esc(v)}</strong></div>`;
      $('hdBody').innerHTML = [
        kv('SHA-256 Hash', rec.sha256 || '—'),
        kv('AI Detection', rec.aiState || '—'),
        kv('Multi-Model Verdict', `${rec.aiCompareVerdict || 'Inconclusive'} (${rec.agreement || '—'})`),
        kv('Deepfake Detection', rec.dfState || '—'),
        kv('Manipulation Detection', rec.manipState || '—'),
        kv('Universal Findings', (rec.universalFindings || []).join('; ') || 'None recorded'),
        kv('Region Coordinates', (rec.regionsCoords || []).join(' | ') || 'None recorded'),
        kv('Universal Regions', (rec.univRegionsCoords || []).join(' | ') || 'None recorded'),
        kv('Models Summary', (rec.models || []).join(' · ') || '—'),
      ].join('');
      $('histDetailCard').hidden = false;
    }));
    box.querySelectorAll('[data-hjson]').forEach(b => b.addEventListener('click', async () => { const rec = await HS.getById(b.dataset.hjson); if (rec) download(URL.createObjectURL(new Blob([JSON.stringify(rec, null, 2)], { type: 'application/json' })), `${rec.id}.json`); }));
    box.querySelectorAll('[data-hdel]').forEach(b => b.addEventListener('click', async () => { await HS.remove(b.dataset.hdel); refreshHistory(); toast('Deleted.'); }));
  }
  $('btnCloseHistDetail').addEventListener('click', () => { $('histDetailCard').hidden = true; });
  ['histSearch', 'histFilter', 'histSort'].forEach(id => $(id).addEventListener('input', refreshHistory));
  $('btnClearHistory').addEventListener('click', async () => { if (!confirm('Clear all history?')) return; await HS.clearAll(); refreshHistory(); toast('History cleared.'); });

  async function refreshReportsHub() {
    $('repActiveSummary').textContent = state.analysis ? `Active: ${state.invId} · ${state.fileName} (${state.analysis.srcW}×${state.analysis.srcH}px)` : 'No active analysis in the current session.';
    let list = []; try { list = await HS.getAll(); } catch (_) {}
    $('repHistoryList').innerHTML = list.length ? list.map(r => `<div class="hist-item"><div><strong>${esc(r.fileName)}</strong><div class="hist-sub">${r.id}</div></div><button class="btn btn--xs btn--ghost" data-rjson="${r.id}" type="button">JSON</button></div>`).join('') : '<div class="empty-inline">No saved investigations yet.</div>';
    $('repHistoryList').querySelectorAll('[data-rjson]').forEach(b => b.addEventListener('click', async () => { const rec = await HS.getById(b.dataset.rjson); if (rec) download(URL.createObjectURL(new Blob([JSON.stringify(rec, null, 2)], { type: 'application/json' })), `${rec.id}.json`); }));
  }

  function renderAboutModels() {
    const kv = (k, v) => `<div class="kv-row"><span>${esc(k)}</span><strong>${esc(v)}</strong></div>`;
    $('aboutActiveModels').innerHTML = [
      kv('Spatial Forensic Fusion', 'Active (ELA, Noise, Edge, Texture, Freq)'),
      kv('Universal Editing Detector', 'Active (Insertion/Removal/Paint/Copy-Move/Composite)'),
      kv('Face Detection', 'Native FaceDetector API / YCbCr Fallback'),
      kv('AI-Image ViT ONNX', ML.MODELS.aiImage.pipe ? `Loaded (${ML.MODELS.aiImage.device}/${ML.MODELS.aiImage.dtype})` : 'Optional — click Load in Lab'),
      kv('Deepfake ViT ONNX', ML.MODELS.deepfake.pipe ? `Loaded (${ML.MODELS.deepfake.device}/${ML.MODELS.deepfake.dtype})` : 'Optional — click Load in Lab'),
    ].join('');
    $('aboutPlannedModels').innerHTML = ML.PLANNED_MODELS.map(p => kv(p.name, p.status)).join('');
    $('aboutAuditTable').innerHTML = `<table class="ev-table"><thead><tr><th>Model</th><th>Repo ID</th><th>Architecture</th><th>License</th><th>Runtime</th><th>Role</th><th>Validation / Notes</th></tr></thead><tbody>` +
      ML.MODEL_AUDIT.map(m => `<tr><td><strong>${esc(m.name)}</strong></td><td class="mono">${esc(m.id)}</td><td>${esc(m.arch)}</td><td>${esc(m.license)}</td><td>${esc(m.runtime)}</td><td>${esc(m.role)}</td><td class="muted">${esc(m.validated)}</td></tr>`).join('') + `</tbody></table>`;
  }

  function exportPdf() {
    if (!state.analysis || !state.fused) return;
    $('prInvId').textContent = state.invId; $('prMeta').textContent = `${state.fileName} · ${state.analysis.srcW}×${state.analysis.srcH}px · ${new Date().toLocaleString()}`;
    $('prAi').textContent = `${state.fused.ai.state} (${state.fused.ai.likelihood})`; $('prAiExp').textContent = state.fused.ai.interpretation;
    $('prDf').textContent = `${state.fused.deepfake.state} (${state.fused.deepfake.likelihood})`; $('prDfExp').textContent = state.fused.deepfake.interpretation;
    $('prMan').textContent = `${state.fused.manip.state} (${state.fused.manip.regionCount} region(s))`; $('prManExp').textContent = state.fused.manip.interpretation;
    const rd = m => { const c = document.createElement('canvas'); drawOverlayOnto(c, m); return c.toDataURL('image/jpeg', 0.88); };
    $('prImgOrig').src = rd('original'); $('prImgComb').src = rd('combined'); $('prImgEla').src = rd('ela'); $('prImgNoise').src = rd('noise'); $('prImgDf').src = rd('deepfake');
    const uc = document.createElement('canvas'); U.renderUniversalOverlay(uc, state.analysis.origCanvas, state.univ, state.activeLayers, state.analysis.manipHeatCanvas, state.univOpacity);
    $('prImgUniv').src = uc.toDataURL('image/jpeg', 0.88);
    $('prRegions').innerHTML = [
      ...state.analysis.regions.map(r => `<div><strong>${r.id} (${esc(r.zone)}):</strong> ${esc(r.anomalyType)} · X:${r.origX}, Y:${r.origY} (${r.origW}×${r.origH}px)</div>`),
      ...(state.univ?.regions || []).map(r => `<div><strong>${r.id} (${esc(r.categoryLabel)}):</strong> ${r.confidence}% · X:${r.origX}, Y:${r.origY} (${r.origW}×${r.origH}px) — <em>${esc(r.indicators[0] || '')}</em></div>`),
    ].join('') || '<div>No suspicious regions detected.</div>';
    $('prDetails').innerHTML = [
      `<div><strong>Analysis Timestamp:</strong> ${esc(new Date().toISOString())}</div>`,
      `<div><strong>Image Dimensions:</strong> ${state.analysis.srcW}×${state.analysis.srcH}px</div>`,
      `<div><strong>Universal Findings:</strong> ${esc((state.univ?.findings || []).map(f => f.label).join('; '))}</div>`,
      `<div><strong>Editing Tools (metadata only):</strong> ${esc(state.univ?.toolScan?.tools?.join(', ') || 'None detected in headers')}</div>`,
      ...(state.univ?.toolScan?.tags || []).map(t => `<div><strong>Header Tag:</strong> ${esc(t)}</div>`),
      ...state.metadata.findings.map(f => `<div><strong>${esc(f.key)}:</strong> ${esc(f.value)}</div>`),
    ].join('');
    $('prHash').textContent = state.sha256; window.print();
  }

  function exportJson() {
    if (!state.analysis || !state.fused) return;
    const payload = { id: state.invId, timestamp: new Date().toISOString(), file: { name: state.fileName, ...state.fileInfo, width: state.analysis.srcW, height: state.analysis.srcH }, sha256: state.sha256, assessments: state.fused, aiDetectorComparison: state.aiCompare, backendMultiModel: state.backendRes, patchScan: state.patchScanRes || null, sourceAttribution: state.sourceAttr || null, universalManipulation: { findings: state.univ?.findings, editingToolsMetadata: state.univ?.toolScan, regionsOriginalCoords: state.univ?.regions?.map(r => ({ id: r.id, category: r.category, label: r.categoryLabel, confidence: r.confidence, evidenceType: r.evidenceType, x: r.origX, y: r.origY, w: r.origW, h: r.origH, indicators: r.indicators, alternatives: r.alternatives })) }, regionsOriginalCoords: state.analysis.regions.map(r => ({ id: r.id, zone: r.zone, intensity: r.intensity, x: r.origX, y: r.origY, w: r.origW, h: r.origH, anomalyType: r.anomalyType })), indicators: state.analysis.indicators, metadata: state.metadata.findings };
    download(URL.createObjectURL(new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' })), `${state.invId}.json`);
  }

  function exportPng() {
    if (!state.analysis || !state.sourceEl) return;
    const { srcW, srcH } = state.analysis;
    const out = document.createElement('canvas'); out.width = srcW; out.height = srcH;
    const ctx = out.getContext('2d'); ctx.drawImage(state.sourceEl, 0, 0, srcW, srcH);
    ctx.save(); ctx.globalAlpha = state.opacity; ctx.drawImage(state.analysis.manipHeatCanvas, 0, 0, srcW, srcH); ctx.restore();
    const lw = Math.max(2, Math.round(srcW * 0.003)), fs = Math.max(11, Math.round(srcW * 0.016));
    ctx.font = `bold ${fs}px "Segoe UI", sans-serif`;
    const placed = [], ov = (a, b) => a.x < b.x + b.w + 3 && a.x + a.w + 3 > b.x && a.y < b.y + b.h + 2 && a.y + a.h + 2 > b.y;
    const drawTagged = (x, y, w, h, col, tag, darkText = false) => {
      ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.strokeRect(x, y, w, h);
      const tw = ctx.measureText(tag).width + 10, th = fs + 7;
      const lx = Math.max(2, Math.min(srcW - tw - 2, x));
      let ly = y - th - 2 >= 2 ? y - th - 2 : Math.min(srcH - th - 2, y + h + 3);
      for (let g = 0; g < 8 && placed.some(p => ov({ x: lx, y: ly, w: tw, h: th }, p)); g++) ly = ly - (th + 3) >= 2 ? ly - (th + 3) : Math.min(srcH - th - 2, ly + th + 3);
      placed.push({ x: lx, y: ly, w: tw, h: th });
      ctx.fillStyle = col; ctx.fillRect(lx, ly, tw, th);
      ctx.fillStyle = darkText ? '#09090b' : '#ffffff'; ctx.fillText(tag, lx + 5, ly + fs + 1);
    };
    state.analysis.regions.forEach(r => drawTagged(r.origX, r.origY, r.origW, r.origH, r.intensity === 'High' ? '#ef4444' : r.intensity === 'Medium' ? '#f97316' : '#facc15', `${r.id} · ${r.zone}`, r.intensity === 'Low'));
    (state.univ?.regions || []).forEach(r => { if (state.activeLayers[r.category]) drawTagged(r.origX, r.origY, r.origW, r.origH, r.color, `${r.id} · ${U.CATEGORIES[r.category].short}`, r.category === 'painting' || r.category === 'colorLight'); });
    download(out.toDataURL('image/png'), `${state.invId}_annotated.png`); toast('Annotated PNG exported at original resolution.');
  }
  function download(url, name) { const a = document.createElement('a'); a.href = url; a.download = name; document.body.appendChild(a); a.click(); a.remove(); if (url.startsWith('blob:')) setTimeout(() => URL.revokeObjectURL(url), 1000); }

  // Event wiring
  const dz = $('dropzone'), fi = $('fileInput');
  dz.addEventListener('click', () => fi.click());
  dz.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fi.click(); } });
  fi.addEventListener('change', e => { if (e.target.files?.[0]) stageFile(e.target.files[0]); fi.value = ''; });
  ['dragenter', 'dragover'].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.add('is-dragover'); }));
  ['dragleave', 'drop'].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.remove('is-dragover'); }));
  dz.addEventListener('drop', e => { if (e.dataTransfer?.files?.[0]) stageFile(e.dataTransfer.files[0]); });

  document.querySelectorAll('[data-sample]').forEach(b => b.addEventListener('click', () => stageSample(b.dataset.sample)));
  $('btnStart').addEventListener('click', runPipeline);
  $('btnCancel').addEventListener('click', () => state.abortCtrl?.abort());
  $('btnRemove').addEventListener('click', resetLab);
  $('btnTestEdit').addEventListener('click', async () => {
    if (!state.analysis) return;
    const ed = E.injectTestEdit(state.analysis.origCanvas), blob = await new Promise(res => ed.toBlob(res, 'image/jpeg', 0.92));
    state.rawBuffer = blob ? await blob.arrayBuffer() : null; state.fileName = `test_edited_${state.fileName}`;
    state.fileInfo = { type: 'image/jpeg', size: state.rawBuffer?.byteLength || 0 }; state.sourceEl = ed;
    state.previewUrl = ed.toDataURL('image/jpeg', 0.85); $('previewImg').src = state.previewUrl; $('prevName').textContent = state.fileName;
    await runPipeline();
  });

  // ★ Multi-Edit Universal Test Demo (MS Paint stroke + text badge + smoothed patch)
  $('btnMultiEditDemo').addEventListener('click', async () => {
    if (!state.analysis) return;
    const ed = U.injectMultiEditDemo(state.analysis.origCanvas);
    const blob = await new Promise(res => ed.toBlob(res, 'image/jpeg', 0.92));
    state.rawBuffer = blob ? await blob.arrayBuffer() : null; state.fileName = `multi_edit_${state.fileName}`;
    state.fileInfo = { type: 'image/jpeg', size: state.rawBuffer?.byteLength || 0 }; state.sourceEl = ed;
    state.previewUrl = ed.toDataURL('image/jpeg', 0.85); $('previewImg').src = state.previewUrl; $('prevName').textContent = state.fileName;
    await runPipeline();
    toast('Multi-edit demo injected (paint stroke + text tag + smoothed cheek patch)!');
  });

  // ★ Optional Genuine Reference Image Compare
  $('refImageInput').addEventListener('change', async e => {
    const f = e.target.files?.[0]; if (!f || !state.analysis) return;
    try {
      const url = URL.createObjectURL(f), img = await loadImg(url); URL.revokeObjectURL(url);
      state.refImg = img; state.refDiff = U.computeReferenceDiff(state.analysis.origCanvas, img);
      $('chkRefDiff').disabled = false; $('chkRefDiff').checked = true; $('btnClearRef').hidden = false;
      renderUniversalCanvas(); toast(`Reference diff: ${state.refDiff.changedPct}% pixels changed.`);
    } catch (_) { toast('Could not load reference image.'); }
    e.target.value = '';
  });
  $('btnClearRef').addEventListener('click', () => { state.refImg = null; state.refDiff = null; $('chkRefDiff').checked = false; $('chkRefDiff').disabled = true; $('btnClearRef').hidden = true; renderUniversalCanvas(); });
  $('chkRefDiff').addEventListener('change', renderUniversalCanvas);

  // ★ Independent Overlay Toggle Checkboxes & Opacity Slider
  document.querySelectorAll('[data-layer]').forEach(chk => chk.addEventListener('change', () => { state.activeLayers[chk.dataset.layer] = chk.checked; renderUniversalCanvas(); }));
  $('univOpacity').addEventListener('input', e => { state.univOpacity = Number(e.target.value) / 100; renderUniversalCanvas(); });
  $('univCanvas').addEventListener('click', e => {
    if (!state.univ?.regions?.length || $('chkRefDiff').checked) return;
    const rect = $('univCanvas').getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * state.univ.w, y = ((e.clientY - rect.top) / rect.height) * state.univ.h;
    const hit = state.univ.regions.find(r => state.activeLayers[r.category] && x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h);
    if (hit) openUnivZoom(hit.id);
  });
  $('btnCloseUnivZoom').addEventListener('click', () => { state.activeLayers._selectedId = null; $('univZoomBox').hidden = true; renderUniversalCanvas(); renderUniversalRegions(); });

  $('opOnline').addEventListener('click', () => { ML.setOperatingMode('online-setup'); $('opOnline').classList.add('is-active'); $('opOffline').classList.remove('is-active'); $('modePill').className = 'pill pill--green'; $('modePill').innerHTML = '<i class="dot"></i> API + Local'; $('opHint').textContent = 'Original image is sent securely via local backend only when Sightengine / Reality Defender keys are configured.'; });
  $('opOffline').addEventListener('click', () => { ML.setOperatingMode('offline'); $('opOffline').classList.add('is-active'); $('opOnline').classList.remove('is-active'); $('modePill').className = 'pill pill--amber'; $('modePill').innerHTML = '<i class="dot"></i> Offline Local Only'; $('opHint').textContent = 'External API calls blocked. Local traditional & universal forensics keep working offline.'; });

  async function loadMod(key, btn, st, pg, bar, txt) {
    btn.disabled = true; pg.hidden = false;
    try { const m = await ML.loadModel(key, ({ pct, text }) => { bar.style.width = `${pct}%`; txt.textContent = `${text} (${pct}%)`; }); st.textContent = `Ready (${m.device}/${m.dtype})`; st.classList.add('is-ready'); btn.textContent = 'Loaded'; toast(`${m.name} ready.`); }
    catch (err) { btn.disabled = false; st.textContent = 'Unavailable'; txt.textContent = err.message; toast(err.message); }
  }
  $('btnLoadAi').addEventListener('click', () => loadMod('aiImage', $('btnLoadAi'), $('stAi'), $('pgAi'), $('pgAiBar'), $('pgAiTxt')));
  $('btnLoadDf').addEventListener('click', () => loadMod('deepfake', $('btnLoadDf'), $('stDf'), $('pgDf'), $('pgDfBar'), $('pgDfTxt')));

  document.querySelectorAll('.tab').forEach(t => t.addEventListener('click', () => { state.view = t.dataset.view; document.querySelectorAll('.tab').forEach(x => x.classList.toggle('is-active', x === t)); renderMainCanvas(); }));
  $('opacitySlider').addEventListener('input', e => { state.opacity = Number(e.target.value) / 100; renderMainCanvas(); });
  $('chkCompare').addEventListener('change', e => { state.compare = e.target.checked; renderMainCanvas(); });
  $('mainCanvas').addEventListener('click', e => {
    if (!state.analysis?.regions?.length) return;
    const rect = $('mainCanvas').getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * state.analysis.w, y = ((e.clientY - rect.top) / rect.height) * state.analysis.h;
    const idx = state.analysis.regions.findIndex(r => x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h);
    if (idx >= 0) selectRegion(idx);
  });
  $('btnCloseZoom').addEventListener('click', () => { state.selectedIdx = -1; $('zoomCard').hidden = true; renderMainCanvas(); renderRegions(); });

  // ★ Explicit Deep Patch Scan (5 overlapping crops → real Sightengine genai calls only when clicked!)
  $('btnDeepPatchScan').addEventListener('click', async () => {
    if (!state.analysis) return;
    if (ML.getOperatingMode() === 'offline') { toast('Switch to API + Local mode for Sightengine patch scan.'); return; }
    const btn = $('btnDeepPatchScan'), st = $('patchScanStatus');
    btn.disabled = true; btn.textContent = 'Scanning 5 patches…';
    st.hidden = false; st.textContent = 'Sending 5 overlapping crops to Sightengine (model: genai)…';
    const c = state.analysis.origCanvas, pw = Math.round(c.width * 0.62), ph = Math.round(c.height * 0.62);
    const coords = [
      ['P1 (TL)', 0, 0], ['P2 (TR)', c.width - pw, 0],
      ['P3 (BL)', 0, c.height - ph], ['P4 (BR)', c.width - pw, c.height - ph],
      ['P5 (Center)', Math.round((c.width - pw) / 2), Math.round((c.height - ph) / 2)],
    ];
    const tmp = document.createElement('canvas'); tmp.width = pw; tmp.height = ph;
    const tctx = tmp.getContext('2d');
    const results = [];
    for (let i = 0; i < coords.length; i++) {
      const [id, x, y] = coords[i];
      st.textContent = `Scanning patch ${i + 1}/5 (${id}) via Sightengine genai…`;
      tctx.clearRect(0, 0, pw, ph); tctx.drawImage(c, x, y, pw, ph, 0, 0, pw, ph);
      const blob = await new Promise(res => tmp.toBlob(res, 'image/jpeg', 0.92));
      const fd = new FormData(); fd.append('file', blob, `${id}.jpg`);
      try {
        const r = await fetch('/api/analyze/patch', { method: 'POST', body: fd });
        const d = await r.json().catch(() => ({}));
        if (r.ok && typeof d.aiGenerated === 'number') {
          results.push({ id: `P${i + 1}`, x, y, w: pw, h: ph, probFake: d.aiGenerated, pct: Math.round(d.aiGenerated * 100), requestId: d.requestId });
        }
      } catch (_) {}
    }
    btn.disabled = false; btn.textContent = 'Run Deep Patch Scan (5 crops)';
    if (!results.length) { st.textContent = 'Deep patch scan returned no scores (check .env credentials or quota).'; return; }
    state.patchScanRes = results;
    state.aiHeatCanvas = E.buildAiPatchHeatmap(c.width, c.height, results);
    CH.barChart($('chAiPatches'), results.map(p => p.id), results.map(p => p.pct), { maxVal: 100, colors: '#ec4899', showValues: true, valueSuffix: '%' });
    const spread = Math.max(...results.map(p => p.pct)) - Math.min(...results.map(p => p.pct));
    st.textContent = `Deep Patch Scan done (${results.map(p => `${p.id}: ${p.pct}%`).join(' · ')}) · Spread: ${spread} pts${spread >= 35 ? ' — possible partial AI editing!' : ''}. View heatmap under the "AI Detection" tab.`;
    renderSummaryStrip(); renderMainCanvas();
    toast('Sightengine 5-patch AI heatmap ready under AI Detection tab.');
  });

  ['btnPdf', 'repBtnPdf'].forEach(id => $(id).addEventListener('click', exportPdf));
  ['btnJson', 'repBtnJson'].forEach(id => $(id).addEventListener('click', exportJson));
  ['btnPng', 'repBtnPng'].forEach(id => $(id).addEventListener('click', exportPng));

  clearAnalyticsCharts(); renderAboutModels();
  CH.drawEmpty($('chDetectorCmp'), 'Run analysis to query detection APIs');
  if (window.ApiDetector) {
    window.ApiDetector.checkHealth().then(h => {
      const b = $('mlBackendBadge'), sbSe = $('sbSe'), sbRd = $('sbRd');
      const seSt = h?.providers?.sightengine?.lastStatus || (h?.providers?.sightengine?.configured ? 'configured' : 'not_configured');
      const rdSt = h?.providers?.realityDefender?.lastStatus || (h?.providers?.realityDefender?.configured ? 'configured' : 'not_configured');
      if (sbSe) { sbSe.textContent = fmtStatus(seSt); sbSe.className = seSt === 'connected' ? 'is-ready' : ''; }
      if (sbRd) { sbRd.textContent = fmtStatus(rdSt); sbRd.className = rdSt === 'connected' ? 'is-ready' : ''; }
      if (!b) return;
      if (seSt === 'connected') { b.className = 'pill pill--green'; b.textContent = 'Connected (Sightengine)'; }
      else if (seSt === 'auth_error') { b.className = 'pill pill--red'; b.textContent = 'Authentication failed'; }
      else if (seSt === 'configured') { b.className = 'pill pill--cyan'; b.textContent = 'Sightengine Configured'; }
      else { b.className = 'pill pill--amber'; b.textContent = 'API not configured'; }
    });
  }
})();
