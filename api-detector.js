/* =====================================================================
 * FORENSICS.AI — Authoritative API-Backed Detection Client
 * Calls local /api/health and /api/analyze/image (Sightengine primary
 * + optional Reality Defender secondary). NEVER contains API keys or
 * fabricates detection scores.
 * ===================================================================== */
(function (global) {
  'use strict';

  const THRESH_HIGH = 0.90;
  const THRESH_LOW = 0.50;

  async function checkHealth() {
    try {
      const r = await fetch('/api/health', { cache: 'no-store' });
      if (!r.ok) return { ok: false, error: `HTTP ${r.status}` };
      return await r.json();
    } catch (err) {
      return { ok: false, error: err?.message || 'Backend unreachable' };
    }
  }

  function bandLabel(score) {
    if (typeof score !== 'number' || Number.isNaN(score)) return { label: 'Unavailable', tier: 'slate' };
    if (score >= THRESH_HIGH) return { label: 'High-confidence finding', tier: 'red' };
    if (score >= THRESH_LOW) return { label: 'Uncertain — review needed', tier: 'amber' };
    return { label: 'Lower model suspicion', tier: 'green' };
  }

  async function analyzeImage(fileOrBlob, fileName, mimeType, signal) {
    const fd = new FormData();
    const safeFile = fileOrBlob instanceof File
      ? fileOrBlob
      : new File([fileOrBlob], fileName || 'image.jpg', { type: mimeType || fileOrBlob.type || 'image/jpeg' });
    fd.append('file', safeFile, safeFile.name);
    const r = await fetch('/api/analyze/image', { method: 'POST', body: fd, signal });
    const data = await r.json().catch(() => ({}));
    if (!r.ok && !data.providers) {
      return { ok: false, status: 'error', error: data.error || `HTTP ${r.status}`, providers: null, comparison: null };
    }
    return data;
  }

  global.ApiDetector = { THRESH_HIGH, THRESH_LOW, checkHealth, bandLabel, analyzeImage };
})(window);
