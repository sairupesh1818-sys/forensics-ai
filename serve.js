import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.dirname(fileURLToPath(import.meta.url));

// Load local .env safely (zero external dependency; never overwrites real env vars; never prints secret values)
(function loadDotEnv() {
  const envPath = path.join(ROOT, '.env');
  if (!fs.existsSync(envPath)) return;
  try {
    const lines = fs.readFileSync(envPath, 'utf8').split(/\r?\n/);
    for (const raw of lines) {
      const line = raw.trim();
      if (!line || line.startsWith('#')) continue;
      const eq = line.indexOf('=');
      if (eq <= 0) continue;
      const k = line.slice(0, eq).trim();
      let v = line.slice(eq + 1).trim();
      if ((v.startsWith('"') && v.endsWith('"')) || (v.startsWith("'") && v.endsWith("'"))) v = v.slice(1, -1);
      if (k && !(k in process.env)) process.env[k] = v;
    }
  } catch { /* ignore unreadable .env */ }
})();

const PORT = Number(process.env.PORT) || 4173;
const MAX_IMG_BYTES = 12 * 1024 * 1024;
const THRESH_HIGH = 0.90;
const THRESH_LOW = 0.50;

// Tracks real observed provider state (never pretends Connected until a real request succeeds)
const providerState = {
  sightengine: {
    lastStatus: (process.env.SIGHTENGINE_API_USER && process.env.SIGHTENGINE_API_SECRET) ? 'configured' : 'not_configured',
    lastCheckedAt: null,
  },
  realityDefender: {
    lastStatus: process.env.REALITY_DEFENDER_API_KEY ? 'configured' : 'not_configured',
    lastCheckedAt: null,
  },
};

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.png': 'image/png',
  '.webp': 'image/webp',
  '.svg': 'image/svg+xml',
};

function sendJson(res, status, payload) {
  res.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' });
  res.end(JSON.stringify(payload));
}

function readBuffer(req, maxBytes) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    req.on('data', c => {
      size += c.length;
      if (size > maxBytes) { reject(new Error(`Payload exceeds ${Math.round(maxBytes / (1024 * 1024))} MB safety cap.`)); req.destroy(); return; }
      chunks.push(c);
    });
    req.on('end', () => resolve(Buffer.concat(chunks)));
    req.on('error', reject);
  });
}

// Parse uploaded file from multipart/form-data purely in memory (never written to disk)
function parseMultipartFile(bodyBuf, contentType) {
  const bMatch = contentType.match(/boundary=(?:"([^"]+)"|([^;\s]+))/i);
  if (!bMatch) return null;
  const boundary = Buffer.from(`--${bMatch[1] || bMatch[2]}`);
  let idx = bodyBuf.indexOf(boundary);
  while (idx !== -1) {
    const start = idx + boundary.length;
    if (bodyBuf[start] === 0x2d && bodyBuf[start + 1] === 0x2d) break;
    const next = bodyBuf.indexOf(boundary, start + 2);
    if (next === -1) break;
    const part = bodyBuf.subarray(start + 2, next - 2);
    const hdrEnd = part.indexOf(Buffer.from('\r\n\r\n'));
    if (hdrEnd > 0) {
      const hdr = part.subarray(0, hdrEnd).toString('utf8');
      if (/filename=/i.test(hdr)) {
        const fnM = hdr.match(/filename="([^"]+)"/i);
        const ctM = hdr.match(/Content-Type:\s*([^\r\n;]+)/i);
        return {
          fileName: fnM ? path.basename(fnM[1]) : 'upload.jpg',
          mimeType: ctM ? ctM[1].trim().toLowerCase() : 'application/octet-stream',
          data: part.subarray(hdrEnd + 4),
        };
      }
    }
    idx = next;
  }
  return null;
}

function sniffImageMime(buf) {
  if (buf.length >= 3 && buf[0] === 0xFF && buf[1] === 0xD8 && buf[2] === 0xFF) return 'image/jpeg';
  if (buf.length >= 8 && buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4E && buf[3] === 0x47) return 'image/png';
  if (buf.length >= 12 && buf.subarray(0, 4).toString('ascii') === 'RIFF' && buf.subarray(8, 12).toString('ascii') === 'WEBP') return 'image/webp';
  return null;
}

function bandOf(score) {
  if (typeof score !== 'number' || Number.isNaN(score)) return 'unavailable';
  if (score >= THRESH_HIGH) return 'high';
  if (score >= THRESH_LOW) return 'uncertain';
  return 'low';
}

// ---------- PRIMARY PROVIDER: SIGHTENGINE (POST /1.0/check.json, models=genai,deepfake) ----------
async function callSightengine(fileBuf, fileName, mimeType) {
  const user = process.env.SIGHTENGINE_API_USER || '';
  const secret = process.env.SIGHTENGINE_API_SECRET || '';
  if (!user || !secret) {
    providerState.sightengine = { lastStatus: 'not_configured', lastCheckedAt: new Date().toISOString() };
    return {
      provider: 'Sightengine',
      models: ['genai', 'deepfake'],
      status: 'not_configured',
      error: 'API not configured. Set SIGHTENGINE_API_USER and SIGHTENGINE_API_SECRET in .env and restart serve.js.',
      aiGenerated: null,
      deepfake: null,
      generators: {},
      faces: [],
    };
  }
  const t0 = Date.now();
  try {
    const fd = new FormData();
    fd.append('media', new Blob([fileBuf], { type: mimeType }), fileName);
    fd.append('models', 'genai,deepfake');
    fd.append('api_user', user);
    fd.append('api_secret', secret);

    const r = await fetch('https://api.sightengine.com/1.0/check.json', {
      method: 'POST',
      body: fd,
      signal: AbortSignal.timeout(25000),
    });
    const data = await r.json().catch(() => ({}));
    if (!r.ok || data.status === 'failure') {
      const errType = String(data?.error?.type || '').toLowerCase();
      const errMsg = data?.error?.message || `Sightengine returned HTTP ${r.status}.`;
      const isAuth = r.status === 401 || r.status === 403 || errType.includes('credential') || errType.includes('auth');
      const isRate = r.status === 429 || errType.includes('usage') || errType.includes('limit');
      const st = isAuth ? 'auth_error' : (isRate ? 'rate_limited' : 'unavailable');
      providerState.sightengine = { lastStatus: st, lastCheckedAt: new Date().toISOString() };
      return {
        provider: 'Sightengine',
        models: ['genai', 'deepfake'],
        status: st,
        httpStatus: r.status,
        error: errMsg,
        elapsedMs: Date.now() - t0,
        aiGenerated: null, deepfake: null, generators: {}, faces: [],
      };
    }

    // Verified official Sightengine response schema:
    //   { status: "success", request: { id, timestamp, operations }, type: { ai_generated, deepfake }, media: { id, uri } }
    const typeObj = data.type || {};
    const aiGen = typeof typeObj.ai_generated === 'number' ? typeObj.ai_generated : null;
    const df = typeof typeObj.deepfake === 'number' ? typeObj.deepfake : null;
    const generators = {};
    for (const [k, v] of Object.entries(typeObj)) {
      if (k !== 'ai_generated' && k !== 'deepfake' && typeof v === 'number') generators[k] = v;
    }
    const faces = Array.isArray(data.faces) ? data.faces.map((f, i) => ({
      id: `SE-F${i + 1}`,
      box: f.box || null,
      deepfake: typeof f.deepfake === 'number' ? f.deepfake : null,
    })) : [];

    providerState.sightengine = { lastStatus: 'connected', lastCheckedAt: new Date().toISOString() };
    return {
      provider: 'Sightengine',
      models: ['genai', 'deepfake'],
      status: 'ok',
      requestId: data?.request?.id || null,
      mediaId: data?.media?.id || null,
      operations: data?.request?.operations ?? null,
      elapsedMs: Date.now() - t0,
      aiGenerated: aiGen,
      aiBand: bandOf(aiGen),
      deepfake: df,
      deepfakeBand: bandOf(df),
      generators,
      faces,
      localizationProvided: faces.some(f => f.box),
    };
  } catch (err) {
    const st = err?.name === 'TimeoutError' ? 'timeout' : 'unavailable';
    providerState.sightengine = { lastStatus: st, lastCheckedAt: new Date().toISOString() };
    return {
      provider: 'Sightengine',
      models: ['genai', 'deepfake'],
      status: st,
      error: `Sightengine unavailable: ${err?.message || 'Network error'}`,
      elapsedMs: Date.now() - t0,
      aiGenerated: null, deepfake: null, generators: {}, faces: [],
    };
  }
}

// ---------- OPTIONAL SECONDARY PROVIDER: REALITY DEFENDER ----------
async function callRealityDefender(fileBuf, fileName, mimeType) {
  const apiKey = process.env.REALITY_DEFENDER_API_KEY || '';
  if (!apiKey) {
    providerState.realityDefender = { lastStatus: 'not_configured', lastCheckedAt: new Date().toISOString() };
    return {
      provider: 'Reality Defender',
      status: 'not_configured',
      error: 'Optional: set REALITY_DEFENDER_API_KEY in .env to enable secondary verification.',
      score: null, verdict: null, models: {}, heatmaps: {},
    };
  }
  const t0 = Date.now();
  try {
    const pre = await fetch('https://api.prd.realitydefender.xyz/api/files/aws-presigned', {
      method: 'POST',
      headers: { 'X-API-KEY': apiKey, 'Content-Type': 'application/json' },
      body: JSON.stringify({ fileName }),
      signal: AbortSignal.timeout(15000),
    });
    const preData = await pre.json().catch(() => ({}));
    const signedUrl = preData?.response?.signedUrl;
    const requestId = preData?.requestId || preData?.response?.requestId;
    if (!pre.ok || !signedUrl || !requestId) {
      const st = (pre.status === 401 || pre.status === 403) ? 'auth_error' : (pre.status === 429 ? 'rate_limited' : 'unavailable');
      providerState.realityDefender = { lastStatus: st, lastCheckedAt: new Date().toISOString() };
      return {
        provider: 'Reality Defender',
        status: st,
        httpStatus: pre.status,
        error: preData?.error || preData?.message || `Reality Defender presign failed (HTTP ${pre.status}).`,
        elapsedMs: Date.now() - t0,
        score: null, verdict: null, models: {}, heatmaps: {},
      };
    }

    const put = await fetch(signedUrl, {
      method: 'PUT',
      headers: { 'Content-Type': mimeType },
      body: fileBuf,
      signal: AbortSignal.timeout(20000),
    });
    if (!put.ok) {
      providerState.realityDefender = { lastStatus: 'unavailable', lastCheckedAt: new Date().toISOString() };
      return {
        provider: 'Reality Defender',
        status: 'unavailable',
        error: `Reality Defender upload failed (HTTP ${put.status}).`,
        elapsedMs: Date.now() - t0,
        score: null, verdict: null, models: {}, heatmaps: {},
      };
    }

    let result = null;
    for (let attempt = 0; attempt < 9; attempt++) {
      await new Promise(r => setTimeout(r, 2000));
      const poll = await fetch(`https://api.prd.realitydefender.xyz/api/media/users/${encodeURIComponent(requestId)}`, {
        headers: { 'X-API-KEY': apiKey },
        signal: AbortSignal.timeout(10000),
      });
      if (!poll.ok) continue;
      const d = await poll.json().catch(() => ({}));
      const st = String(d?.resultsSummary?.status || d?.overallStatus || d?.status || '').toUpperCase();
      if (st === 'COMPLETED' || st === 'AUTHENTIC' || st === 'MANIPULATED' || st === 'SUSPICIOUS' || st === 'FAKE' || st === 'REAL') {
        result = d; break;
      }
      if (st === 'FAILED' || st === 'ERROR' || st === 'NOT_APPLICABLE' || st === 'UNABLE_TO_EVALUATE') {
        providerState.realityDefender = { lastStatus: 'unavailable', lastCheckedAt: new Date().toISOString() };
        return {
          provider: 'Reality Defender',
          status: 'unavailable',
          error: 'Reality Defender reported analysis failure.',
          elapsedMs: Date.now() - t0,
          score: null, verdict: null, models: {}, heatmaps: {},
        };
      }
    }

    if (!result) {
      providerState.realityDefender = { lastStatus: 'timeout', lastCheckedAt: new Date().toISOString() };
      return {
        provider: 'Reality Defender',
        status: 'timeout',
        requestId,
        error: 'Reality Defender analysis still pending after 18s timeout.',
        elapsedMs: Date.now() - t0,
        score: null, verdict: null, models: {}, heatmaps: {},
      };
    }

    // Reality Defender reports the overall score as 0-100; the app uses 0-1.
    const finalScore = result?.resultsSummary?.metadata?.finalScore;
    const rawScore = typeof finalScore === 'number' ? finalScore / 100 : null;
    const verdict = result?.resultsSummary?.status || result?.overallStatus || result?.status || null;
    providerState.realityDefender = { lastStatus: 'connected', lastCheckedAt: new Date().toISOString() };
    return {
      provider: 'Reality Defender',
      status: 'ok',
      requestId,
      elapsedMs: Date.now() - t0,
      score: rawScore,
      band: bandOf(rawScore),
      verdict: verdict ? String(verdict).toUpperCase() : null,
      models: result?.models || {},
      heatmaps: result?.heatmaps || {},
      localizationProvided: Boolean(result?.heatmaps && Object.keys(result.heatmaps).length),
    };
  } catch (err) {
    const st = err?.name === 'TimeoutError' ? 'timeout' : 'unavailable';
    providerState.realityDefender = { lastStatus: st, lastCheckedAt: new Date().toISOString() };
    return {
      provider: 'Reality Defender',
      status: st,
      error: `Reality Defender unavailable: ${err?.message || 'Network error'}`,
      elapsedMs: Date.now() - t0,
      score: null, verdict: null, models: {}, heatmaps: {},
    };
  }
}

// Conservative independent provider comparison — NEVER averages incompatible scores!
function buildComparisonAndAssessment(se, rd) {
  const seOk = se.status === 'ok';
  const rdOk = rd.status === 'ok';

  if (!seOk && !rdOk) {
    const anyNotCfg = se.status === 'not_configured' && rd.status === 'not_configured';
    const isAuth = se.status === 'auth_error' || rd.status === 'auth_error';
    return {
      comparison: { state: 'Insufficient evidence', detail: anyNotCfg ? 'No detection APIs configured.' : (isAuth ? 'Authentication failed — verify API credentials in .env.' : 'Provider unavailable.') },
      finalAssessment: {
        category: anyNotCfg ? 'API not configured' : (isAuth ? 'Authentication failed' : 'Provider unavailable'),
        tier: 'inconclusive',
        categories: [anyNotCfg ? 'API not configured' : 'Provider unavailable'],
        explanation: anyNotCfg
          ? 'Configure SIGHTENGINE_API_USER / SIGHTENGINE_API_SECRET in .env and restart serve.js.'
          : (se.error || rd.error || 'The detection API request failed or timed out.'),
      },
    };
  }

  const seAiHigh = seOk && typeof se.aiGenerated === 'number' && se.aiGenerated >= THRESH_HIGH;
  const seDfHigh = seOk && typeof se.deepfake === 'number' && se.deepfake >= THRESH_HIGH;
  const seAnyHigh = seAiHigh || seDfHigh;
  const seLow = seOk && (se.aiGenerated === null || se.aiGenerated < THRESH_LOW) && (se.deepfake === null || se.deepfake < THRESH_LOW);
  const seUncertain = seOk && !seAnyHigh && !seLow;

  const rdHigh = rdOk && ((typeof rd.score === 'number' && rd.score >= THRESH_HIGH) || /FAKE|MANIPULATED/.test(rd.verdict || ''));
  const rdLow = rdOk && ((typeof rd.score === 'number' && rd.score < THRESH_LOW) || /REAL|AUTHENTIC/.test(rd.verdict || ''));
  const rdUncertain = rdOk && !rdHigh && !rdLow;

  const categories = [];
  if (seAiHigh) categories.push('Likely AI-generated');
  if (seDfHigh) categories.push('Likely deepfake or manipulated media');
  if (rdHigh && !seAnyHigh) categories.push('Possible AI-assisted editing / manipulation (Reality Defender)');

  if (seOk && rdOk) {
    if ((seAnyHigh && rdLow) || (seLow && rdHigh)) {
      return {
        comparison: { state: 'Both disagree', detail: 'Sightengine and Reality Defender disagreed. Scores are NOT averaged.' },
        finalAssessment: {
          category: 'Inconclusive — providers disagree',
          tier: 'review',
          categories: ['Conflicting provider results', 'Inconclusive'],
          explanation: 'Independent providers disagreed on this image. Manual forensic review is recommended.',
        },
      };
    }
    if (seAnyHigh && rdHigh) {
      return {
        comparison: { state: 'Both agree (high suspicion)', detail: 'Both Sightengine and Reality Defender returned high-confidence findings.' },
        finalAssessment: {
          category: seDfHigh && !seAiHigh ? 'Likely deepfake or manipulated media' : 'Likely AI-generated',
          tier: 'flagged',
          categories: categories.length ? categories : ['Likely AI-generated'],
          explanation: 'Both providers exceeded the conservative 0.90 threshold.',
        },
      };
    }
    if (seLow && rdLow) {
      return {
        comparison: { state: 'Both agree (lower suspicion)', detail: 'Both providers scored below 0.50.' },
        finalAssessment: {
          category: 'No significant synthetic-media evidence detected',
          tier: 'clean',
          categories: ['No significant synthetic-media evidence detected'],
          explanation: 'Both providers reported lower suspicion (<0.50). This does not guarantee authenticity.',
        },
      };
    }
    return {
      comparison: { state: 'Insufficient evidence / uncertain band', detail: 'At least one provider fell inside 0.50–0.89.' },
      finalAssessment: {
        category: 'Inconclusive',
        tier: 'inconclusive',
        categories: ['Inconclusive'],
        explanation: 'At least one provider returned an uncertain score (0.50–0.89). Further review recommended.',
      },
    };
  }

  const which = seOk ? 'Sightengine' : 'Reality Defender';
  if (seAnyHigh || rdHigh) {
    return {
      comparison: { state: `Only one provider returned a result (${which})`, detail: 'Configure the second provider for independent cross-checking.' },
      finalAssessment: {
        category: seDfHigh && !seAiHigh ? 'Likely deepfake or manipulated media' : (seAiHigh ? 'Likely AI-generated' : 'Possible AI-assisted editing'),
        tier: 'flagged',
        categories: categories.length ? categories : ['High-confidence finding'],
        explanation: `${which} exceeded the conservative 0.90 threshold. Global API scores do not provide pixel-level localization.`,
      },
    };
  }
  if (seUncertain || rdUncertain) {
    return {
      comparison: { state: `Only one provider returned a result (${which})`, detail: 'Score falls inside the 0.50–0.89 uncertain band.' },
      finalAssessment: {
        category: 'Inconclusive',
        tier: 'inconclusive',
        categories: ['Inconclusive'],
        explanation: `${which} returned an uncertain score (0.50–0.89). Further review recommended.`,
      },
    };
  }
  return {
    comparison: { state: `Only one provider returned a result (${which})`, detail: 'Score is below 0.50 (lower model suspicion).' },
    finalAssessment: {
      category: 'No significant synthetic-media evidence detected',
      tier: 'clean',
      categories: ['No significant synthetic-media evidence detected'],
      explanation: `${which} reported lower suspicion (<0.50). This does not guarantee authenticity.`,
    },
  };
}

async function handleAnalyzeImage(req, res) {
  let bodyBuf;
  try { bodyBuf = await readBuffer(req, MAX_IMG_BYTES + 128 * 1024); } catch (err) { sendJson(res, 413, { error: err.message }); return; }

  const ct = req.headers['content-type'] || '';
  const part = ct.includes('multipart/form-data') ? parseMultipartFile(bodyBuf, ct) : null;
  if (!part || !part.data?.length) {
    sendJson(res, 400, { error: 'Expected multipart/form-data upload with an image field ("file").' });
    return;
  }
  if (part.data.length > MAX_IMG_BYTES) {
    sendJson(res, 413, { error: 'Uploaded image exceeds 12 MB safety cap.' });
    return;
  }
  const sniffed = sniffImageMime(part.data);
  if (!sniffed) {
    sendJson(res, 415, { error: 'Unsupported or corrupted image. Only JPEG, PNG, and WebP are accepted.' });
    return;
  }

  const [sightengine, realityDefender] = await Promise.all([
    callSightengine(part.data, part.fileName, sniffed),
    callRealityDefender(part.data, part.fileName, sniffed),
  ]);
  const { comparison, finalAssessment } = buildComparisonAndAssessment(sightengine, realityDefender);

  sendJson(res, 200, {
    ok: sightengine.status === 'ok' || realityDefender.status === 'ok',
    timestamp: new Date().toISOString(),
    file: { name: part.fileName, mimeType: sniffed, sizeBytes: part.data.length },
    thresholds: { low: THRESH_LOW, high: THRESH_HIGH },
    providers: { sightengine, realityDefender },
    comparison,
    finalAssessment,
    localizationNote: (sightengine.localizationProvided || realityDefender.localizationProvided)
      ? 'Provider returned face/heatmap metadata alongside local forensic regions.'
      : 'Global API scores do not provide pixel-level localization. Highlighted regions below come strictly from the Local Forensic Engine.',
  });
}

async function handleAnalyzePatch(req, res) {
  let bodyBuf;
  try { bodyBuf = await readBuffer(req, MAX_IMG_BYTES + 65536); } catch (err) { sendJson(res, 413, { error: err.message }); return; }
  const ct = req.headers['content-type'] || '';
  const part = ct.includes('multipart/form-data') ? parseMultipartFile(bodyBuf, ct) : null;
  if (!part || !part.data?.length) { sendJson(res, 400, { error: 'Expected multipart image patch ("file").' }); return; }
  const sniffed = sniffImageMime(part.data);
  if (!sniffed) { sendJson(res, 415, { error: 'Unsupported patch image format.' }); return; }
  const user = process.env.SIGHTENGINE_API_USER || '';
  const secret = process.env.SIGHTENGINE_API_SECRET || '';
  if (!user || !secret) { sendJson(res, 400, { status: 'not_configured', error: 'Sightengine credentials not configured in .env.' }); return; }
  try {
    const fd = new FormData();
    fd.append('media', new Blob([part.data], { type: sniffed }), part.fileName || 'patch.jpg');
    fd.append('models', 'genai');
    fd.append('api_user', user);
    fd.append('api_secret', secret);
    const r = await fetch('https://api.sightengine.com/1.0/check.json', { method: 'POST', body: fd, signal: AbortSignal.timeout(20000) });
    const d = await r.json().catch(() => ({}));
    if (!r.ok || d.status === 'failure') { sendJson(res, r.status >= 400 ? r.status : 502, { status: 'error', error: d?.error?.message || `HTTP ${r.status}` }); return; }
    const aiGen = typeof d?.type?.ai_generated === 'number' ? d.type.ai_generated : null;
    sendJson(res, 200, { ok: true, status: 'ok', aiGenerated: aiGen, requestId: d?.request?.id || null });
  } catch (err) {
    sendJson(res, 502, { status: 'unavailable', error: err?.message || 'Patch request failed.' });
  }
}

// Burst limit so a public URL cannot drain the API quota in seconds (shared by all visitors).
const API_LIMIT = Number(process.env.API_LIMIT_PER_10_MIN) || 30;
let recentCalls = [];
function overLimit() {
  const now = Date.now();
  recentCalls = recentCalls.filter(t => now - t < 10 * 60 * 1000);
  if (recentCalls.length >= API_LIMIT) return true;
  recentCalls.push(now);
  return false;
}

// Only these files are public. Everything else (.env, server code, backend/) returns 404.
const PUBLIC_FILES = new Set(['index.html', 'styles.css', 'app.js', 'api-detector.js', 'charts.js', 'forensics-engine.js', 'history-store.js', 'ml-classifier.js', 'universal-manipulation.js', 'ml-model.json']);

const server = http.createServer((req, res) => {
  let pathname;
  try {
    pathname = decodeURIComponent(new URL(req.url || '/', `http://127.0.0.1:${PORT}`).pathname);
  } catch {
    res.writeHead(400); res.end('Bad request'); return;
  }

  if (req.method === 'POST' && pathname.startsWith('/api/analyze/') && overLimit()) {
    sendJson(res, 429, { error: 'Too many analyses right now. Please try again in a few minutes.' });
    return;
  }

  if (pathname === '/api/health' && req.method === 'GET') {
    const seCfg = Boolean(process.env.SIGHTENGINE_API_USER && process.env.SIGHTENGINE_API_SECRET);
    const rdCfg = Boolean(process.env.REALITY_DEFENDER_API_KEY);
    sendJson(res, 200, {
      ok: true,
      providers: {
        sightengine: {
          configured: seCfg,
          lastStatus: seCfg ? providerState.sightengine.lastStatus : 'not_configured',
          lastCheckedAt: providerState.sightengine.lastCheckedAt,
          models: ['genai', 'deepfake'],
          endpoint: 'https://api.sightengine.com/1.0/check.json',
        },
        realityDefender: {
          configured: rdCfg,
          optional: true,
          lastStatus: rdCfg ? providerState.realityDefender.lastStatus : 'not_configured',
          lastCheckedAt: providerState.realityDefender.lastCheckedAt,
          endpoint: 'https://api.prd.realitydefender.xyz',
        },
      },
      thresholds: { low: THRESH_LOW, high: THRESH_HIGH },
      scrapingRemoved: true,
      legacyClassifierDisabled: true,
    });
    return;
  }

  if (pathname === '/api/analyze/image' && req.method === 'POST') {
    handleAnalyzeImage(req, res);
    return;
  }
  if (pathname === '/api/analyze/patch' && req.method === 'POST') {
    handleAnalyzePatch(req, res);
    return;
  }

  const rel = pathname === '/' ? 'index.html' : pathname.slice(1);
  if (!PUBLIC_FILES.has(rel) && !/^samples\/[\w-]+\.jpg$/.test(rel)) { res.writeHead(404); res.end('Not found'); return; }
  const fullPath = path.join(ROOT, rel);
  fs.readFile(fullPath, (err, data) => {
    if (err) { res.writeHead(404); res.end('Not found'); return; }
    res.writeHead(200, { 'Content-Type': MIME[path.extname(fullPath).toLowerCase()] || 'application/octet-stream' });
    res.end(data);
  });
});

const HOST = process.env.HOST || (process.env.RENDER || process.env.RAILWAY_ENVIRONMENT || process.env.FLY_APP_NAME || process.env.NODE_ENV === 'production' ? '0.0.0.0' : '127.0.0.1');

server.listen(PORT, HOST, () => {
  const seCfg = Boolean(process.env.SIGHTENGINE_API_USER && process.env.SIGHTENGINE_API_SECRET);
  const rdCfg = Boolean(process.env.REALITY_DEFENDER_API_KEY);
  console.log(`FORENSICS.AI running at http://${HOST === '0.0.0.0' ? 'localhost' : HOST}:${PORT}`);
  console.log(`Sightengine env configured: ${seCfg} | Reality Defender env configured: ${rdCfg}`);
});
