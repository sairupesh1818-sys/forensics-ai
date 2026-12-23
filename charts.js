/* =====================================================================
 * FORENSICS.AI — Real Data Canvas Chart Library (compact ticks, zero deps)
 * ===================================================================== */
(function (global) {
  'use strict';
  const C_TEXT = '#cbd5e1', C_MUTED = '#7c87a2', C_GRID = 'rgba(148,163,184,0.12)';
  const fmtTick = n => n >= 1000 ? `${(n / 1000).toFixed(n >= 10000 ? 0 : 1)}k` : (n >= 10 || Number.isInteger(n) ? `${Math.round(n)}` : n.toFixed(1));

  function setup(canvas, w = 360, h = 165) {
    const dpr = Math.min(2, global.devicePixelRatio || 1);
    const rect = canvas.getBoundingClientRect();
    const cw = Math.max(220, Math.round(rect.width || w));
    const ch = Math.max(120, Math.round(rect.height || h));
    canvas.width = cw * dpr; canvas.height = ch * dpr;
    const ctx = canvas.getContext('2d');
    ctx.scale(dpr, dpr); ctx.clearRect(0, 0, cw, ch);
    return { ctx, w: cw, h: ch };
  }

  function drawEmpty(canvas, msg = 'No data yet') {
    const { ctx, w, h } = setup(canvas);
    ctx.fillStyle = C_MUTED; ctx.font = '600 12px "Segoe UI", sans-serif'; ctx.textAlign = 'center';
    ctx.fillText(msg, w / 2, h / 2 + 4);
  }

  function barChart(canvas, labels, values, opts = {}) {
    if (!labels.length || values.every(v => v === 0)) { drawEmpty(canvas, opts.emptyMsg || 'No recorded data'); return; }
    const { ctx, w, h } = setup(canvas, opts.width, opts.height);
    const padL = 44, padR = 12, padT = 16, padB = 28;
    const pw = w - padL - padR, ph = h - padT - padB;
    const maxV = Math.max(opts.maxVal || 0, ...values, 1);
    const colors = opts.colors || ['#8b5cf6'];
    ctx.strokeStyle = C_GRID; ctx.lineWidth = 1;
    ctx.font = '10px "Cascadia Code", monospace'; ctx.fillStyle = C_MUTED; ctx.textAlign = 'right';
    for (let i = 0; i <= 4; i++) {
      const y = padT + ph - (i / 4) * ph;
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
      ctx.fillText(fmtTick(maxV * i / 4), padL - 6, y + 3);
    }
    const gap = Math.max(4, pw * 0.14 / labels.length);
    const bw = Math.max(6, (pw - gap * (labels.length + 1)) / labels.length);
    values.forEach((v, i) => {
      const x = padL + gap + i * (bw + gap);
      const bh = Math.max(0, (v / maxV) * ph);
      const y = padT + ph - bh;
      ctx.fillStyle = Array.isArray(colors) ? colors[i % colors.length] : colors;
      ctx.beginPath(); if (ctx.roundRect) ctx.roundRect(x, y, bw, bh, [4, 4, 0, 0]); else ctx.rect(x, y, bw, bh); ctx.fill();
      if (opts.showValues && v > 0) {
        ctx.fillStyle = '#f8fafc'; ctx.font = 'bold 9.5px "Segoe UI", sans-serif'; ctx.textAlign = 'center';
        ctx.fillText(opts.valueSuffix ? `${v}${opts.valueSuffix}` : `${Math.round(v * 10) / 10}`, x + bw / 2, Math.max(10, y - 4));
      }
      if (labels.length <= 12 || i % Math.ceil(labels.length / 8) === 0) {
        ctx.fillStyle = C_TEXT; ctx.font = '9.5px "Segoe UI", sans-serif'; ctx.textAlign = 'center';
        const maxChars = Math.max(10, Math.min(16, Math.floor((bw + gap) / 5.2)));
        const raw = String(labels[i]);
        const txt = raw.length > maxChars ? raw.slice(0, maxChars - 1) + '…' : raw;
        ctx.fillText(txt, x + bw / 2, h - 10);
      }
    });
  }

  function donutChart(canvas, items, opts = {}) {
    const total = items.reduce((a, b) => a + b.value, 0);
    if (!total) { drawEmpty(canvas, opts.emptyMsg || 'No recorded data'); return; }
    const { ctx, w, h } = setup(canvas, opts.width, opts.height);
    const cx = Math.min(w * 0.34, h * 0.5 + 16), cy = h / 2, r = Math.min(cx - 14, h * 0.40);
    let ang = -Math.PI / 2;
    for (const it of items) {
      if (!it.value) continue;
      const sweep = (it.value / total) * Math.PI * 2;
      ctx.beginPath(); ctx.arc(cx, cy, r, ang, ang + sweep);
      ctx.strokeStyle = it.color; ctx.lineWidth = Math.max(12, r * 0.34); ctx.stroke();
      ang += sweep;
    }
    ctx.fillStyle = '#f8fafc'; ctx.font = 'bold 17px "Cascadia Code", monospace'; ctx.textAlign = 'center';
    ctx.fillText(String(total), cx, cy + 2);
    ctx.fillStyle = C_MUTED; ctx.font = '600 9px "Segoe UI", sans-serif'; ctx.fillText('TOTAL', cx, cy + 14);
    let ly = Math.max(18, cy - items.length * 11), lx = cx + r + 24;
    ctx.textAlign = 'left';
    for (const it of items) {
      ctx.fillStyle = it.color; ctx.fillRect(lx, ly - 8, 9, 9);
      ctx.fillStyle = C_TEXT; ctx.font = '600 11px "Segoe UI", sans-serif';
      ctx.fillText(`${it.label} (${it.value})`, lx + 15, ly);
      ly += 21;
    }
  }

  function lineChart(canvas, labels, values, opts = {}) {
    if (!values.length) { drawEmpty(canvas, opts.emptyMsg || 'No activity yet'); return; }
    const { ctx, w, h } = setup(canvas, opts.width, opts.height);
    const padL = 34, padR = 14, padT = 16, padB = 26;
    const pw = w - padL - padR, ph = h - padT - padB;
    const maxV = Math.max(opts.maxVal || 0, ...values, 1), color = opts.color || '#60a5fa';
    ctx.strokeStyle = C_GRID; ctx.lineWidth = 1;
    ctx.font = '10px "Cascadia Code", monospace'; ctx.fillStyle = C_MUTED; ctx.textAlign = 'right';
    for (let i = 0; i <= 3; i++) {
      const y = padT + ph - (i / 3) * ph;
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
      ctx.fillText(Math.round(maxV * i / 3), padL - 5, y + 3);
    }
    const pts = values.map((v, i) => ({ x: padL + (values.length === 1 ? pw / 2 : (i / (values.length - 1)) * pw), y: padT + ph - (v / maxV) * ph }));
    ctx.beginPath(); ctx.moveTo(pts[0].x, padT + ph); pts.forEach(p => ctx.lineTo(p.x, p.y)); ctx.lineTo(pts[pts.length - 1].x, padT + ph);
    ctx.closePath(); ctx.fillStyle = opts.fill || 'rgba(96, 165, 250, 0.14)'; ctx.fill();
    ctx.beginPath(); pts.forEach((p, i) => i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y));
    ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.stroke();
    pts.forEach((p, i) => {
      ctx.fillStyle = color; ctx.beginPath(); ctx.arc(p.x, p.y, 3, 0, Math.PI * 2); ctx.fill();
      if (labels.length <= 10 || i === 0 || i === labels.length - 1 || i % Math.ceil(labels.length / 6) === 0) {
        ctx.fillStyle = C_TEXT; ctx.font = '9.5px "Segoe UI", sans-serif'; ctx.textAlign = 'center';
        ctx.fillText(labels[i], p.x, h - 8);
      }
    });
  }

  global.ForensicsCharts = { barChart, donutChart, lineChart, drawEmpty };
})(window);
