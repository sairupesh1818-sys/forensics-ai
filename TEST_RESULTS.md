# Actual Verification & Acceptance Test Matrix

This log reports **only actually executed tests** in this environment — zero invented accuracy or external benchmark claims.

| # | Test Scenario | Executed Here? | Actual Observed Result |
|---|---|---|---|
| 1 | Unmodified `clean_portrait.jpg` | **Yes (Live Browser)** | Zero false-positive `Object removal` or `Face / Body Retouching` flags; honest `No editing software tag found` provenance; `Python Backend Offline` → `Inconclusive` with zero fabricated ML scores. |
| 2 | `Inject Multi-Edit Test` (paint brush stroke + `EDITED TAG` text box + smoothed cheek patch) | **Yes (Live Browser)** | All 8 multi-label chips triggered appropriately; `M2 · Removal` & `M10 · Retouch` accurately localized on the smoothed cheek patch (`X:336, Y:256 · 80×64px`); `M3`/`M4` on red brush stroke; `M1`/`M6`/`M7`/`M9` cleanly stacked above `EDITED TAG`; `M11`/`M12` copy-move source & target vectors rendered. |
| 3 | Independent Overlay Toggles, Heatmap & Opacity | **Yes (Live Browser)** | Toggling checkboxes hid/restored exact overlays; `Manipulation Heatmap` + `#univOpacity` slider updated canvas smoothly. |
| 4 | Decodo Web Scraping Proxy SSRF Guard (`http://127.0.0.1:4173`) | **Yes (Live Browser)** | Blocked with `HTTP 400`: `Private/loopback IP ranges are blocked for security.` |
| 5 | Decodo Missing-Key Handling (`https://example.com`) | **Yes (Live Browser)** | Handled cleanly with `HTTP 400`: `Decodo V1 API key is not configured...` |
| 6 | Multi-Model AI Comparison & About Audit Table | **Yes (Live Browser)** | 3 honest side-by-side tiles (`offline` / `not-loaded`), empty chart state, and 5-model audit table rendered cleanly with `0 console errors`. |
| 7 | Real external smartphone / DSLR / FLUX / Midjourney / DALL·E / Firefly / Photoshop / Canva / PicsArt / FaceForensics++ / Celeb-DF datasets | **No (Not bundled locally)** | Requires Python 3.11+ + external datasets + `backend/server.py` / `backend/train_and_eval.py`. Never claim unrun results. |
| 8 | Decodo live remote scrape against `data.decodo.com` | **No (No key configured)** | Set `$env:DECODO_API_KEY` or paste a key in the UI to test live. |
