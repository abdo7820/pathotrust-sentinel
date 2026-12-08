# PathoTrust Sentinel — React frontend

A Vite + React 19 single-page app with a strong 3D design (Three.js),
rebuilt from the pre-React `production/static/index.html`. Same API
contract, same behaviour — new look.

## Stack

- Vite 8 + React 19 (JSX, no TypeScript)
- Three.js 0.187 (plain Three.js inside React components — no
  React-Three-Fiber wrapper; the scene code is a direct port of the
  proven `dashboard-3d.html` cloud)
- No other runtime dependencies.

## Layout (one scrolling page — no tabs, no banner)

Slim top bar → Live overview (3D embedding cloud, class donut,
per-class F1, review gauge, drift, live /metrics, What we built, Key
figures) → Analyze (upload + Run + annotated image + heatmap image +
full report + case chatbot) → Batch review → small footer disclaimer.

## 3D

- **Embedding cloud** (`src/components/Cloud3D.jsx`): the real CRC-VAL
  snapshot — 1,170 stratified PCA-3D points from
  `public/data/dashboard-data.json`. Rotatable (OrbitControls, gentle
  auto-rotate), By-class / Correct-vs-error colour toggle, class
  isolation from the legend, hover tooltip with the case id. Lazy-loaded
  (its own chunk) and with a 2D fallback if WebGL is unavailable.
- **Background** (`src/components/ThreeBackground.jsx`): a slowly
  rotating trust-network sphere behind the page, also lazy-loaded.
- The 3D code never blocks the first paint: the main bundle is React +
  app code only; three.js loads with the lazy chunks.

## API contract (unchanged)

All calls go to the same FastAPI backend on relative paths:
`/features`, `/health`, `/metrics`, `/predict`, `/predict_image`,
`/neighbors`, `/explain_jobs`, `/chat`. The case chatbot sends the
uploaded embedding + `image_id` with every question (the PR #8 fix) —
never a staged sample.

## Develop

```bash
cd frontend
npm ci
npm run dev        # Vite dev server; API calls proxy to the live service
npm run build      # -> dist/ (the source of truth is this folder, never dist/)
npm run preview    # serve the production build locally
```

In sandboxed environments with a mandatory egress proxy, the dev
server's API proxy may fail with a TLS error (the proxy is a dev-only
convenience); the production build served by FastAPI is unaffected
because the browser calls the same-origin API directly.

## Deploy

`production/app.py` serves `frontend/dist` at `/` (StaticFiles,
mounted last so API routes take precedence). The build runs in CI
(`.github/workflows/ci.yml`: node setup + `npm ci` + `npm run build`
before pytest) and in the Dockerfile (multi-stage: node build stage →
python runtime stage). `dist/` is never committed.

## Data

`public/data/dashboard-data.json` is the real CRC-VAL snapshot prepared
for the 3D dashboard (1,170 points, per-class F1, class counts,
production KPIs, drift). It is served as `/data/dashboard-data.json`.
