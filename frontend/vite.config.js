import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
const LIVE = 'https://pathotrust-sentinel-production.up.railway.app'
// Dev-only proxy: the Vite dev server has no backend of its own, so API
// calls go to the live Railway service (same contract the built app
// uses in production, where FastAPI serves the dist/ output).
const API_PROXY = {
  target: LIVE,
  changeOrigin: true,
}

export default defineConfig({
  plugins: [react()],
  base: '/',
  server: {
    proxy: {
      '/predict': API_PROXY,
      '/predict_image': API_PROXY,
      '/predict_batch': API_PROXY,
      '/neighbors': API_PROXY,
      '/chat': API_PROXY,
      '/metrics': API_PROXY,
      '/monitor': API_PROXY,
      '/features': API_PROXY,
      '/health': API_PROXY,
      '/version': API_PROXY,
      '/samples': API_PROXY,
      '/explain_jobs': API_PROXY,
      '/explain_image': API_PROXY,
      '/drift_batch': API_PROXY,
      '/docs': API_PROXY,
      '/openapi.json': API_PROXY,
    },
  },
  build: {
    outDir: 'dist',
    sourcemap: false,
    chunkSizeWarningLimit: 900,
  },
})
