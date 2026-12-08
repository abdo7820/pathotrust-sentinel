// PathoTrust Sentinel — React app, two pages, Command Center look.
// Home (/) — Command Center Live overview (big KPI tiles, 3D
// embedding cloud, drift, class distribution, live /metrics,
// What we built) + Batch review. Test (/analyze) — the full Analyze
// flow: upload + Run + annotated image + heatmap image + full
// report + case chatbot. Client-side routing (a lightweight route
// switch on the pathname) with real hrefs, and the FastAPI SPA
// fallback serves the same shell on a direct visit or refresh of
// /analyze. No tabs, no banner, no monitoring label anywhere.
// The 3D background and the embedding cloud are lazy-loaded so the
// three.js chunk never blocks the first paint.

import { lazy, Suspense, useEffect, useRef, useState } from 'react'
import { T } from './i18n.js'
import { api, getJson } from './api.js'
import { useOpenCase } from './hooks/useOpenCase.js'
import TopBar from './components/TopBar.jsx'
import LiveOverview from './components/LiveOverview.jsx'
import Analyze from './components/Analyze.jsx'
import Batch from './components/Batch.jsx'
import './styles.css'

const ThreeBackground = lazy(() => import('./components/ThreeBackground.jsx'))

function initialLang() {
  try {
    return localStorage.getItem('lang') === 'ar' ? 'ar' : 'en'
  } catch {
    return 'en'
  }
}

function currentRoute() {
  const p = window.location.pathname.replace(/\/+$/, '')
  return p === '/analyze' ? 'analyze' : 'home'
}

export default function App() {
  const [lang, setLang] = useState(initialLang)
  const [feat, setFeat] = useState({})
  const [online, setOnline] = useState(null)
  const [model, setModel] = useState('')
  const [mon, setMon] = useState(null)
  const [monErr, setMonErr] = useState('')
  const [route, setRoute] = useState(currentRoute)
  const imgInputRef = useRef(null)
  const caseHook = useOpenCase(lang)
  const t = (k) => T[lang][k]

  useEffect(() => {
    document.documentElement.lang = lang
    document.documentElement.dir = lang === 'ar' ? 'rtl' : 'ltr'
  }, [lang])

  useEffect(() => {
    const onPop = () => setRoute(currentRoute())
    window.addEventListener('popstate', onPop)
    return () => window.removeEventListener('popstate', onPop)
  }, [])

  // Scroll to an anchor after the route renders (the browser's own
  // anchor scroll fires before React mounts, so do it ourselves).
  function scrollToHash(hash) {
    if (!hash) {
      window.scrollTo(0, 0)
      return
    }
    const el = document.getElementById(hash)
    if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }

  useEffect(() => {
    const hash = window.location.hash.slice(1)
    if (hash) {
      const id = setTimeout(() => scrollToHash(hash), 60)
      return () => clearTimeout(id)
    }
    return undefined
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [route])

  function navigate(path) {
    const [pathname, hash] = path.split('#')
    window.history.pushState(null, '', path)
    setRoute(pathname === '/analyze' ? 'analyze' : 'home')
    setTimeout(() => scrollToHash(hash || ''), 60)
  }

  async function loadMon() {
    setMonErr('')
    try {
      setMon(await getJson('/metrics'))
    } catch (e) {
      setMonErr(e.message)
    }
  }

  useEffect(() => {
    api('/features')
      .then((f) => setFeat(f))
      .catch(() => {})
    api('/health')
      .then((h) => {
        setOnline(h.status === 'ok')
        setModel(h.model_id)
      })
      .catch(() => setOnline(false))
    loadMon()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  function toggleLang() {
    const next = lang === 'ar' ? 'en' : 'ar'
    setLang(next)
    try {
      localStorage.setItem('lang', next)
    } catch {
      /* storage unavailable */
    }
  }

  return (
    <>
      <Suspense fallback={null}>
        <ThreeBackground />
      </Suspense>
      <div className="wrap">
        <TopBar
          lang={lang}
          t={t}
          online={online}
          feat={feat}
          onLang={toggleLang}
          route={route}
          onNavigate={navigate}
        />
        {route === 'analyze' ? (
          <Analyze lang={lang} t={t} feat={feat} caseHook={caseHook} imgInputRef={imgInputRef} />
        ) : (
          <>
            <LiveOverview
              lang={lang}
              t={t}
              mon={mon}
              monErr={monErr}
              onRefresh={loadMon}
              online={online}
              model={model}
            />
            <Batch lang={lang} t={t} caseHook={caseHook} goAnalyze={() => navigate('/analyze')} />
          </>
        )}
        <footer id="foot">
          {(model ? model + ' — ' : '') + t('notice')}
        </footer>
      </div>
    </>
  )
}
