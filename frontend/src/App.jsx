// PathoTrust Sentinel — React single page.
// One scrolling page: slim top bar -> Live overview (3D embedding
// cloud, charts, KPIs, live /metrics) -> Analyze (upload + Run +
// report + case chatbot) -> Batch review -> small footer disclaimer.
// No tabs, no banner, no "Monitoring" label anywhere. The 3D
// background and the embedding cloud are lazy-loaded so the three.js
// chunk never blocks the first paint.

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

export default function App() {
  const [lang, setLang] = useState(initialLang)
  const [feat, setFeat] = useState({})
  const [online, setOnline] = useState(null)
  const [model, setModel] = useState('')
  const [mon, setMon] = useState(null)
  const [monErr, setMonErr] = useState('')
  const imgInputRef = useRef(null)
  const caseHook = useOpenCase(lang)
  const t = (k) => T[lang][k]

  useEffect(() => {
    document.documentElement.lang = lang
    document.documentElement.dir = lang === 'ar' ? 'rtl' : 'ltr'
  }, [lang])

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
        <TopBar lang={lang} t={t} online={online} feat={feat} onLang={toggleLang} />
        <LiveOverview
          lang={lang}
          t={t}
          mon={mon}
          monErr={monErr}
          onRefresh={loadMon}
          online={online}
          model={model}
        />
        <Analyze lang={lang} t={t} feat={feat} caseHook={caseHook} imgInputRef={imgInputRef} />
        <Batch lang={lang} t={t} caseHook={caseHook} />
        <footer id="foot">
          {(model ? model + ' — ' : '') + t('notice')}
        </footer>
      </div>
    </>
  )
}
