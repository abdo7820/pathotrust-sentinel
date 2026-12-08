// Analyze section: upload a tile image, press Run, get the annotated
// image + heatmap image + full report, with real progress. The case
// chatbot sits underneath and answers about the open case.
// Ported from the pre-React index.html (stageImage / runImage /
// startHeatJob + the embedding upload).

import { useEffect, useRef, useState } from 'react'
import { parseNpy } from '../lib/canvas.js'
import ReportView from './ReportView.jsx'
import CaseChat from './CaseChat.jsx'

export default function Analyze({ lang, t, feat, caseHook, imgInputRef }) {
  const [pendingFile, setPendingFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState(null)
  const [stagedName, setStagedName] = useState('')
  const [now, setNow] = useState(Date.now())
  const [over, setOver] = useState(false)
  const embInputRef = useRef(null)
  const {
    report,
    near,
    truth,
    annotatedUrl,
    heatUrl,
    heat,
    heatState,
    heatProgress,
    heatStarted,
    predicting,
    predictStarted,
    runError,
    setRunError,
    runImage,
    predictEmbedding,
    resetCase,
  } = caseHook

  useEffect(() => {
    if (!predicting) return undefined
    const id = setInterval(() => setNow(Date.now()), 500)
    return () => clearInterval(id)
  }, [predicting])

  function stageImage(f) {
    if (!f) return
    if (previewUrl) URL.revokeObjectURL(previewUrl)
    setPreviewUrl(URL.createObjectURL(f))
    setPendingFile(f)
    setStagedName(f.name)
    setRunError('')
    resetCase()
  }

  async function onEmbeddingFile(e) {
    const f = e.target.files[0]
    if (!f) return
    e.target.value = ''
    try {
      let v
      if (f.name.toLowerCase().endsWith('.npy')) {
        v = parseNpy(await f.arrayBuffer())
      } else {
        const j = JSON.parse(await f.text())
        v = Array.isArray(j) ? j : j.embedding
        if (Array.isArray(v[0])) v = v[0]
      }
      if (v.length !== 1024 || !v.every(Number.isFinite)) throw new Error('bad')
      await predictEmbedding(v, 'upload:' + f.name, null)
    } catch {
      setRunError(t('badFile'))
    }
  }

  const predictLabel = predicting
    ? `${t('progPredict')} · ${Math.round((now - (predictStarted || now)) / 1000)}s`
    : ''

  return (
    <section id="one">
      <h2 style={{ marginBottom: 12 }}>{t('tabTest')}</h2>
      <div className="grid two">
        <div className="card">
          <h2>{t('imgTitle')}</h2>
          <label
            className={'drop' + (over ? ' over' : '')}
            id="drop"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault()
                imgInputRef.current && imgInputRef.current.click()
              }
            }}
            onDragOver={(e) => {
              e.preventDefault()
              setOver(true)
            }}
            onDragLeave={() => setOver(false)}
            onDrop={(e) => {
              e.preventDefault()
              setOver(false)
              stageImage(e.dataTransfer.files[0])
            }}
          >
            {previewUrl && <img id="preview" src={previewUrl} alt="" />}
            <b>{t('uploadImg')}</b>
            <span className="mute">{t('dropHint')}</span>
            <input
              type="file"
              id="img"
              ref={imgInputRef}
              accept="image/png,image/jpeg,image/tiff,image/webp"
              hidden
              onChange={(e) => {
                const f = e.target.files[0]
                e.target.value = ''
                stageImage(f)
              }}
            />
          </label>
          <div className="notice" id="imgOff" hidden={feat.image_upload}>
            {t('imgOff')}
          </div>
          <div className="mute" id="stagedName" style={{ marginBottom: 12 }}>
            {stagedName}
          </div>
          <button
            className="primary"
            id="run"
            style={{ width: '100%' }}
            disabled={!pendingFile || predicting}
            onClick={() => runImage(pendingFile)}
          >
            {t('run')}
          </button>
          <div id="runProg" style={{ marginTop: 10 }}>
            {predicting && (
              <div>
                <div className="prog indet">
                  <div className="fill" />
                </div>
                <div className="proglabel">{predictLabel}</div>
              </div>
            )}
          </div>
          <label className="file" style={{ display: 'block', textAlign: 'center', marginTop: 8 }}>
            <span>{t('upload')}</span>
            <input type="file" id="file" ref={embInputRef} accept=".json,.npy" hidden onChange={onEmbeddingFile} />
          </label>
          <div className="err" id="err" role="alert">
            {runError}
          </div>
        </div>
        <ReportView
          lang={lang}
          t={t}
          report={report}
          near={near}
          truth={truth}
          annotatedUrl={annotatedUrl}
          heatUrl={heatUrl}
          heat={heat}
          heatState={heatState}
          heatProgress={heatProgress}
          heatStarted={heatStarted}
        />
      </div>
      <CaseChat
        lang={lang}
        t={t}
        feat={feat}
        upload={caseHook.upload}
        onAttach={() => imgInputRef.current && imgInputRef.current.click()}
      />
    </section>
  )
}
