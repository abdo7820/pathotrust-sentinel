// The open-case state machine: upload -> Run -> report + neighbours +
// annotated image + async heatmap job. Ported from the pre-React
// index.html, preserving the exact API calls and the heatToken
// invalidation (a new Run or a new opened case cancels the old heat
// job). The case chatbot reads `upload` (embedding + image_id) from
// here — that is the PR #8 fix; it must keep sending the uploaded
// embedding with each question, never a staged sample.

import { useRef, useState } from 'react'
import { T } from '../i18n.js'
import { api, postBytes } from '../api.js'
import { buildAnnotatedCanvas } from '../lib/canvas.js'

export function useOpenCase(lang) {
  const [report, setReport] = useState(null)
  const [upload, setUpload] = useState(null)
  const [near, setNear] = useState(null)
  const [heat, setHeat] = useState(null)
  const [heatState, setHeatState] = useState(null)
  const [heatProgress, setHeatProgress] = useState(null)
  const [annotatedUrl, setAnnotatedUrl] = useState(null)
  const [heatUrl, setHeatUrl] = useState(null)
  const [truth, setTruth] = useState(null)
  const [predicting, setPredicting] = useState(false)
  const [predictStarted, setPredictStarted] = useState(null)
  const [runError, setRunError] = useState('')
  const heatToken = useRef(0)
  const heatStarted = useRef(null)
  const openCaseId = useRef(null)

  const className = (c) => T[lang].c[c]
  const decisionName = (d) => T[lang].d[d] || d

  function resetCase() {
    heatToken.current += 1
    setReport(null)
    setNear(null)
    setHeat(null)
    setHeatState(null)
    setHeatProgress(null)
    setAnnotatedUrl(null)
    setHeatUrl(null)
    setTruth(null)
    setUpload(null)
    openCaseId.current = null
  }

  async function loadNear(embedding) {
    try {
      setNear(await api('/neighbors', { embedding }))
    } catch {
      setNear(null)
    }
  }

  async function startHeatJob(file, rep, onDone) {
    const token = ++heatToken.current
    heatStarted.current = Date.now()
    setHeatState('computing')
    setHeatProgress({ done: 0, total: 16 })
    let jobId
    try {
      const created = await postBytes('/explain_jobs', file)
      jobId = created.job_id
    } catch {
      if (token !== heatToken.current) return
      setHeatState('failed')
      return
    }
    for (;;) {
      await new Promise((res) => setTimeout(res, 4000))
      if (token !== heatToken.current) return
      let j
      try {
        const r = await fetch('/explain_jobs/' + jobId)
        if (!r.ok) continue
        j = await r.json()
      } catch {
        continue
      }
      if (token !== heatToken.current) return
      if (j.status === 'done') {
        setHeatProgress(null)
        setHeatState('done')
        const hm = j.result.heatmap
        if (onDone) {
          onDone(hm)
        } else {
          setHeat(hm)
          const cv = await buildAnnotatedCanvas(file, rep, hm, className, decisionName)
          if (token !== heatToken.current) return
          setHeatUrl(cv.toDataURL('image/png'))
        }
        return
      }
      if (j.status === 'failed') {
        setHeatState('failed')
        return
      }
      setHeatProgress(j.progress || null)
    }
  }

  // Upload stages the image (preview only); Run analyses it.
  async function runImage(file) {
    if (!file || predicting) return
    heatToken.current += 1
    const started = Date.now()
    setPredictStarted(started)
    setPredicting(true)
    setRunError('')
    try {
      setReport(null)
      setNear(null)
      setHeat(null)
      setHeatState(null)
      setHeatProgress(null)
      setAnnotatedUrl(null)
      setHeatUrl(null)
      setTruth(null)
      const j = await postBytes('/predict_image', file)
      const rep = j.report
      openCaseId.current = 'image:' + file.name
      setUpload({ embedding: j.embedding, image_id: 'image:' + file.name.slice(0, 100) })
      setReport(rep)
      await loadNear(j.embedding)
      const cv = await buildAnnotatedCanvas(file, rep, null, className, decisionName)
      setAnnotatedUrl(cv.toDataURL('image/png'))
      startHeatJob(file, rep)
    } catch (e) {
      setRunError(e.message)
    } finally {
      setPredicting(false)
      setPredictStarted(null)
    }
  }

  // Embedding upload (.json / .npy): same trust report, no image, no heatmap.
  async function predictEmbedding(embedding, image_id, label) {
    heatToken.current += 1
    setRunError('')
    try {
      setHeat(null)
      setHeatState(null)
      setHeatProgress(null)
      setAnnotatedUrl(null)
      setHeatUrl(null)
      const rep = await api('/predict', { embedding, image_id })
      openCaseId.current = image_id
      setReport(rep)
      await loadNear(embedding)
      setTruth(label)
      setUpload({ embedding, image_id: image_id.slice(0, 100) })
    } catch (e) {
      setRunError(e.message)
      throw e
    }
  }

  // Open a batch case in the Analyze view.
  async function openBatchCase(c) {
    if (!c || !c.report) return
    heatToken.current += 1
    const rep = c.report
    openCaseId.current = 'image:' + c.name
    setReport(rep)
    setTruth(null)
    setUpload({ embedding: c.embedding, image_id: 'image:' + c.name })
    setNear(null)
    setAnnotatedUrl(null)
    setHeatUrl(null)
    setHeat(null)
    setHeatState(null)
    setHeatProgress(null)
    await loadNear(c.embedding)
    const cv = await buildAnnotatedCanvas(c.file, rep, null, className, decisionName)
    setAnnotatedUrl(cv.toDataURL('image/png'))
    if (c.heat) {
      setHeat(c.heat)
      setHeatState('done')
      const hcv = await buildAnnotatedCanvas(c.file, rep, c.heat, className, decisionName)
      setHeatUrl(hcv.toDataURL('image/png'))
    } else {
      startHeatJob(c.file, rep, (hm) => {
        c.heat = hm
        if (openCaseId.current === 'image:' + c.name) {
          setHeat(hm)
          buildAnnotatedCanvas(c.file, rep, hm, className, decisionName).then((hcv) =>
            setHeatUrl(hcv.toDataURL('image/png')),
          )
        }
      })
    }
  }

  return {
    report,
    upload,
    near,
    heat,
    heatState,
    heatProgress,
    heatStarted: heatStarted.current,
    annotatedUrl,
    heatUrl,
    truth,
    predicting,
    predictStarted,
    runError,
    setRunError,
    runImage,
    predictEmbedding,
    openBatchCase,
    resetCase,
  }
}
