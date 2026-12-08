// Batch review: upload several tile images, run them one by one, and
// open any case in the Analyze view (with its heatmap loading on
// demand). Ported from the pre-React index.html (stageBatchFiles /
// runAll / drawBatch / openBatchCase).

import { useEffect, useRef, useState } from 'react'
import { postBytes } from '../api.js'
import { etaLabel, pct, tone } from '../lib/format.js'

export default function Batch({ lang, t, caseHook }) {
  const [batchFiles, setBatchFiles] = useState([])
  const [batchCases, setBatchCases] = useState([])
  const [batchRunning, setBatchRunning] = useState(false)
  const [batchErr, setBatchErr] = useState('')
  const [prog, setProg] = useState(null) // {done, total, started}
  const [over, setOver] = useState(false)
  const inputRef = useRef(null)

  useEffect(() => {
    if (!prog) return undefined
    const id = setInterval(() => setProg((p) => (p ? { ...p } : p)), 500)
    return () => clearInterval(id)
  }, [prog !== null])

  function stageBatchFiles(files) {
    const next = [...batchFiles]
    for (const f of files || []) {
      if (f && f.type.startsWith('image/')) next.push(f)
    }
    setBatchFiles(next)
  }

  async function runAll() {
    if (batchRunning || !batchFiles.length) return
    setBatchRunning(true)
    setBatchErr('')
    const started = Date.now()
    const cases = batchFiles.map((f) => ({
      file: f,
      name: f.name,
      thumb: URL.createObjectURL(f),
      report: null,
      embedding: null,
      error: null,
      heat: null,
    }))
    setBatchCases(cases)
    setProg({ done: 0, total: cases.length, started })
    for (let i = 0; i < cases.length; i++) {
      const c = cases[i]
      setProg({ done: i, total: cases.length, started })
      try {
        const j = await postBytes('/predict_image', c.file)
        c.report = j.report
        c.embedding = j.embedding
      } catch (e) {
        c.error = e.message
      }
      setBatchCases([...cases])
      setProg({ done: i + 1, total: cases.length, started })
    }
    setProg(null)
    setBatchRunning(false)
  }

  function openCase(i) {
    const c = batchCases[i]
    if (!c || !c.report) return
    caseHook.openBatchCase(c)
    document.getElementById('one') &&
      document.getElementById('one').scrollIntoView({ behavior: 'smooth', block: 'start' })
  }

  const done = batchCases.filter((c) => c.report || c.error).length
  const rev = batchCases.filter((c) => c.report && c.report.human_review).length
  const ok = batchCases.filter((c) => c.report).length

  return (
    <section id="batch" className="grid">
      <div className="card">
        <h2>{t('batchTitle')}</h2>
        <p className="mute">{t('batchHint')}</p>
        <label
          className={'drop' + (over ? ' over' : '')}
          id="batchDrop"
          tabIndex={0}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault()
              inputRef.current && inputRef.current.click()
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
            stageBatchFiles(e.dataTransfer.files)
          }}
        >
          <b>{t('batchDrop')}</b>
          <span className="mute" id="batchCount">
            {batchFiles.length ? batchFiles.length + ' ' + t('files') : ''}
          </span>
          <input
            type="file"
            id="batchFiles"
            ref={inputRef}
            accept="image/png,image/jpeg,image/tiff,image/webp"
            multiple
            hidden
            onChange={(e) => {
              stageBatchFiles(e.target.files)
              e.target.value = ''
            }}
          />
        </label>
        <button
          className="primary"
          id="runAll"
          style={{ width: '100%' }}
          disabled={!batchFiles.length || batchRunning}
          onClick={runAll}
        >
          {t('runAll')}
        </button>
        <div className="err" id="batchErr" role="alert">
          {batchErr}
        </div>
        <div className="mute" id="batchProg" style={{ marginTop: 8 }}>
          {prog && (
            <div>
              <div className="prog">
                <div
                  className="fill"
                  style={{ width: `${Math.max(0, Math.min(1, prog.done / prog.total)) * 100}%` }}
                />
              </div>
              <div className="proglabel">
                {`${t('analysing')} ${prog.done}/${prog.total}` +
                  (prog.done
                    ? ' · ' + etaLabel(t, prog.started, prog.done, prog.total)
                    : '')}
              </div>
            </div>
          )}
        </div>
      </div>
      <div className="grid" id="batchOut">
        {!batchCases.length ? (
          <div className="card empty">{t('batchEmpty')}</div>
        ) : (
          <>
            <div className="grid four">
              <div className="card stat">
                <div className="mute">{t('total')}</div>
                <div className="big num">{batchCases.length}</div>
              </div>
              <div className="card stat">
                <div className="mute">{t('done')}</div>
                <div className="big num">{done}</div>
              </div>
              <div className="card stat">
                <div className="mute">{t('needReview')}</div>
                <div className="big num warn">{rev}</div>
              </div>
              <div className="card stat">
                <div className="mute">{t('reliable')}</div>
                <div className="big num ok">{ok - rev}</div>
              </div>
            </div>
            <div className="card scroll">
              <table>
                <thead>
                  <tr>
                    <th>{t('thumb')}</th>
                    <th>{t('pred')}</th>
                    <th>{t('conf')}</th>
                    <th>{t('decision')}</th>
                    <th>{t('rev')}</th>
                    <th />
                  </tr>
                </thead>
                <tbody>
                  {batchCases.map((c, i) => (
                    <tr key={c.name + i}>
                      <td>
                        <img
                          src={c.thumb}
                          alt={c.name}
                          style={{
                            width: 96,
                            height: 96,
                            objectFit: 'cover',
                            borderRadius: 8,
                            border: '1px solid var(--line)',
                            display: 'block',
                          }}
                        />
                      </td>
                      <td>{c.report ? t('c')[c.report.predicted_class] : '—'}</td>
                      <td>
                        {c.report ? (
                          <span className="num">{pct(c.report.calibrated_confidence)}</span>
                        ) : (
                          '—'
                        )}
                      </td>
                      <td className={c.report ? tone(c.report.decision) : ''}>
                        {c.report ? t('d')[c.report.decision] || c.report.decision : c.error || '…'}
                      </td>
                      <td>{c.report ? (c.report.human_review ? '✓' : '—') : '—'}</td>
                      <td>
                        {c.report && (
                          <button type="button" onClick={() => openCase(i)}>
                            {t('openCase')}
                          </button>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
      </div>
    </section>
  )
}
