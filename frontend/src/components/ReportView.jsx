// The full case report: annotated image, heatmap image, verdict,
// class probabilities, conformal set, the 3D nearest-neighbours card,
// and the trust-signals table. Ported from drawReport() in the
// pre-React index.html.

import { useEffect, useRef } from 'react'
import { COLORS, fmt, pct, tone } from '../lib/format.js'
import { etaLabel } from '../lib/format.js'
import { onSphere, scene3d } from '../lib/scene3d.js'

function Bars({ entries, max, labelOf, show }) {
  return entries.map(([k, v]) => (
    <div className="bar" key={k} title={labelOf(k)}>
      <span>{k.split(' ')[0]}</span>
      <div className="track">
        <div className="fill" style={{ width: `${max ? (v / max) * 100 : 0}%` }} />
      </div>
      <span className="num">{show(v)}</span>
    </div>
  ))
}

function NeighbourCard({ lang, t, near }) {
  const canvasRef = useRef(null)
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || !near) return undefined
    const n = near.neighbours
    const max = Math.max(...n.map((x) => x.distance)) || 1
    const pts = [
      { x: 0, y: 0, z: 0, r: 13, color: '#ffffff' },
      ...n.map((x, i) => {
        const d = onSphere(i, n.length)
        const r = 0.3 + (0.7 * x.distance) / max
        return {
          x: d.x * r,
          y: d.y * r,
          z: d.z * r,
          r: 8,
          color: COLORS[x.class_name],
          label: x.class_name + ' ' + x.distance.toFixed(2),
        }
      }),
    ]
    scene3d(canvas, pts, n.map((_, i) => [0, i + 1]), 0.4)
    return undefined
  }, [near])

  if (!near) return null
  return (
    <div className="card">
      <h2>{t('map')}</h2>
      <div className="mute">{t('mapNote')}</div>
      <canvas
        ref={canvasRef}
        className="scene"
        role="img"
        aria-label={
          t('map') +
          ': ' +
          Object.entries(near.class_counts)
            .map(([k, v]) => t('c')[k] + ' ' + v)
            .join(', ')
        }
      />
      <div className="legend">
        {Object.entries(near.class_counts).map(([k, v]) => (
          <span key={k} className="chip">
            <i style={{ background: COLORS[k] }} />
            {t('c')[k]} × {v}
          </span>
        ))}
      </div>
    </div>
  )
}

export default function ReportView({
  lang,
  t,
  report,
  near,
  truth,
  annotatedUrl,
  heatUrl,
  heat,
  heatState,
  heatProgress,
  heatStarted,
}) {
  if (!report) {
    return (
      <div className="grid" id="result" aria-live="polite" style={{ alignContent: 'start' }}>
        <div className="card empty">{t('empty')}</div>
      </div>
    )
  }
  const r = report
  const d = r.decision
  const heatMethodNote = heat
    ? t('heatMethod') + (heat.method === 'embedding_shift' ? ' (' + t('heatShift') + ')' : '')
    : ''
  return (
    <div className="grid" id="result" aria-live="polite" style={{ alignContent: 'start' }}>
      {annotatedUrl && (
        <div className="card">
          <h2>{t('verdictTitle')}</h2>
          <img className="annotated" src={annotatedUrl} alt={t('verdictTitle')} />
          {heatState === 'computing' && (
            <div style={{ marginTop: 8 }}>
              <div className="prog">
                <div
                  className="fill"
                  style={{
                    width: heatProgress
                      ? `${Math.max(0, Math.min(1, heatProgress.done / heatProgress.total)) * 100}%`
                      : '0%',
                  }}
                />
              </div>
              <div className="proglabel">
                {t('heatComputing')}
                {heatProgress
                  ? ` ${heatProgress.done}/${heatProgress.total}` +
                    (heatStarted ? ' · ' + etaLabel(t, heatStarted, heatProgress.done, heatProgress.total) : '')
                  : ''}
              </div>
            </div>
          )}
          {heatState === 'failed' && (
            <div className="mute" style={{ marginTop: 8 }}>
              {t('heatFail')}
            </div>
          )}
        </div>
      )}
      {heatUrl && (
        <div className="card">
          <h2>{t('heatTitle')}</h2>
          <img className="annotated" src={heatUrl} alt={t('heatTitle')} />
          {heatMethodNote && (
            <div className="mute" style={{ marginTop: 8 }}>
              {heatMethodNote}
            </div>
          )}
        </div>
      )}
      <div className={'card verdict ' + tone(d)}>
        <div>
          <div className="mute">{t('pred')}</div>
          <div className="big">{t('c')[r.predicted_class]}</div>
          <div className="mute">
            <span className="num">{r.predicted_class}</span>
            {r.image_id ? ' · ' : ''}
            {r.image_id ? <span className="num">{r.image_id}</span> : null}
          </div>
          {truth && (
            <div className={truth === r.predicted_class ? 'ok' : 'bad'}>
              {`${t('truth')}: ${t('c')[truth]} — ${t(truth === r.predicted_class ? 'correct' : 'wrong')}`}
            </div>
          )}
        </div>
        <div>
          <div className="mute">{t('conf')}</div>
          <div className="big num">{pct(r.calibrated_confidence)}</div>
        </div>
        <div>
          <div className="big">{t('d')[d] || d}</div>
          <div>{t(r.human_review ? 'review' : 'noReview')}</div>
        </div>
      </div>
      <div className="grid half">
        <div className="card">
          <h2>{t('probs')}</h2>
          <Bars
            entries={Object.entries(r.probabilities).sort((a, b) => b[1] - a[1])}
            max={1}
            labelOf={(k) => t('c')[k]}
            show={pct}
          />
        </div>
        <div className="card">
          <h2>{t('conformal')}</h2>
          <div className="mute">
            {t('confNote')} <span className="num">{r.conformal.alpha}</span>
          </div>
          <div className="set">
            {r.conformal.set.map((c) => (
              <span key={c} className="chip">
                {t('c')[c]}
              </span>
            ))}
          </div>
          <div className="mute">
            {t('latency')}: <span className="num">{r.latency_ms.total_ms.toFixed(1) + ' ms'}</span>
          </div>
        </div>
      </div>
      {near && <NeighbourCard lang={lang} t={t} near={near} />}
      <div className="card scroll">
        <h2>{t('signals')}</h2>
        <table>
          <thead>
            <tr>
              {['signal', 'value', 'thr', 'state'].map((k) => (
                <th key={k}>{t(k)}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {Object.keys(r.signals).map((s) => (
              <tr key={s}>
                <td>
                  <span className="num">{s}</span>
                </td>
                <td>
                  <span className="num">{fmt(r.signals[s])}</span>
                </td>
                <td>
                  <span className="num">
                    {(['conf', 'margin'].includes(s) ? '< ' : '> ') + fmt(r.signal_thresholds[s])}
                  </span>
                </td>
                <td className={r.signal_flags[s] ? 'bad' : 'ok'}>
                  {t(r.signal_flags[s] ? 'flag' : 'pass')}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}
