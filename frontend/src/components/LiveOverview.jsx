// Live overview section: the 3D embedding cloud first, then the live
// /metrics panel, the supporting charts (class donut, per-class F1,
// review gauge, drift) from the same real CRC-VAL snapshot, then
// "What we built" and the Key figures. All numbers come from real
// data — the snapshot file or the live server — never invented.

import { lazy, Suspense, useEffect, useState } from 'react'
import { KPI_SNAP, pct, tone } from '../lib/format.js'
import { F1Bars, ClassDonut, ReviewGauge, DriftCards } from './Charts.jsx'

const Cloud3D = lazy(() => import('./Cloud3D.jsx'))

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

function Stat({ label, value, cls }) {
  return (
    <div className="card stat">
      <div className="mute">{label}</div>
      <div className={'big num ' + (cls || '')}>{String(value)}</div>
    </div>
  )
}

export default function LiveOverview({ lang, t, mon, monErr, onRefresh, online, model }) {
  const [data, setData] = useState(null)
  const [dataErr, setDataErr] = useState(null)

  useEffect(() => {
    let alive = true
    fetch('/data/dashboard-data.json')
      .then((r) => {
        if (!r.ok) throw new Error('HTTP ' + r.status)
        return r.json()
      })
      .then((d) => {
        if (alive) setData(d)
      })
      .catch((e) => {
        if (alive) setDataErr(e.message)
      })
    return () => {
      alive = false
    }
  }, [])

  const live = mon
    ? { n: mon.n_predictions, rate: mon.human_review_rate, drift: mon.drift_flagged_rate }
    : null
  const kpiCards = [
    { label: t('kpiModel'), value: model || '—', sub: 'pathotrust-v3-production-1.0.0' },
    { label: t('kpiStatus'), value: t(online ? 'online' : 'offline'), sub: '', cls: online ? 'ok' : 'bad' },
    {
      label: t('kpiAcc'),
      value: pct(KPI_SNAP.acc_crcval),
      sub: 'val ' + pct(KPI_SNAP.acc_val) + ' · ' + t('optimistic'),
    },
    {
      label: t('kpiReview'),
      value: pct(KPI_SNAP.rev_crcval),
      sub: 'val ' + pct(KPI_SNAP.rev_val) + ' · ' + t('optimistic'),
    },
    {
      label: t('kpiCaught'),
      value: KPI_SNAP.caught_crcval[0] + ' / ' + KPI_SNAP.caught_crcval[1],
      sub: 'CRC-VAL · val ' + KPI_SNAP.caught_val[0] + ' / ' + KPI_SNAP.caught_val[1],
    },
    { label: t('kpiEce'), value: KPI_SNAP.ece_crcval.toFixed(4), sub: 'CRC-VAL' },
    {
      label: t('kpiDrift'),
      value: KPI_SNAP.knn_auroc.toFixed(3),
      sub:
        'KNN AUROC · ' +
        t('alerts') +
        ' ' +
        KPI_SNAP.alerts_crcval +
        ' · ' +
        t('falseAlarm') +
        ' ' +
        KPI_SNAP.false_alarm_val +
        ' val',
    },
    {
      label: t('kpiLive'),
      value: live ? String(live.n) : '—',
      sub: live
        ? t('rate') + ': ' + pct(live.rate) + ' · ' + t('drift') + ': ' + pct(live.drift)
        : t('noData'),
    },
  ]

  return (
    <section id="dash">
      <div className="card" id="monCard">
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            gap: 12,
            flexWrap: 'wrap',
          }}
        >
          <h2 data-t="mon3d" style={{ margin: 0 }}>
            {t('mon3d')}
          </h2>
          <a
            href="/static/dashboard-3d.html"
            target="_blank"
            rel="noopener"
            style={{ color: 'var(--acc2)' }}
          >
            {t('openFull')}
          </a>
        </div>
        <div className="mute" style={{ margin: '6px 0 12px' }}>
          {t('mon3dNote')}
        </div>
        <Suspense
          fallback={
            <div className="cloudWrap">
              <div className="cloudSkeleton" aria-label={t('loading')} />
            </div>
          }
        >
          <Cloud3D lang={lang} t={t} data={data} />
        </Suspense>
        {dataErr && (
          <p className="err" role="alert">
            {dataErr}
          </p>
        )}
      </div>

      <div className="grid" style={{ marginTop: 16 }}>
        <div>
          <button id="refresh" onClick={onRefresh}>
            {t('refresh')}
          </button>{' '}
          <span className="mute">{t('monNote')}</span>
          <div className="err" id="monErr" role="alert">
            {monErr || ''}
          </div>
        </div>
        <div className="grid" id="monOut">
          {mon && (
            <>
              <div className="grid four">
                <Stat label={t('count')} value={mon.n_predictions} />
                <Stat
                  label={t('rate')}
                  value={mon.n_predictions ? pct(mon.human_review_rate) : '—'}
                />
                <Stat
                  label={t('p95')}
                  value={mon.latency_ms.p95 == null ? '—' : mon.latency_ms.p95.toFixed(1)}
                />
                <Stat label={t('drift')} value={pct(mon.drift_flagged_rate)} />
              </div>
              <div className="grid half">
                <div className="card">
                  <h2>{t('decisions')}</h2>
                  <table>
                    <tbody>
                      {Object.entries(mon.per_decision_counts).map(([k, v]) => (
                        <tr key={k}>
                          <td className={tone(k)}>{t('d')[k]}</td>
                          <td>
                            <span className="num">{v}</span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <div className="card">
                  <h2>{t('classes')}</h2>
                  <Bars
                    entries={Object.entries(mon.class_histogram)}
                    max={Math.max(...Object.values(mon.class_histogram))}
                    labelOf={(k) => t('c')[k]}
                    show={(v) => v}
                  />
                </div>
              </div>
            </>
          )}
        </div>

        {data && (
          <div className="grid half">
            <div className="card">
              <h2>
                {lang === 'ar' ? 'توزيع فئات الأنسجة' : 'Tissue class distribution'}
              </h2>
              <ClassDonut data={data} lang={lang} t={t} />
            </div>
            <div className="card">
              <h2>
                {lang === 'ar' ? 'أداء كل فئة (F1)' : 'Per-class F1'}
              </h2>
              <F1Bars data={data} lang={lang} t={t} />
            </div>
            <div className="card">
              <h2>{lang === 'ar' ? 'معدل المراجعة البشرية' : 'Human review rate'}</h2>
              <ReviewGauge data={data} lang={lang} />
            </div>
            <div className="card">
              <h2>{lang === 'ar' ? 'مقاييس الانحراف' : 'Drift metrics'}</h2>
              <DriftCards data={data} lang={lang} />
            </div>
          </div>
        )}

        <div className="card">
          <h2>{t('dashTitle')}</h2>
          <p className="mute">{t('dashIntro')}</p>
          <div className="set" id="dashSteps">
            {t('dashSteps').map((s) => (
              <span key={s} className="chip">
                {s}
              </span>
            ))}
          </div>
          <div className="grid half" style={{ marginTop: 12 }}>
            <div>
              <div className="mute">{t('dashDataT')}</div>
              <div>{t('dashData')}</div>
            </div>
            <div>
              <div className="mute">{t('dashResT')}</div>
              <div>{t('dashRes')}</div>
            </div>
          </div>
        </div>

        <div className="card">
          <h2 style={{ marginBottom: 12 }}>{t('kpiTitle')}</h2>
          <div className="grid four" id="dashKpi">
            {kpiCards.map((c) => (
              <div key={c.label} className="card stat">
                <div className="mute">{c.label}</div>
                <div className={'big num ' + (c.cls || '')} style={{ fontSize: 22 }}>
                  {c.value}
                </div>
                {c.sub ? (
                  <div className="mute" style={{ fontSize: 12 }}>
                    {c.sub}
                  </div>
                ) : null}
              </div>
            ))}
          </div>
          <div className="mute" style={{ marginTop: 10 }}>
            {t('kpiNote')}
          </div>
        </div>
      </div>
    </section>
  )
}
