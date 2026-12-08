// Live overview — Command Center console layout. Big KPI tiles
// first (the Key figures), then the 3D embedding cloud with a
// system-health + drift rail, then class distribution, per-class
// F1, review gauge and the live activity feed, then "What we built".
// All numbers come from real data — the CRC-VAL snapshot file or
// the live /metrics — never invented. The live feed shows only
// values the server actually reports (no fake log lines).

import { lazy, Suspense, useEffect, useState } from 'react'
import { KPI_SNAP, pct, tone } from '../lib/format.js'
import { F1Bars, ClassDonut, ReviewGauge } from './Charts.jsx'

const Cloud3D = lazy(() => import('./Cloud3D.jsx'))

function CompareBars({ label, val, crcval, format, threshold }) {
  const max = Math.max(val, crcval, threshold || 0)
  const rows = [
    ['val', val, false],
    ['CRC', crcval, true],
  ]
  return (
    <div style={{ marginTop: 8 }}>
      <div className="mute" style={{ fontSize: 12 }}>
        {label}
        {threshold != null ? ` · threshold ${format(threshold)}` : ''}
      </div>
      {rows.map(([name, v, hot]) => (
        <div className="bar" key={name}>
          <span>{name}</span>
          <div className="track">
            <div
              className={'fill' + (hot ? ' amber' : '')}
              style={{ width: `${max ? (v / max) * 100 : 0}%` }}
            />
          </div>
          <span className="num">{format(v)}</span>
        </div>
      ))}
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
    {
      label: t('kpiModel'),
      value: model || '—',
      sub: 'pathotrust-v3-production-1.0.0',
      tone: 'cyan',
      small: true,
    },
    {
      label: t('kpiStatus'),
      value: t(online ? 'online' : 'offline'),
      sub: '',
      tone: online ? 'green' : 'amber',
    },
    {
      label: t('kpiAcc'),
      value: pct(KPI_SNAP.acc_crcval),
      sub: 'val ' + pct(KPI_SNAP.acc_val) + ' · ' + t('optimistic'),
      tone: 'cyan',
    },
    {
      label: t('kpiReview'),
      value: pct(KPI_SNAP.rev_crcval),
      sub: 'val ' + pct(KPI_SNAP.rev_val) + ' · ' + t('optimistic'),
      tone: 'amber',
    },
    {
      label: t('kpiCaught'),
      value: KPI_SNAP.caught_crcval[0] + ' / ' + KPI_SNAP.caught_crcval[1],
      sub: 'CRC-VAL · val ' + KPI_SNAP.caught_val[0] + ' / ' + KPI_SNAP.caught_val[1],
      tone: 'cyan',
    },
    { label: t('kpiEce'), value: KPI_SNAP.ece_crcval.toFixed(4), sub: 'CRC-VAL', tone: 'amber' },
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
      tone: 'amber',
    },
    {
      label: t('kpiLive'),
      value: live ? String(live.n) : '—',
      sub: live
        ? t('rate') + ': ' + pct(live.rate) + ' · ' + t('drift') + ': ' + pct(live.drift)
        : t('noData'),
      tone: 'cyan',
    },
  ]

  const topClass = mon
    ? Object.entries(mon.class_histogram || {}).sort((a, b) => b[1] - a[1])[0]
    : null

  return (
    <section id="dash">
      {/* Key figures as the console's top KPI strip. */}
      <div className="grid four" id="dashKpi">
        {kpiCards.map((c) => (
          <div key={c.label} className={'card kpi accent-' + c.tone}>
            <div className="k-label">{c.label}</div>
            <div className={'k-val num ' + c.tone + (c.small ? ' small' : '')}>{c.value}</div>
            {c.sub ? <div className="k-sub">{c.sub}</div> : null}
          </div>
        ))}
      </div>
      <div className="mute" style={{ marginTop: 8 }}>
        {t('kpiNote')}
      </div>

      <div className="cc-grid" style={{ marginTop: 12 }}>
        <div className="card span8" id="monCard">
          <div className="panel-head">
            <h2 data-t="mon3d" style={{ margin: 0 }}>
              {t('mon3d')}
            </h2>
            <a
              href="/static/dashboard-3d.html"
              target="_blank"
              rel="noopener"
              style={{ color: 'var(--acc)' }}
            >
              {t('openFull')}
            </a>
          </div>
          <div className="mute" style={{ margin: '0 0 12px' }}>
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

        <div className="span4 grid">
          <div className="card accent-cyan">
            <div className="panel-head">
              <h2 style={{ margin: 0 }}>{t('sysHealth')}</h2>
            </div>
            <div className="sysrow">
              <span className="k">{t('kpiModel')}</span>
              <span className="v">{model || '—'}</span>
            </div>
            <div className="sysrow">
              <span className="k">{t('kpiStatus')}</span>
              <span className="v" style={{ color: online ? 'var(--ok)' : 'var(--bad)' }}>
                {t(online ? 'online' : 'offline')}
              </span>
            </div>
            <div className="sysrow">
              <span className="k">{t('count')}</span>
              <span className="v num">{mon ? mon.n_predictions : '—'}</span>
            </div>
            <div className="sysrow">
              <span className="k">{t('p95')}</span>
              <span className="v num">
                {mon && mon.latency_ms.p95 != null ? mon.latency_ms.p95.toFixed(1) + ' ms' : '—'}
              </span>
            </div>
          </div>

          {data && (
            <div className="card accent-amber">
              <div className="panel-head">
                <h2 style={{ margin: 0 }}>{t('driftTitle')}</h2>
                <span className="mute">KNN AUROC</span>
              </div>
              <div className="kpi">
                <div className="k-val amber num">
                  {data.drift.knn_auroc_val_vs_crcval.toFixed(3)}
                </div>
                <div className="k-sub">
                  {t('alerts')} {data.drift.batch_alerts_crcval} CRC-VAL · {t('falseAlarm')}{' '}
                  {data.drift.batch_false_alarm_val} val
                </div>
              </div>
              <CompareBars
                label={t('tvMedian')}
                val={data.drift.tv_median_val}
                crcval={data.drift.tv_median_crcval}
                format={(v) => v.toFixed(4)}
                threshold={data.drift.tv_threshold}
              />
              <CompareBars
                label={t('reviewMedian')}
                val={data.drift.review_rate_median_val}
                crcval={data.drift.review_rate_median_crcval}
                format={(v) => pct(v)}
                threshold={data.drift.review_rate_threshold}
              />
              <div className="sysrow" style={{ marginTop: 8 }}>
                <span className="k">Fréchet</span>
                <span className="v num">
                  {data.drift.frechet_crcval_vs_val} vs {data.drift.frechet_reference}
                </span>
              </div>
              <div className="sysrow">
                <span className="k">MMD</span>
                <span className="v num">
                  {data.drift.mmd_crcval_vs_val} vs {data.drift.mmd_reference}
                </span>
              </div>
            </div>
          )}
        </div>
      </div>

      {data && (
        <div className="cc-grid" style={{ marginTop: 12 }}>
          <div className="card span6">
            <div className="panel-head">
              <h2 style={{ margin: 0 }}>{t('classDist')}</h2>
            </div>
            <ClassDonut data={data} lang={lang} t={t} />
          </div>
          <div className="card span6">
            <div className="panel-head">
              <h2 style={{ margin: 0 }}>{t('f1Title')}</h2>
            </div>
            <F1Bars data={data} lang={lang} t={t} />
          </div>
          <div className="card span6">
            <div className="panel-head">
              <h2 style={{ margin: 0 }}>{t('reviewGaugeT')}</h2>
            </div>
            <ReviewGauge data={data} lang={lang} />
          </div>
          <div className="card span6" id="monOut">
            <div className="panel-head">
              <h2 style={{ margin: 0 }}>{t('liveFeed')}</h2>
              <button id="refresh" onClick={onRefresh}>
                {t('refresh')}
              </button>
            </div>
            {mon ? (
              <div className="feed">
                <div className="feedline">
                  <span className="k">{t('count')}</span>
                  <span className="v num">{mon.n_predictions}</span>
                </div>
                <div className="feedline">
                  <span className="k">{t('rate')}</span>
                  <span className="v num">
                    {mon.n_predictions ? pct(mon.human_review_rate) : '—'}
                  </span>
                </div>
                <div className="feedline">
                  <span className="k">{t('drift')}</span>
                  <span className="v num">{pct(mon.drift_flagged_rate)}</span>
                </div>
                <div className="feedline">
                  <span className="k">{t('p95')}</span>
                  <span className="v num">
                    {mon.latency_ms.p95 == null ? '—' : mon.latency_ms.p95.toFixed(1) + ' ms'}
                  </span>
                </div>
                {Object.entries(mon.per_decision_counts).map(([k, v]) => (
                  <div className="feedline" key={k}>
                    <span className={'k ' + tone(k)}>{t('d')[k]}</span>
                    <span className="v num">{v}</span>
                  </div>
                ))}
                {topClass && (
                  <div className="feedline">
                    <span className="k">{t('topClass')}</span>
                    <span className="v num">
                      {t('c')[topClass[0]]} × {topClass[1]}
                    </span>
                  </div>
                )}
              </div>
            ) : (
              <div className="empty">{t('noData')}</div>
            )}
            <div className="mute" style={{ marginTop: 10 }}>
              {t('monNote')}
            </div>
            <div className="err" id="monErr" role="alert">
              {monErr || ''}
            </div>
          </div>
        </div>
      )}

      <div className="card" style={{ marginTop: 12 }}>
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
    </section>
  )
}
