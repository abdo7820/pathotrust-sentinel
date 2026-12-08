// 2D charts for the Live overview — all from the same real
// dashboard-data.json (CRC-VAL snapshot) as the 3D cloud.

import { COLORS, CLASSES, pct } from '../lib/format.js'

// Per-class F1 bars (reproduction ensemble #2 — labelled as such).
export function F1Bars({ data, lang, t }) {
  const f1 = data.per_class_f1_reproduction
  return (
    <div>
      {CLASSES.map((cls) => (
        <div className="bar" key={cls} title={t('c')[cls]}>
          <span>{cls}</span>
          <div className="track">
            <div
              className="fill"
              style={{ width: `${f1[cls] * 100}%`, background: COLORS[cls] }}
            />
          </div>
          <span className="num">{f1[cls].toFixed(3)}</span>
        </div>
      ))}
      <p className="mute" style={{ fontSize: 12, marginTop: 6 }}>
        {lang === 'ar'
          ? 'مجموعة إعادة الإنتاج (#2) — ليست أرقام v2 المجمّدة.'
          : 'Reproduction ensemble (#2) — not the frozen v2 numbers.'}
      </p>
    </div>
  )
}

// Class distribution donut (SVG) — CRC-VAL counts, total 7,180.
export function ClassDonut({ data, lang, t }) {
  const counts = data.class_counts_crcval
  const total = Object.values(counts).reduce((a, b) => a + b, 0)
  const R = 70
  const C = 2 * Math.PI * R
  let offset = 0
  const segs = CLASSES.map((cls) => {
    const frac = counts[cls] / total
    const seg = { cls, frac, dash: frac * C, off: offset }
    offset += frac * C
    return seg
  })
  return (
    <div style={{ display: 'flex', gap: 16, alignItems: 'center', flexWrap: 'wrap' }}>
      <svg width="170" height="170" viewBox="0 0 170 170" role="img" aria-label="class mix">
        <circle cx="85" cy="85" r={R} fill="none" stroke="#ffffff10" strokeWidth="22" />
        {segs.map((s) => (
          <circle
            key={s.cls}
            cx="85"
            cy="85"
            r={R}
            fill="none"
            stroke={COLORS[s.cls]}
            strokeWidth="22"
            strokeDasharray={`${s.dash} ${C - s.dash}`}
            strokeDashoffset={-s.off}
            transform="rotate(-90 85 85)"
          >
            <title>
              {t('c')[s.cls]}: {counts[s.cls]} ({(s.frac * 100).toFixed(1)}%)
            </title>
          </circle>
        ))}
        <text x="85" y="80" textAnchor="middle" fill="#eef2ff" fontSize="22" fontWeight="800">
          {total.toLocaleString('en-US')}
        </text>
        <text x="85" y="102" textAnchor="middle" fill="#9aa8cf" fontSize="11">
          {lang === 'ar' ? 'صورة' : 'tiles'}
        </text>
      </svg>
      <div className="legend" style={{ marginTop: 0 }}>
        {CLASSES.map((cls) => (
          <span key={cls} className="chip">
            <i style={{ background: COLORS[cls] }} />
            {t('c')[cls]} × {counts[cls]}
          </span>
        ))}
      </div>
    </div>
  )
}

// Review-rate gauge (SVG arc): production CRC-VAL 36.64% vs val 3.01%.
export function ReviewGauge({ data, lang }) {
  const v = data.kpi_production_crcval.review_rate
  const val = data.kpi_production_val.review_rate
  const R = 70
  const arc = (frac) => {
    const a = Math.PI * (1 - frac)
    const x = 85 + R * Math.cos(a)
    const y = 95 - R * Math.sin(a)
    return { x, y }
  }
  const end = arc(v)
  const large = v > 0.5 ? 1 : 0
  return (
    <div style={{ display: 'flex', gap: 16, alignItems: 'center', flexWrap: 'wrap' }}>
      <svg width="170" height="110" viewBox="0 0 170 110" role="img" aria-label="review rate">
        <path d="M 15 95 A 70 70 0 0 1 155 95" fill="none" stroke="#ffffff10" strokeWidth="18" />
        <path
          d={`M 15 95 A 70 70 0 0 1 ${end.x} ${end.y}`}
          fill="none"
          stroke="#ffbe55"
          strokeWidth="18"
          strokeLinecap="round"
          large-arc-flag={large}
        />
        <text x="85" y="88" textAnchor="middle" fill="#eef2ff" fontSize="24" fontWeight="800">
          {(v * 100).toFixed(1)}%
        </text>
        <text x="85" y="106" textAnchor="middle" fill="#9aa8cf" fontSize="11">
          CRC-VAL
        </text>
      </svg>
      <div>
        <div>
          {lang === 'ar' ? 'المراجعة على CRC-VAL' : 'Review rate on CRC-VAL'}:{' '}
          <b className="num">{pct(v)}</b>
        </div>
        <div className="mute">
          {lang === 'ar' ? 'على التحقق' : 'On validation'}: <span className="num">{pct(val)}</span>{' '}
          · {lang === 'ar' ? 'أخطاء ممسوكة' : 'errors caught'}{' '}
          <span className="num">
            {data.kpi_production_crcval.errors_caught}/{data.kpi_production_crcval.errors}
          </span>
        </div>
        <div className="mute" style={{ fontSize: 12, marginTop: 4 }}>
          {data.kpi_production_crcval.note}
        </div>
      </div>
    </div>
  )
}

// Drift metrics cards (real snapshot values from the same file).
export function DriftCards({ data, lang }) {
  const d = data.drift
  const items = [
    [lang === 'ar' ? 'KNN AUROC' : 'KNN AUROC', d.knn_auroc_val_vs_crcval.toFixed(3)],
    [
      lang === 'ar' ? 'فريشيه' : 'Fréchet',
      `${d.frechet_crcval_vs_val} ${lang === 'ar' ? 'مقابل' : 'vs'} ${d.frechet_reference}`,
    ],
    ['MMD', `${d.mmd_crcval_vs_val} ${lang === 'ar' ? 'مقابل' : 'vs'} ${d.mmd_reference}`],
    [
      lang === 'ar' ? 'تنبيهات الدفعات' : 'Batch alerts',
      `${d.batch_alerts_crcval} CRC-VAL · ${d.batch_false_alarm_val} val`,
    ],
    [
      lang === 'ar' ? 'TV الوسيط' : 'TV median',
      `${d.tv_median_val} val → ${d.tv_median_crcval} CRC-VAL`,
    ],
    [
      lang === 'ar' ? 'نسبة المراجعة الوسيطة' : 'Review-rate median',
      `${(d.review_rate_median_val * 100).toFixed(1)}% val → ${(d.review_rate_median_crcval * 100).toFixed(1)}% CRC-VAL`,
    ],
  ]
  return (
    <div className="grid" style={{ gridTemplateColumns: 'repeat(auto-fit,minmax(180px,1fr))' }}>
      {items.map(([label, value]) => (
        <div key={label} className="card stat" style={{ padding: 14 }}>
          <div className="mute" style={{ fontSize: 12 }}>
            {label}
          </div>
          <div className="big num" style={{ fontSize: 20 }}>
            {value}
          </div>
        </div>
      ))}
    </div>
  )
}
