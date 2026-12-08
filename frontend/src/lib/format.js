// Shared formatting helpers + constants, ported from index.html.

export const COLORS = {
  ADI: '#facc15',
  BACK: '#cbd5e1',
  DEB: '#a78bfa',
  LYM: '#38bdf8',
  MUC: '#2dd4bf',
  MUS: '#fb7185',
  NORM: '#4ade80',
  STR: '#fb923c',
  TUM: '#f43f5e',
}

export const CLASSES = ['ADI', 'BACK', 'DEB', 'LYM', 'MUC', 'MUS', 'NORM', 'STR', 'TUM']

// Snapshot KPIs: production evaluation on CRC-VAL (7,180 tiles).
// Same numbers the old UI showed; the live card comes from /metrics.
export const KPI_SNAP = {
  acc_crcval: 0.9439,
  acc_val: 0.9987,
  rev_crcval: 0.3664,
  rev_val: 0.0301,
  caught_crcval: [402, 403],
  caught_val: [13, 13],
  ece_crcval: 0.03692,
  knn_auroc: 0.886,
  alerts_crcval: '28/28',
  false_alarm_val: '1/39',
}

export const tone = (d) =>
  d === 'Reliable Prediction' ? 'ok' : d === 'Uncertain Prediction' ? 'warn' : 'bad'

export const pct = (v) => (v == null ? '—' : (v * 100).toFixed(1) + '%')

export const fmt = (v) =>
  v !== 0 && Math.abs(v) < 0.001 ? v.toExponential(2) : Number(v).toFixed(4)

export function etaText(started, done, total) {
  if (!started || !done || done <= 0) return ''
  const spent = (Date.now() - started) / 1000
  const left = Math.max(0, Math.round(((total - done) / (done / spent)) || 0))
  return left
}

export function etaLabel(t, started, done, total) {
  const left = etaText(started, done, total)
  if (left === '') return ''
  return left < 60
    ? t('etaS').replace('{n}', left)
    : t('etaM').replace('{n}', Math.max(1, Math.round(left / 60)))
}
