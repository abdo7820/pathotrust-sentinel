// Small canvas 3D for the nearest-neighbours card: rotate, project with
// perspective, paint far to near. Ported verbatim from index.html
// (the pre-React UI), so the neighbour view looks and behaves the same.

export const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches

export function scene3d(canvas, points, links, size) {
  let ry = 0.6
  let rx = -0.35
  let drag = null
  let seen = false
  canvas.onpointerdown = (e) => {
    drag = [e.clientX, e.clientY]
    canvas.setPointerCapture(e.pointerId)
  }
  canvas.onpointerup = canvas.onpointercancel = () => {
    drag = null
  }
  canvas.onpointermove = (e) => {
    if (!drag) return
    ry += (e.clientX - drag[0]) * 0.01
    rx = Math.max(-1.2, Math.min(1.2, rx + (e.clientY - drag[1]) * 0.01))
    drag = [e.clientX, e.clientY]
    if (still) paint()
  }
  function paint() {
    const w = canvas.clientWidth
    const h = canvas.clientHeight
    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    if (!w) return
    if (canvas.width !== Math.round(w * dpr)) {
      canvas.width = Math.round(w * dpr)
      canvas.height = Math.round(h * dpr)
    }
    const c = canvas.getContext('2d')
    c.setTransform(dpr, 0, 0, dpr, 0, 0)
    c.clearRect(0, 0, w, h)
    const R = Math.min(w, h) * size
    const P = points.map((p) => {
      const x = p.x * Math.cos(ry) + p.z * Math.sin(ry)
      const z = -p.x * Math.sin(ry) + p.z * Math.cos(ry)
      const y = p.y * Math.cos(rx) - z * Math.sin(rx)
      const z2 = p.y * Math.sin(rx) + z * Math.cos(rx)
      const k = 3 / (3 + z2)
      return { ...p, sx: w / 2 + x * R * k, sy: h / 2 + y * R * k, k, d: z2 }
    })
    for (const [a, b] of links) {
      c.strokeStyle = `rgba(130,160,255,${0.08 + 0.12 * ((P[a].k + P[b].k) / 2)})`
      c.beginPath()
      c.moveTo(P[a].sx, P[a].sy)
      c.lineTo(P[b].sx, P[b].sy)
      c.stroke()
    }
    for (const p of [...P].sort((a, b) => b.d - a.d)) {
      const r = p.r * p.k * p.k
      const g = c.createRadialGradient(p.sx - r * 0.35, p.sy - r * 0.35, r * 0.1, p.sx, p.sy, r)
      g.addColorStop(0, '#fff')
      g.addColorStop(0.35, p.color)
      g.addColorStop(1, 'rgba(10,14,40,.9)')
      c.fillStyle = g
      c.beginPath()
      c.arc(p.sx, p.sy, r, 0, 7)
      c.fill()
      if (p.label) {
        c.fillStyle = '#eef2ff'
        c.font = '11px system-ui'
        c.textAlign = 'center'
        c.fillText(p.label, p.sx, p.sy - r - 4)
      }
    }
  }
  ;(function loop() {
    if (canvas.isConnected) {
      seen = true
      if (!drag && !still) ry += 0.003
      paint()
    } else if (seen) {
      return
    }
    if (!still || !seen) requestAnimationFrame(loop)
  })()
}

export const onSphere = (i, n) => {
  const y = 1 - (2 * (i + 0.5)) / n
  const r = Math.sqrt(1 - y * y)
  const a = i * 2.39996
  return { x: Math.cos(a) * r, y, z: Math.sin(a) * r }
}
