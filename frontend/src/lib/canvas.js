// Canvas helpers, ported from the pre-React index.html.
// Draw the uploaded image with the occlusion heatmap overlaid on it and
// the verdict marked on the image itself (top strip: class + confidence;
// bottom strip: decision; coloured border — green only when Reliable).
// Same style as the approved annotated case images.

export function parseNpy(buf) {
  const u = new Uint8Array(buf)
  if (u[0] !== 0x93) throw new Error('bad npy')
  const v2 = u[6] > 1
  const dv = new DataView(buf)
  const hl = v2 ? dv.getUint32(8, true) : dv.getUint16(8, true)
  const off = (v2 ? 12 : 10) + hl
  const h = new TextDecoder().decode(u.slice(v2 ? 12 : 10, off))
  const m = h.match(/'descr':\s*'<f([48])'/)
  if (!m) throw new Error('bad npy')
  const A = m[1] === '4' ? Float32Array : Float64Array
  return Array.from(new A(buf.slice(off)))
}

function loadImage(file) {
  return new Promise((res, rej) => {
    const im = new Image()
    im.onload = () => {
      URL.revokeObjectURL(im.src)
      res(im)
    }
    im.onerror = rej
    im.src = URL.createObjectURL(file)
  })
}

// Returns a <canvas> element (caller converts to a data URL for <img>).
export async function buildAnnotatedCanvas(file, rep, hm, className, decisionName) {
  const img = await loadImage(file)
  const scale = Math.min(1, 448 / Math.max(img.naturalWidth, img.naturalHeight))
  const W = Math.max(1, Math.round(img.naturalWidth * scale))
  const H = Math.max(1, Math.round(img.naturalHeight * scale))
  const cv = document.createElement('canvas')
  cv.width = W
  cv.height = H
  cv.className = 'annotated'
  const c = cv.getContext('2d')
  c.drawImage(img, 0, 0, W, H)
  if (hm) {
    const cw = W / hm.grid
    const ch = H / hm.grid
    for (let r = 0; r < hm.grid; r++) {
      for (let col = 0; col < hm.grid; col++) {
        const v = hm.values[r][col]
        if (!(v > 0)) continue
        const a = 0.12 + 0.5 * v
        c.fillStyle = v < 0.5 ? `rgba(251,191,36,${a})` : `rgba(244,63,94,${a})`
        c.fillRect(col * cw, r * ch, cw, ch)
      }
    }
  }
  const strip = Math.max(30, Math.round(H * 0.1))
  c.fillStyle = 'rgba(11,18,32,0.82)'
  c.fillRect(0, 0, W, strip)
  c.fillRect(0, H - strip, W, strip)
  c.strokeStyle = rep.decision === 'Reliable Prediction' ? '#34e0a1' : '#ffbe55'
  c.lineWidth = 6
  c.strokeRect(3, 3, W - 6, H - 6)
  const fs = Math.round(strip * 0.52)
  c.textBaseline = 'middle'
  c.textAlign = 'left'
  c.font = `800 ${fs}px system-ui`
  c.fillStyle = '#ffbe55'
  c.fillText(rep.predicted_class, 12, strip / 2)
  const clsW = c.measureText(rep.predicted_class + ' ').width
  c.fillStyle = '#fff'
  c.font = `700 ${Math.round(fs * 0.92)}px system-ui`
  c.fillText(className(rep.predicted_class), 12 + clsW, strip / 2)
  c.textAlign = 'right'
  c.font = `800 ${fs}px system-ui`
  c.fillStyle = '#fff'
  c.fillText(rep.calibrated_confidence.toFixed(2), W - 12, strip / 2)
  const valW = c.measureText(rep.calibrated_confidence.toFixed(2)).width
  c.font = `500 ${Math.round(fs * 0.62)}px system-ui`
  c.fillStyle = '#9aa8cf'
  c.fillText('conf', W - 12 - valW - 6, strip / 2)
  c.font = `700 ${Math.round(fs * 0.92)}px system-ui`
  c.fillStyle = '#ffbe55'
  c.fillText(decisionName(rep.decision), W - 12, H - strip / 2)
  return cv
}
