// The 3D embedding cloud — the centrepiece of the Live overview.
// Real CRC-VAL data (1,170 stratified points, PCA-3D of Phikon-v2
// embeddings) from /data/dashboard-data.json, rendered with plain
// Three.js: per-class point clouds (correct = small dots, errors =
// larger ringed dots), orbit controls with gentle auto-rotate, a
// By-class / Correct-vs-error colour toggle, class isolation from the
// legend, and a hover tooltip with the case id. Lazy-loaded by
// LiveOverview so the three.js chunk never blocks the first paint.
// If WebGL is unavailable, a 2D fallback (per-class F1 bars + note)
// is shown instead of a blank screen.

import { useEffect, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { COLORS, CLASSES } from '../lib/format.js'
import { F1Bars } from './Charts.jsx'

function dotTexture(ring) {
  const cv = document.createElement('canvas')
  cv.width = cv.height = 64
  const g = cv.getContext('2d')
  if (ring) {
    g.beginPath()
    g.arc(32, 32, 15, 0, Math.PI * 2)
    g.fillStyle = 'rgba(255,255,255,0.95)'
    g.fill()
    g.beginPath()
    g.arc(32, 32, 24, 0, Math.PI * 2)
    g.lineWidth = 6
    g.strokeStyle = 'rgba(255,255,255,0.95)'
    g.stroke()
  } else {
    const grad = g.createRadialGradient(32, 32, 2, 32, 32, 30)
    grad.addColorStop(0, 'rgba(255,255,255,1)')
    grad.addColorStop(0.35, 'rgba(255,255,255,0.9)')
    grad.addColorStop(1, 'rgba(255,255,255,0)')
    g.fillStyle = grad
    g.fillRect(0, 0, 64, 64)
  }
  const t = new THREE.CanvasTexture(cv)
  t.needsUpdate = true
  return t
}

export default function Cloud3D({ lang, t, data }) {
  const mountRef = useRef(null)
  const canvasRef = useRef(null)
  const [failed, setFailed] = useState(null)
  const [mode, setMode] = useState('class')
  const [isolated, setIsolated] = useState(null)
  const [hover, setHover] = useState(null)
  const modeRef = useRef(mode)
  const isolatedRef = useRef(isolated)
  modeRef.current = mode
  isolatedRef.current = isolated

  useEffect(() => {
    if (!data) return undefined
    const canvas = canvasRef.current
    const mount = mountRef.current
    if (!canvas || !mount) return undefined
    let renderer
    try {
      renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true })
    } catch {
      setFailed('WebGL is not available in this browser.')
      return undefined
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
    const scene = new THREE.Scene()
    scene.fog = new THREE.FogExp2(0x070b1c, 0.0075)
    const camera = new THREE.PerspectiveCamera(46, 1, 0.1, 300)
    camera.position.set(13, 9, 19)
    const controls = new OrbitControls(camera, canvas)
    controls.enableDamping = true
    controls.dampingFactor = 0.06
    controls.minDistance = 7
    controls.maxDistance = 55
    controls.autoRotate = true
    controls.autoRotateSpeed = 0.5
    let resumeTimer = 0
    controls.addEventListener('start', () => {
      controls.autoRotate = false
      window.clearTimeout(resumeTimer)
    })
    controls.addEventListener('end', () => {
      resumeTimer = window.setTimeout(() => {
        controls.autoRotate = true
      }, 3000)
    })

    scene.add(new THREE.AmbientLight(0xbfd0ff, 0.75))
    const key = new THREE.DirectionalLight(0xffffff, 1.5)
    key.position.set(6, 12, 8)
    scene.add(key)
    const rim = new THREE.PointLight(0x8b5cf6, 60, 80)
    rim.position.set(-10, 4, -8)
    scene.add(rim)
    const fill = new THREE.PointLight(0x22d3ee, 30, 80)
    fill.position.set(10, -4, 6)
    scene.add(fill)

    const group = new THREE.Group()
    scene.add(group)
    group.add(
      new THREE.LineSegments(
        new THREE.EdgesGeometry(new THREE.BoxGeometry(20.6, 20.6, 20.6)),
        new THREE.LineBasicMaterial({ color: 0x3d4a85, transparent: true, opacity: 0.35 }),
      ),
    )

    const texDot = dotTexture(false)
    const texRing = dotTexture(true)
    const byClass = {}
    const raycastTargets = []
    CLASSES.forEach((cls) => {
      const okList = []
      const errList = []
      data.points.forEach((p) => {
        if (p.cls === cls) (p.ok ? okList : errList).push(p)
      })
      function build(list, isErr) {
        const pos = new Float32Array(list.length * 3)
        list.forEach((p, i) => {
          pos[i * 3] = p.x
          pos[i * 3 + 1] = p.y
          pos[i * 3 + 2] = p.z
        })
        const geo = new THREE.BufferGeometry()
        geo.setAttribute('position', new THREE.BufferAttribute(pos, 3))
        const mat = new THREE.PointsMaterial({
          size: isErr ? 1.05 : 0.5,
          map: isErr ? texRing : texDot,
          transparent: true,
          depthWrite: false,
          color: new THREE.Color(COLORS[cls]),
          sizeAttenuation: true,
          opacity: 0.95,
        })
        const pts = new THREE.Points(geo, mat)
        pts.userData = { cls, list, isErr }
        group.add(pts)
        raycastTargets.push(pts)
        return pts
      }
      byClass[cls] = { ok: build(okList, false), err: build(errList, true), okN: okList.length, errN: errList.length }
    })

    function applyColors() {
      CLASSES.forEach((cls) => {
        const okC = modeRef.current === 'class' ? COLORS[cls] : '#2dd4a7'
        const erC = modeRef.current === 'class' ? COLORS[cls] : '#fb4d6d'
        byClass[cls].ok.material.color.set(okC)
        byClass[cls].err.material.color.set(erC)
      })
    }
    function applyVisibility() {
      CLASSES.forEach((cls) => {
        const vis = !isolatedRef.current || isolatedRef.current === cls
        byClass[cls].ok.visible = vis
        byClass[cls].err.visible = vis
      })
    }
    applyColors()
    applyVisibility()

    const raycaster = new THREE.Raycaster()
    raycaster.params.Points.threshold = 0.6
    const ndc = new THREE.Vector2()
    let hoverId = null
    function onMove(e) {
      const rect = canvas.getBoundingClientRect()
      ndc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1
      ndc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1
      raycaster.setFromCamera(ndc, camera)
      const hits = raycaster.intersectObjects(raycastTargets, false)
      if (!hits.length) {
        if (hoverId !== null) {
          hoverId = null
          setHover(null)
        }
        return
      }
      const hit = hits[0]
      const rec = hit.object.userData.list[hit.index]
      if (!rec || hoverId === rec.id) return
      hoverId = rec.id
      setHover({
        id: rec.id,
        cls: rec.cls,
        pred: rec.pred,
        ok: rec.ok,
        x: e.clientX - rect.left,
        y: e.clientY - rect.top,
      })
    }
    function onLeave() {
      hoverId = null
      setHover(null)
    }
    canvas.addEventListener('pointermove', onMove)
    canvas.addEventListener('pointerleave', onLeave)

    function resize() {
      const w = mount.clientWidth
      const h = mount.clientHeight
      if (!w || !h) return
      renderer.setSize(w, h, false)
      camera.aspect = w / h
      camera.updateProjectionMatrix()
    }
    resize()
    const ro = new ResizeObserver(resize)
    ro.observe(mount)

    const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    let raf = 0
    let alive = true
    function frame() {
      if (!alive) return
      controls.update()
      renderer.render(scene, camera)
      if (!still) raf = requestAnimationFrame(frame)
    }
    raf = requestAnimationFrame(frame)

    // Re-apply colours/visibility when React state changes.
    const apply = () => {
      applyColors()
      applyVisibility()
    }
    const unsub = () => {}
    // Store the apply function so the mode/isolation effects below can
    // reach it through a ref on the canvas element.
    canvas.__applyCloud = apply
    return () => {
      alive = false
      cancelAnimationFrame(raf)
      window.clearTimeout(resumeTimer)
      ro.disconnect()
      canvas.removeEventListener('pointermove', onMove)
      canvas.removeEventListener('pointerleave', onLeave)
      controls.dispose()
      Object.values(byClass).forEach(({ ok, err }) => {
        ok.geometry.dispose()
        err.geometry.dispose()
        ok.material.dispose()
        err.material.dispose()
      })
      texDot.dispose()
      texRing.dispose()
      renderer.dispose()
      unsub()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [data])

  // Push mode/isolation changes into the running scene.
  useEffect(() => {
    const canvas = canvasRef.current
    if (canvas && canvas.__applyCloud) canvas.__applyCloud()
  }, [mode, isolated])

  if (failed) {
    return (
      <div className="card" style={{ textAlign: 'center', padding: 28 }}>
        <p className="mute">
          {lang === 'ar'
            ? 'العرض ثلاثي الأبعاد غير متاح هنا — الأرقام أدناه من نفس البيانات.'
            : 'The 3D view is unavailable here — the figures below come from the same data.'}
        </p>
        <p className="mute">{failed}</p>
        {data && <F1Bars data={data} lang={lang} t={t} />}
      </div>
    )
  }
  if (!data) {
    return (
      <div className="cloudWrap">
        <div className="cloudSkeleton" aria-label={t('loading')} />
        <p className="mute" style={{ textAlign: 'center', marginTop: 8 }}>
          {t('loading')}
        </p>
      </div>
    )
  }
  const errTotal = data.points.filter((p) => !p.ok).length
  return (
    <div>
      <div className="cloudWrap" ref={mountRef}>
        <canvas ref={canvasRef} className="cloudCanvas" />
        {hover && (
          <div className="cloudTip" style={{ left: hover.x + 14, top: hover.y + 14 }}>
            <b className="num">{hover.id}</b>
            <div>
              {t('truth')}: {t('c')[hover.cls]} → {t('pred')}: {t('c')[hover.pred]}
            </div>
            <div className={hover.ok ? 'ok' : 'bad'}>
              {hover.ok ? t('correct') : t('wrong')}
            </div>
          </div>
        )}
      </div>
      <div className="set" style={{ marginTop: 10 }}>
        <button
          type="button"
          aria-pressed={mode === 'class'}
          onClick={() => setMode('class')}
          style={mode === 'class' ? { borderColor: 'var(--acc2)' } : undefined}
        >
          {lang === 'ar' ? 'حسب الفئة' : 'By class'}
        </button>
        <button
          type="button"
          aria-pressed={mode === 'correct'}
          onClick={() => setMode('correct')}
          style={mode === 'correct' ? { borderColor: 'var(--acc2)' } : undefined}
        >
          {lang === 'ar' ? 'صح / خطأ' : 'Correct vs error'}
        </button>
        <span className="chip">
          {data.points.length} {lang === 'ar' ? 'نقطة' : 'points'} · {errTotal}{' '}
          {lang === 'ar' ? 'خطأ' : 'errors'}
        </span>
      </div>
      <div className="legend">
        {CLASSES.map((cls) => {
          const okN = data.points.filter((p) => p.cls === cls && p.ok).length
          const errN = data.points.filter((p) => p.cls === cls && !p.ok).length
          const active = isolated === cls
          return (
            <button
              key={cls}
              type="button"
              className="chip"
              aria-pressed={active}
              onClick={() => setIsolated(active ? null : cls)}
              style={
                active
                  ? { borderColor: 'var(--acc2)', background: 'rgba(34,211,238,.14)' }
                  : undefined
              }
              title={`${okN} ok · ${errN} err`}
            >
              <i style={{ background: COLORS[cls] }} />
              {t('c')[cls]} × {okN + errN}
            </button>
          )
        })}
        {isolated && (
          <button type="button" className="chip" onClick={() => setIsolated(null)}>
            {lang === 'ar' ? 'إظهار الكل ✕' : 'Show all ✕'}
          </button>
        )}
      </div>
      <p className="mute" style={{ marginTop: 8, fontSize: 12 }}>
        {data.notes && data.notes[0]}
      </p>
    </div>
  )
}
