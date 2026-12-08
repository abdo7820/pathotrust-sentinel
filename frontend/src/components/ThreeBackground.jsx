// Animated 3D background: a slowly rotating network sphere of glowing
// nodes and links (the trust-network motif), rendered with plain
// Three.js in a fixed canvas behind the page content. Lazy-loaded by
// App so the three.js chunk never blocks the first paint. If WebGL is
// unavailable the component renders nothing — the CSS gradients
// underneath still carry the page.

import { useEffect, useRef } from 'react'
import * as THREE from 'three'

const N = 260

function spherePoint(i) {
  const y = 1 - (2 * (i + 0.5)) / N
  const r = Math.sqrt(Math.max(0, 1 - y * y))
  const a = i * 2.39996
  return [Math.cos(a) * r, y, Math.sin(a) * r]
}

export default function ThreeBackground() {
  const ref = useRef(null)

  useEffect(() => {
    const canvas = ref.current
    if (!canvas) return
    let renderer
    try {
      renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true })
    } catch {
      return undefined
    }
    const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
    const scene = new THREE.Scene()
    const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 100)
    camera.position.set(0, 0, 9)

    const group = new THREE.Group()
    scene.add(group)
    const pos = new Float32Array(N * 3)
    const pts = []
    for (let i = 0; i < N; i++) {
      const p = spherePoint(i)
      pts.push(p)
      pos[i * 3] = p[0] * 3.4
      pos[i * 3 + 1] = p[1] * 3.4
      pos[i * 3 + 2] = p[2] * 3.4
    }
    const geo = new THREE.BufferGeometry()
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3))
    const mat = new THREE.PointsMaterial({
      size: 0.075,
      color: 0x7dd3fc,
      transparent: true,
      opacity: 0.9,
      depthWrite: false,
      sizeAttenuation: true,
    })
    group.add(new THREE.Points(geo, mat))
    // Links between near neighbours on the sphere.
    const linePos = []
    for (let i = 0; i < N; i++) {
      let best = -1
      let bestD = Infinity
      for (let j = 0; j < N; j++) {
        if (i === j) continue
        const d =
          (pts[i][0] - pts[j][0]) ** 2 + (pts[i][1] - pts[j][1]) ** 2 + (pts[i][2] - pts[j][2]) ** 2
        if (d < bestD) {
          bestD = d
          best = j
        }
      }
      if (best > i) {
        linePos.push(pts[i][0] * 3.4, pts[i][1] * 3.4, pts[i][2] * 3.4)
        linePos.push(pts[best][0] * 3.4, pts[best][1] * 3.4, pts[best][2] * 3.4)
      }
    }
    const lineGeo = new THREE.BufferGeometry()
    lineGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(linePos), 3))
    group.add(
      new THREE.LineSegments(
        lineGeo,
        new THREE.LineBasicMaterial({ color: 0x6c7bff, transparent: true, opacity: 0.28 }),
      ),
    )
    // A few brighter "hub" nodes.
    const hubGeo = new THREE.BufferGeometry()
    const hubPos = new Float32Array(8 * 3)
    for (let i = 0; i < 8; i++) {
      const p = spherePoint(i * 31 + 7)
      hubPos[i * 3] = p[0] * 3.4
      hubPos[i * 3 + 1] = p[1] * 3.4
      hubPos[i * 3 + 2] = p[2] * 3.4
    }
    hubGeo.setAttribute('position', new THREE.BufferAttribute(hubPos, 3))
    group.add(
      new THREE.Points(
        hubGeo,
        new THREE.PointsMaterial({
          size: 0.22,
          color: 0x22d3ee,
          transparent: true,
          opacity: 0.95,
          depthWrite: false,
        }),
      ),
    )

    group.position.set(3.4, 0.4, 0)
    let mx = 0
    let my = 0
    const onMove = (e) => {
      mx = (e.clientX / window.innerWidth - 0.5) * 0.35
      my = (e.clientY / window.innerHeight - 0.5) * 0.25
    }
    if (!still) window.addEventListener('pointermove', onMove)

    function resize() {
      const w = window.innerWidth
      const h = window.innerHeight
      renderer.setSize(w, h, false)
      camera.aspect = w / h
      camera.updateProjectionMatrix()
    }
    resize()
    window.addEventListener('resize', resize)

    let raf = 0
    let alive = true
    const t0 = performance.now()
    function frame(now) {
      if (!alive) return
      const t = (now - t0) / 1000
      group.rotation.y = t * 0.05 + mx
      group.rotation.x = 0.25 + my + Math.sin(t * 0.12) * 0.05
      renderer.render(scene, camera)
      if (!still) raf = requestAnimationFrame(frame)
    }
    raf = requestAnimationFrame(frame)
    return () => {
      alive = false
      cancelAnimationFrame(raf)
      window.removeEventListener('resize', resize)
      window.removeEventListener('pointermove', onMove)
      geo.dispose()
      lineGeo.dispose()
      hubGeo.dispose()
      mat.dispose()
      renderer.dispose()
    }
  }, [])

  return <canvas ref={ref} className="bg3d" aria-hidden="true" />
}
