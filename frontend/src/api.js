// API layer — same contract as the pre-React index.html.
// Every call goes to the same FastAPI backend (relative paths), so the
// built app works wherever FastAPI serves it, and the Vite dev server
// proxies the same paths to the live service (see vite.config.js).

let apiKey = ''

export function setApiKey(v) {
  apiKey = v || ''
}

export function authHeaders() {
  return apiKey ? { 'X-API-Key': apiKey } : {}
}

export async function api(path, body, extra) {
  const h = { ...authHeaders(), ...(extra || {}) }
  const r = await fetch(
    path,
    body
      ? {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', ...h },
          body: JSON.stringify(body),
        }
      : { headers: h },
  )
  if (!r.ok) {
    let m = 'HTTP ' + r.status
    try {
      const j = await r.json()
      if (typeof j.detail === 'string') m += ': ' + j.detail
    } catch {
      /* keep the status text */
    }
    throw new Error(m)
  }
  return r.json()
}

// POST raw bytes (image) and parse the JSON answer, with the same
// error mapping the old UI used.
export async function postBytes(path, data) {
  const r = await fetch(path, {
    method: 'POST',
    headers: authHeaders(),
    body: data,
  })
  if (!r.ok) {
    let m = 'HTTP ' + r.status
    try {
      m += ': ' + (await r.json()).detail
    } catch {
      /* keep the status text */
    }
    throw new Error(m)
  }
  return r.json()
}

export async function getJson(path) {
  const r = await fetch(path, { headers: authHeaders() })
  if (!r.ok) throw new Error('HTTP ' + r.status)
  return r.json()
}
