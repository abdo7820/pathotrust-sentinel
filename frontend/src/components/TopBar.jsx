// Slim ops-console top bar: small PT mark + compact title,
// OPERATIONS • LIVE badge (driven by the real /health status),
// anchor links to the pages — Dashboard (home), Test (own page),
// Batch (anchor on the home page) — API docs, language toggle,
// and the (usually hidden) API-key input. Links navigate
// client-side when JS runs; the hrefs are real paths, so a direct
// visit or refresh on /analyze still loads the app (SPA fallback).

import { setApiKey } from '../api.js'

export default function TopBar({ lang, t, online, feat, onLang, route, onNavigate }) {
  function go(e, path) {
    e.preventDefault()
    if (onNavigate) onNavigate(path)
    else window.location.assign(path)
  }

  return (
    <header className="topbar">
      <span className="mark" aria-hidden="true">
        PT
      </span>
      <span className="title">PathoTrust Sentinel</span>
      <span className={'opsbadge' + (online === false ? ' off' : '')}>
        {t(online === false ? 'opsOff' : 'opsLive')}
      </span>
      <span className="chip">
        <span className={'dot ' + (online == null ? '' : online ? 'on' : 'off')} id="dot" />
        <span id="status">{online == null ? '…' : t(online ? 'online' : 'offline')}</span>
      </span>
      <span className="links">
        <a
          href="/#dash"
          className={route === 'home' ? 'active' : ''}
          onClick={(e) => go(e, '/#dash')}
        >
          {t('tabDash')}
        </a>
        <a
          href="/analyze"
          className={route === 'analyze' ? 'active' : ''}
          onClick={(e) => go(e, '/analyze')}
        >
          {t('tabTest')}
        </a>
        <a href="/#batch" onClick={(e) => go(e, '/#batch')}>
          {t('tabBatch')}
        </a>
        <a href="/docs">API docs</a>
        <button id="lang" style={{ padding: '6px 10px' }} onClick={onLang}>
          {lang === 'ar' ? 'English' : 'العربية'}
        </button>
      </span>
      <input
        type="password"
        id="apikey"
        hidden={!feat.api_key_required}
        autoComplete="off"
        placeholder={t('key')}
        onChange={(e) => setApiKey(e.target.value)}
      />
    </header>
  )
}
