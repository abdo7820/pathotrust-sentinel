// Slim sticky top bar: small PT mark + compact title, Online status,
// anchor links to the three stacked sections, API docs, language
// toggle, and the (usually hidden) API-key input.

import { setApiKey } from '../api.js'

export default function TopBar({ lang, t, online, feat, onLang }) {
  return (
    <header className="topbar">
      <span className="mark" aria-hidden="true">
        PT
      </span>
      <span className="title">PathoTrust Sentinel</span>
      <span className="chip">
        <span className={'dot ' + (online == null ? '' : online ? 'on' : 'off')} id="dot" />
        <span id="status">{online == null ? '…' : t(online ? 'online' : 'offline')}</span>
      </span>
      <span className="links">
        <a href="#dash">{t('tabDash')}</a>
        <a href="#one">{t('tabOne')}</a>
        <a href="#batch">{t('tabBatch')}</a>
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
