// Case chatbot, under the Analyze results. It explains tool results
// about the OPEN case: every question sends the uploaded embedding +
// image_id with it (the PR #8 fix) — never a staged sample. With no
// open case it answers general questions. Ported from the pre-React
// index.html (drawChat + the ask submit handler).

import { useEffect, useRef, useState } from 'react'
import { api } from '../api.js'
import { tone } from '../lib/format.js'

export default function CaseChat({ lang, t, feat, upload, onAttach }) {
  const [history, setHistory] = useState([])
  const [waiting, setWaiting] = useState(false)
  const [pw, setPw] = useState('')
  const [q, setQ] = useState('')
  const [chatErr, setChatErr] = useState('')
  const msgsRef = useRef(null)

  useEffect(() => {
    if (msgsRef.current) msgsRef.current.scrollTop = msgsRef.current.scrollHeight
  }, [history, waiting])

  async function onSubmit(e) {
    e.preventDefault()
    const question = q.trim()
    if (!question || waiting) return
    setChatErr('')
    const next = [...history, { role: 'user', content: question }]
    setHistory(next)
    setQ('')
    setWaiting(true)
    const body = {
      messages: next.slice(-9).map((m) => ({ role: m.role, content: (m.content || '-').slice(0, 4000) })),
    }
    if (upload) {
      body.embedding = upload.embedding
      body.image_id = upload.image_id
    }
    const extra = {}
    if (pw) extra['X-Chat-Password'] = pw
    try {
      const r = await api('/chat', body, extra)
      setHistory((h) => [
        ...h,
        { role: 'assistant', content: r.answer, calls: r.tool_calls, figures: r.unverified_figures },
      ])
    } catch (x) {
      setHistory((h) => h.slice(0, -1))
      setQ(question)
      setChatErr(x.message)
    } finally {
      setWaiting(false)
    }
  }

  const chatOff = feat.chat === false

  return (
    <div className="card" id="caseChat" style={{ marginTop: 16 }}>
      <h2>{t('chatTitle')}</h2>
      <p className="mute">{t('chatNote')}</p>
      <p style={{ margin: '8px 0' }}>
        <span className="chip" id="caseChip">
          {t('current') + ': ' + (upload ? upload.image_id : t('none'))}
        </span>
      </p>
      <div className="notice" id="chatOff" hidden={!chatOff}>
        {t('chatOff')}
      </div>
      <input
        type="password"
        id="pw"
        autoComplete="current-password"
        style={{ marginBottom: 10, width: 260, maxWidth: '100%' }}
        hidden={!feat.chat_password_required}
        placeholder={t('pwd')}
        value={pw}
        onChange={(e) => setPw(e.target.value)}
      />
      <div className="msgs" id="msgs" ref={msgsRef} aria-live="polite">
        {history.map((m, i) => (
          <div key={i} className={'msg ' + m.role} dir="auto">
            {m.content}
            {m.figures && m.figures.length > 0 && (
              <div className="warn">
                {t('warnFig') + ' ' + m.figures.join(', ')}
              </div>
            )}
            {(() => {
              const calls = m.calls || []
              if (!calls.length) return null
              const rep = calls.find((c) => c.result.report_markdown)
              const tr = calls.find((c) => c.tool === 'trust_assessment' && c.result.decision)
              return (
                <>
                  {rep && (
                    <>
                      <a
                        download="case-report.md"
                        href={
                          'data:text/markdown;charset=utf-8,' +
                          encodeURIComponent(rep.result.report_markdown)
                        }
                        style={{ color: 'var(--acc)' }}
                      >
                        {t('download')}
                      </a>
                      <pre>{rep.result.report_markdown}</pre>
                    </>
                  )}
                  {tr && (
                    <div className={tone(tr.result.decision)}>
                      {'● ' +
                        (t('d')[tr.result.decision] || tr.result.decision) +
                        ' · ' +
                        t('c')[tr.result.predicted_class]}
                    </div>
                  )}
                  <details>
                    <summary>
                      {t('tools') + ': ' + calls.map((c) => c.tool).join(', ')}
                    </summary>
                    <pre>
                      {JSON.stringify(
                        calls.map((c) => ({ tool: c.tool, result: c.result })),
                        null,
                        1,
                      )}
                    </pre>
                  </details>
                </>
              )
            })()}
          </div>
        ))}
        {waiting && <div className="msg mute">{t('thinking')}</div>}
      </div>
      <div className="set" id="ideas">
        {t('ideas').map((x) => (
          <button
            key={x}
            type="button"
            onClick={() => {
              document.getElementById('q') && document.getElementById('q').focus()
              setQ(x)
            }}
          >
            {x}
          </button>
        ))}
      </div>
      <form className="ask" id="ask" onSubmit={onSubmit}>
        <button type="button" id="attach" onClick={onAttach}>
          📎
        </button>
        <textarea
          id="q"
          rows={2}
          maxLength={2000}
          placeholder={t('askHere')}
          value={q}
          onChange={(e) => setQ(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault()
              onSubmit(e)
            }
          }}
        />
        <button className="primary" id="send" disabled={waiting || chatOff}>
          {t('send')}
        </button>
      </form>
      <div className="err" id="chatErr" role="alert">
        {chatErr}
      </div>
    </div>
  )
}
