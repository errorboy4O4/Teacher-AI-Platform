import { useEffect, useId, useRef, useState, type DragEvent } from 'react'
import { ApiError, getHealth, readChapter, runStep } from './api'
import { PackageView } from './PackageView'
import type { Health, Package, PdfKey, ReadResult, Step } from './types'

type Phase =
  | { at: 'choose'; error?: string }
  | { at: 'reading'; name: string }
  | { at: 'ready'; chapter: ReadResult }
  | { at: 'running'; chapter: ReadResult; done: Step[]; left: Step[] }
  | { at: 'stopped'; chapter: ReadResult; done: Step[]; left: Step[]; error: ApiError; token: string }
  | { at: 'finished'; chapter: ReadResult; pkg: Package; files: Partial<Record<PdfKey, string>> }

export const PDFS: [PdfKey, string][] = [
  ['lesson_plan', 'Lesson plan'],
  ['teacher_guide', 'Teacher guide'],
  ['assessment_book', 'Assessment'],
]

/** Seconds per step in the two committed runs, to set expectations. */
function usual(step: Step): string {
  const stages: Record<string, string[]> = {
    understand: ['classification', 'knowledge_extraction'],
    plan: ['teaching_planner'],
    activities: ['activity_generation'],
    assess: ['assessment_generation'],
    publish: ['gap_analysis', 'validation', 'publishing'],
  }
  const times = __SAMPLES__.map((s) =>
    step.periods
      ? s.stageSeconds.content_generation / 2
      : stages[step.id].reduce((n, stage) => n + (s.stageSeconds[stage] ?? 0), 0),
  ).map(Math.round)
  const [low, high] = [Math.min(...times), Math.max(...times)]
  return low === high ? `about ${low} s` : `${low} to ${high} s`
}

function stepName(step: Step): string {
  if (step.periods) {
    const [from, to] = step.periods
    return from === to ? `Write lesson ${from}` : `Write lessons ${from} to ${to}`
  }
  return {
    understand: 'Classify the chapter and extract its concepts',
    plan: 'Plan the periods',
    activities: 'Design the activities',
    assess: 'Write the assessment',
    publish: 'Find likely gaps, check the result, make the files',
  }[step.id]!
}

// A used-up daily quota can mean hours, which nobody reads in seconds.
function waitText(ms: number): string {
  const seconds = Math.ceil(ms / 1000)
  if (seconds < 120) return `${seconds}s`
  const minutes = Math.ceil(seconds / 60)
  if (minutes < 60) return `${minutes} min`
  const rest = minutes % 60
  return `${Math.floor(minutes / 60)} h${rest ? ` ${rest} min` : ''}`
}

function RetryButton({ retryAt, onRetry }: { retryAt: number; onRetry: () => void }) {
  const [now, setNow] = useState(Date.now)
  const waiting = retryAt > now
  useEffect(() => {
    if (!waiting) return
    const timer = window.setInterval(() => setNow(Date.now()), 1000)
    return () => window.clearInterval(timer)
  }, [waiting])
  return (
    <button type="button" className="button primary" onClick={onRetry} disabled={waiting}>
      {waiting ? `Retry in ${waitText(retryAt - now)}` : 'Retry this step'}
    </button>
  )
}

export function LiveDemo() {
  const [health, setHealth] = useState<Health | 'loading' | 'unreachable'>('loading')
  const [phase, setPhase] = useState<Phase>({ at: 'choose' })
  const status = useRef<HTMLDivElement>(null)

  const loadHealth = () => {
    setHealth('loading')
    getHealth().then(setHealth, () => setHealth('unreachable'))
  }
  useEffect(loadHealth, [])

  // The run lives only in this tab, so warn before it is thrown away.
  const busy = phase.at === 'running' || phase.at === 'stopped'
  useEffect(() => {
    if (!busy) return
    const warn = (event: BeforeUnloadEvent) => event.preventDefault()
    addEventListener('beforeunload', warn)
    return () => removeEventListener('beforeunload', warn)
  }, [busy])

  // Move focus with the flow, so keyboard and screen reader users are not left
  // on a control that has just disappeared.
  useEffect(() => {
    if (phase.at === 'ready' || phase.at === 'stopped' || phase.at === 'finished') {
      status.current?.focus()
    }
  }, [phase.at])

  if (health === 'loading') return <p className="quiet">Checking whether a live run is available…</p>
  if (health === 'unreachable') {
    return (
      <div className="notice">
        <p>The demo server did not answer, so live runs are unavailable right now.</p>
        <button type="button" className="button" onClick={loadHealth}>Check again</button>
      </div>
    )
  }

  const { limits } = health

  async function choose(file: File | undefined) {
    if (!file) return
    const extension = file.name.slice(file.name.lastIndexOf('.')).toLowerCase()
    if (!limits.formats.includes(extension)) {
      return setPhase({ at: 'choose', error: `${file.name} is not a PDF, DOCX, TXT or MD file.` })
    }
    if (file.size > limits.upload_mb * 1024 * 1024) {
      const size = (file.size / 1024 / 1024).toFixed(1)
      return setPhase({
        at: 'choose',
        error: `${file.name} is ${size} MB and the limit is ${limits.upload_mb} MB. A version without large images usually fits.`,
      })
    }
    setPhase({ at: 'reading', name: file.name })
    try {
      setPhase({ at: 'ready', chapter: await readChapter(file) })
    } catch (error) {
      setPhase({ at: 'choose', error: (error as ApiError).message })
    }
  }

  async function run(chapter: ReadResult, token: string, done: Step[], left: Step[]) {
    while (true) {
      setPhase({ at: 'running', chapter, done, left })
      try {
        const result = await runStep(token)
        if (result.done) {
          return setPhase({ at: 'finished', chapter, pkg: result.package, files: result.files })
        }
        done = [...done, left[0]]
        left = result.steps
        token = result.token
      } catch (error) {
        const failure = error as ApiError
        return setPhase({
          at: 'stopped', chapter, done, left, error: failure, token: failure.token ?? token,
        })
      }
    }
  }

  const restart = () => {
    setPhase({ at: 'choose' })
    loadHealth()
  }

  return (
    <div className="live">
      {health.mode === 'mock' && (
        <p className="notice">
          This server runs the offline mock provider. The steps are real, but the text will be
          placeholder.
        </p>
      )}

      {phase.at === 'choose' &&
        (health.unavailable ? (
          <p className="notice">{health.unavailable}</p>
        ) : (
          <FilePicker limits={limits} error={phase.error} onFile={choose} />
        ))}

      <div ref={status} tabIndex={-1} className="status">
        {phase.at === 'reading' && <p role="status">Reading {phase.name}…</p>}

        {phase.at === 'ready' && (
          <>
            <h3>{phase.chapter.document.filename}</h3>
            <p>
              {phase.chapter.document.words.toLocaleString('en')} words in{' '}
              {phase.chapter.document.sections === 1
                ? '1 section'
                : `${phase.chapter.document.sections} sections`}
              . Nothing has been sent to the model yet.
            </p>
            <p>
              {health.mode === 'live'
                ? `Generating will use about ${phase.chapter.requests} requests and usually takes 3 to 5 minutes. Keep this tab open until it finishes.`
                : 'Generating with the mock provider takes a few seconds.'}
            </p>
            <div className="actions">
              <button
                type="button"
                className="button primary"
                onClick={() => run(phase.chapter, phase.chapter.token, [], phase.chapter.steps)}
              >
                Generate the package
              </button>
              <button type="button" className="button" onClick={restart}>Choose another file</button>
            </div>
          </>
        )}

        {(phase.at === 'running' || phase.at === 'stopped') && (
          <>
            <h3>{phase.chapter.document.filename}</h3>
            <Progress done={phase.done} left={phase.left} running={phase.at === 'running'} />
          </>
        )}

        {phase.at === 'stopped' && (
          <div className="notice problem" role="alert">
            <p>{phase.error.message}</p>
            <div className="actions">
              {phase.error.retry && (
                <RetryButton
                  retryAt={phase.error.retryAt}
                  onRetry={() => run(phase.chapter, phase.token, phase.done, phase.left)}
                />
              )}
              <button type="button" className="button" onClick={restart}>Discard this run</button>
            </div>
          </div>
        )}

        {phase.at === 'finished' && (
          <Finished chapter={phase.chapter} pkg={phase.pkg} files={phase.files} onRestart={restart} />
        )}
      </div>
    </div>
  )
}

function FilePicker({ limits, error, onFile }: {
  limits: Health['limits']
  error?: string
  onFile: (file: File | undefined) => void
}) {
  const [over, setOver] = useState(false)
  const id = useId()
  const drop = (event: DragEvent) => {
    event.preventDefault()
    setOver(false)
    onFile(event.dataTransfer.files[0])
  }
  return (
    <>
      <div
        className={over ? 'dropzone over' : 'dropzone'}
        onDragOver={(e) => { e.preventDefault(); setOver(true) }}
        onDragLeave={() => setOver(false)}
        onDrop={drop}
      >
        <input
          id={id}
          type="file"
          className="visually-hidden"
          accept={limits.formats.join(',')}
          aria-describedby={`${id}-limits`}
          onChange={(e) => { onFile(e.target.files?.[0]); e.target.value = '' }}
        />
        <label htmlFor={id} className="button primary">Choose a chapter</label>
        <p id={`${id}-limits`}>
          or drop it here. PDF, DOCX, TXT or MD, up to {limits.upload_mb} MB and about{' '}
          {limits.words.toLocaleString('en')} words.
        </p>
      </div>
      {error && <p className="notice problem" role="alert">{error}</p>}
    </>
  )
}

function Progress({ done, left, running }: { done: Step[]; left: Step[]; running: boolean }) {
  const [seconds, setSeconds] = useState(0)
  useEffect(() => {
    setSeconds(0)
    if (!running) return
    const started = Date.now()
    const timer = setInterval(() => setSeconds(Math.floor((Date.now() - started) / 1000)), 1000)
    return () => clearInterval(timer)
  }, [done.length, running])

  return (
    <>
      <p className="visually-hidden" role="status">
        {running && `Step ${done.length + 1} of ${done.length + left.length}: ${stepName(left[0])}`}
      </p>
      <ol className="steps">
        {[...done, ...left].map((step, i) => {
          const state = i < done.length ? 'done' : i > done.length ? 'waiting' : running ? 'now' : 'stopped'
          return (
            <li key={step.id} className={state}>
              <span>{stepName(step)}</span>
              <span className="number">
                {state === 'done' ? 'Done'
                  : state === 'stopped' ? 'Stopped'
                  : state === 'now' ? `${seconds} s, usually ${usual(step)}`
                  : usual(step)}
              </span>
            </li>
          )
        })}
      </ol>
    </>
  )
}

function save(name: string, blob: Blob) {
  const url = URL.createObjectURL(blob)
  const link = Object.assign(document.createElement('a'), { href: url, download: name })
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 10_000)
}

const savePdf = (name: string, base64: string) =>
  save(name, new Blob([Uint8Array.from(atob(base64), (c) => c.charCodeAt(0))], { type: 'application/pdf' }))

function Finished({ chapter, pkg, files, onRestart }: {
  chapter: ReadResult
  pkg: Package
  files: Partial<Record<PdfKey, string>>
  onRestart: () => void
}) {
  const { passed, coverage } = pkg.validation
  const checked = coverage.claims_checked ?? 0
  const below = coverage.claims_below_threshold ?? 0
  const stem = chapter.document.filename.replace(/\.[^.]+$/, '')
  return (
    <>
      <h3>{chapter.document.filename}</h3>
      <p className="verdict">
        <strong className={passed ? 'pass' : 'fail'}>{passed ? 'PASS' : 'FAIL'}</strong>{' '}
        {below} of {checked} claims{checked > 0 && ` (${Math.round((below / checked) * 100)}%)`} fall
        below the threshold. {passed
          ? 'Read it before class anyway: the check compares wording, not truth.'
          : 'See the weak claims tab before using any of it.'}
      </p>
      <div className="actions">
        {PDFS.map(([key, label]) => files[key] && (
          <button key={key} type="button" className="button" onClick={() => savePdf(`${stem} - ${label}.pdf`, files[key]!)}>
            {label} (PDF)
          </button>
        ))}
        <button
          type="button"
          className="button"
          onClick={() => save(`${stem} - package.json`, new Blob([JSON.stringify(pkg, null, 2)], { type: 'application/json' }))}
        >
          Package (JSON)
        </button>
      </div>
      <p className="quiet">This page holds the only copy. Download what you want to keep.</p>
      <PackageView pkg={pkg} />
      <button type="button" className="button" onClick={onRestart}>Start with another chapter</button>
    </>
  )
}
