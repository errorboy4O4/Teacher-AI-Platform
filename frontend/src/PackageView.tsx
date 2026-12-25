import { useId, useState, type KeyboardEvent } from 'react'
import { Marked } from './Marked'
import type { Package } from './types'

const TABS = ['Lesson plan', 'Lessons', 'Activities', 'Assessment', 'Learning gaps', 'Weak claims', 'Run record'] as const
type Tab = (typeof TABS)[number]

// "period_2.teacher_script" -> "Period 2, teacher script"
const place = (location: string) => {
  const text = location.replace('.', ', ').replaceAll('_', ' ')
  return text[0].toUpperCase() + text.slice(1)
}

export function PackageView({ pkg }: { pkg: Package }) {
  const [tab, setTab] = useState<Tab>('Lesson plan')
  const id = useId()
  const tabId = (name: Tab) => `${id}-tab-${TABS.indexOf(name)}`

  function onKeyDown(event: KeyboardEvent) {
    const move = { ArrowRight: 1, ArrowLeft: -1 }[event.key]
    if (!move && event.key !== 'Home' && event.key !== 'End') return
    event.preventDefault()
    const next = event.key === 'Home' ? TABS[0] : event.key === 'End' ? TABS[TABS.length - 1]
      : TABS[(TABS.indexOf(tab) + (move ?? 0) + TABS.length) % TABS.length]
    setTab(next)
    document.getElementById(tabId(next))?.focus()
  }

  return (
    <div className="package">
      <div role="tablist" aria-label="Package contents" className="tabs" onKeyDown={onKeyDown}>
        {TABS.map((name) => (
          <button
            key={name}
            id={tabId(name)}
            type="button"
            role="tab"
            aria-selected={tab === name}
            aria-controls={`${id}-panel`}
            tabIndex={tab === name ? 0 : -1}
            onClick={() => setTab(name)}
          >
            {name}
          </button>
        ))}
      </div>
      <div
        id={`${id}-panel`}
        role="tabpanel"
        aria-labelledby={tabId(tab)}
        tabIndex={0}
        className="panel"
      >
        {tab === 'Lesson plan' && <Plan pkg={pkg} />}
        {tab === 'Lessons' && <Lessons pkg={pkg} />}
        {tab === 'Activities' && <Activities pkg={pkg} />}
        {tab === 'Learning gaps' && <LearningGaps pkg={pkg} />}
        {tab === 'Assessment' && <Assessment pkg={pkg} />}
        {tab === 'Weak claims' && <WeakClaims pkg={pkg} />}
        {tab === 'Run record' && <RunRecord pkg={pkg} />}
      </div>
    </div>
  )
}

function Plan({ pkg }: { pkg: Package }) {
  return (
    <ol className="periods">
      {pkg.teaching_plan.periods.map((p) => (
        <li key={p.period_number}>
          <h4>
            {p.title} <span className="aside">{p.duration_minutes} minutes</span>
          </h4>
          <p className="generated">{p.objectives.join(' ')}</p>
          <p className="generated quiet">{p.pedagogical_strategy}</p>
        </li>
      ))}
    </ol>
  )
}

function Lessons({ pkg }: { pkg: Package }) {
  const lessons = pkg.classroom_content
  const [number, setNumber] = useState(lessons[0]?.period_number)
  const lesson = lessons.find((c) => c.period_number === number)
  const select = useId()
  if (!lesson) return <p>No lessons were generated in this run. The weak claims tab lists why.</p>

  const title = (n: number) =>
    pkg.teaching_plan.periods.find((p) => p.period_number === n)?.title ?? ''
  const flags = pkg.validation.flagged_claims.filter(
    (f) => f.location === `period_${number}.teacher_script`,
  )
  return (
    <>
      <div className="field">
        <label htmlFor={select}>Period</label>
        <select id={select} value={number} onChange={(e) => setNumber(Number(e.target.value))}>
          {lessons.map((c) => (
            <option key={c.period_number} value={c.period_number}>
              {c.period_number}. {title(c.period_number)}
            </option>
          ))}
        </select>
      </div>
      <h4>Entry ticket</h4>
      <p className="generated">{lesson.entry_ticket}</p>
      <h4>Teacher script</h4>
      <p className="generated">
        <Marked text={lesson.teacher_script} flags={flags} />
      </p>
      <h4>On the board</h4>
      <ul className="generated">
        {lesson.blackboard_notes.map((note, i) => (
          <li key={i}>{note}</li>
        ))}
      </ul>
      <h4>Checkpoint questions</h4>
      <dl className="generated">
        {lesson.checkpoint_questions.map((q, i) => (
          <div key={i}>
            <dt>{q.question}</dt>
            <dd>{q.expected_answer}</dd>
          </div>
        ))}
      </dl>
      <h4>Exit ticket</h4>
      <p className="generated">{lesson.exit_ticket}</p>
      {lesson.homework && <><h4>Homework</h4><p className="generated">{lesson.homework}</p></>}
    </>
  )
}

function Activities({ pkg }: { pkg: Package }) {
  const list = pkg.activities.activities
  if (!list.length) return <p>This chapter has no activities.</p>
  return list.map((a) => (
    <details key={a.activity_id} className="workbook">
      <summary>Period {a.period_number} · {a.title} <span className="aside">{a.duration_minutes} min</span></summary>
      <p className="generated">{a.student_task}</p>
      {a.materials_needed.length > 0 && <p><strong>Bring </strong>{a.materials_needed.join(', ')}</p>}
      <ol>{a.teacher_instructions.map((step, i) => <li key={i}>{step}</li>)}</ol>
      {a.low_resource_variant && <p><strong>With fewer materials</strong> {a.low_resource_variant}</p>}
      {a.success_criteria.length > 0 && <p><strong>Look for </strong>{a.success_criteria.join(' ')}</p>}
    </details>
  ))
}

function LearningGaps({ pkg }: { pkg: Package }) {
  const gaps = pkg.gap_analysis.gaps
  if (!gaps.length) return <p>No learning gaps were listed for this chapter.</p>
  return gaps.map((gap) => (
    <details key={gap.gap_id} className="workbook">
      <summary>{gap.misconception}</summary>
      <h4>Ask the class</h4>
      <p className="generated">{gap.diagnostic_question}</p>
      <p>{gap.diagnostic_answer}</p>
      <h4>Try this · {gap.remediation_time_minutes} min</h4>
      <p className="generated">{gap.remedial_action}</p>
    </details>
  ))
}

function Assessment({ pkg }: { pkg: Package }) {
  const { items, title, total_marks } = pkg.assessment
  if (!items.length) return <p>No graded questions were generated in this run.</p>
  return (
    <>
      <h4>
        {title} <span className="aside">{total_marks} marks</span>
      </h4>
      <ol className="questions generated">
        {items.map((q) => (
          <li key={q.item_id}>
            <p>
              {q.question} <span className="aside">{q.marks === 1 ? '1 mark' : `${q.marks} marks`}</span>
            </p>
            {q.options?.length ? (
              <ul>
                {q.options.map((o, i) => (
                  <li key={i}>{o}</li>
                ))}
              </ul>
            ) : null}
            <p className="quiet">Answer: {q.answer_key}</p>
          </li>
        ))}
      </ol>
    </>
  )
}

function WeakClaims({ pkg }: { pkg: Package }) {
  const { flagged_claims: flags, coverage, issues } = pkg.validation
  const below = coverage.claims_below_threshold ?? flags.length
  const failures = issues.filter((i) => i.severity === 'error')
  return (
    <>
      {failures.length > 0 && (
        <ul className="failures">
          {failures.map((issue, i) => (
            <li key={i}>{issue.message}</li>
          ))}
        </ul>
      )}
      <p>
        {below > flags.length
          ? `The package lists the ${flags.length} weakest of ${below} claims below the threshold.`
          : `${below} of ${coverage.claims_checked ?? 0} claims fall below the threshold.`}{' '}
        A low score means the wording is far from the chapter. It does not mean the claim is wrong.
      </p>
      <div className="scroll" tabIndex={0} role="region" aria-label="Weak claims">
        <table>
          <thead>
            <tr>
              <th scope="col">Score</th>
              <th scope="col">Generated</th>
              <th scope="col">Closest passage in the source</th>
            </tr>
          </thead>
          <tbody>
            {flags.map((f, i) => (
              <tr key={i}>
                <td className="number red">{f.similarity.toFixed(2)}</td>
                <td>
                  <span className="generated">{f.claim}</span>
                  <span className="where">{place(f.location)}</span>
                </td>
                <td className="generated quiet">{f.nearest_source}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  )
}

function RunRecord({ pkg }: { pkg: Package }) {
  const { run } = pkg
  const total = (key: 'llm_calls' | 'prompt_tokens' | 'completion_tokens') =>
    run.stage_timings.reduce((n, t) => n + t[key], 0).toLocaleString('en')
  return (
    <>
      <p>
        Answered by {run.model} on {new Date(run.created_at).toLocaleDateString('en', { dateStyle: 'long' })}.{' '}
        {run.estimated_cost_usd === null
          ? 'Cost was not computed, because no price is set for this model.'
          : `At the paid list price this would cost about $${run.estimated_cost_usd.toFixed(2)}.`}
      </p>
      <div className="scroll" tabIndex={0} role="region" aria-label="Run record">
        <table>
          <thead>
            <tr>
              <th scope="col">Stage</th>
              <th scope="col" className="number">Seconds</th>
              <th scope="col" className="number">Requests</th>
              <th scope="col" className="number">Tokens in</th>
              <th scope="col" className="number">Tokens out</th>
            </tr>
          </thead>
          <tbody>
            {run.stage_timings.map((t) => (
              <tr key={t.stage}>
                <td>{place(t.stage)}</td>
                <td className="number">{t.seconds.toFixed(1)}</td>
                <td className="number">{t.llm_calls}</td>
                <td className="number">{t.prompt_tokens.toLocaleString('en')}</td>
                <td className="number">{t.completion_tokens.toLocaleString('en')}</td>
              </tr>
            ))}
          </tbody>
          <tfoot>
            <tr>
              <th scope="row">Whole run</th>
              <td className="number">{run.total_seconds.toFixed(1)}</td>
              <td className="number">{total('llm_calls')}</td>
              <td className="number">{total('prompt_tokens')}</td>
              <td className="number">{total('completion_tokens')}</td>
            </tr>
          </tfoot>
        </table>
      </div>
    </>
  )
}
