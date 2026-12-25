import { useEffect, useRef, useState } from 'react'
import historyUrl from '../../samples/history_nationalism_europe.json?url'
import scienceUrl from '../../samples/science_life_processes.json?url'
import { LiveDemo, PDFS } from './LiveDemo'
import { ClaimTally, Marked } from './Marked'
import { PackageView } from './PackageView'
import type { Package, SampleSummary } from './types'

const REPO = 'https://github.com/errorboy4O4/Teacher-AI-Platform'
const PACKAGE_URL: Record<string, string> = {
  science_life_processes: scienceUrl,
  history_nationalism_europe: historyUrl,
}

const STAGES: [id: string, name: string, what: string][] = [
  ['document_intelligence', 'Read the file', 'Keeps headings, paragraphs, tables and figure captions in order.'],
  ['classification', 'Classify it', 'Works out the subject, the grade and the kind of chapter.'],
  ['knowledge_extraction', 'Extract the knowledge', 'Lists concepts, definitions, formulae, objectives and common misconceptions.'],
  ['teaching_planner', 'Plan the periods', 'Splits the chapter into class periods and gives a reason for each.'],
  ['content_generation', 'Write the lessons', 'For each period: teacher script, board notes, checkpoint questions, exit ticket, homework.'],
  ['activity_generation', 'Design activities', 'One per period, with a version for classrooms that have few materials.'],
  ['assessment_generation', 'Write the assessment', 'A graded paper with an answer key, and quick checks to use in class.'],
  ['gap_analysis', 'Find likely gaps', 'Predicts what students will misunderstand and how to put it right.'],
  ['validation', 'Check the result', 'Compares each claim with the chapter’s wording and looks for missing parts.'],
  ['publishing', 'Make the files', 'Three PDFs for the teacher and one JSON file with everything.'],
]

export function App() {
  return (
    <>
      <a className="skip" href="#main">Skip to the content</a>
      <header className="site">
        <a href="#main" className="name">
          <svg width="32" height="28" viewBox="0 0 32 28" fill="none" aria-hidden="true">
            <path d="M2 4Q9 2 16 7Q23 2 30 4V23Q22 21 16 26Q9 21 2 23Z M16 7V26" stroke="currentColor" strokeWidth="2" />
            <path d="M6 12L9 15L14 9" stroke="var(--red)" strokeWidth="2" />
          </svg>
          Teacher AI Platform
        </a>
        <nav aria-label="Page">
          <a href="#samples">Samples</a>
          <a href="#how">How it works</a>
          <a href="#live">Live run</a>
          <a href="#limits">Limits</a>
          <a href={REPO}>GitHub</a>
        </nav>
      </header>
      <main id="main">
        <Hero />
        <Samples />
        <Pipeline />
        <section id="live" aria-labelledby="live-title">
          <div className="intro">
            <h2 id="live-title">Plan your next chapter</h2>
            <p>
              This calls a real model on a free plan that allows 20 requests a day. One chapter
              takes about 13, so there is room for roughly one run a day across all visitors. If
              it is taken, the samples above show the same output.
            </p>
            <p>
              Your chapter’s text goes to Google’s Gemini API, and Google may use free-plan
              content to improve its products. Upload textbook material, not private documents.
            </p>
          </div>
          <LiveDemo />
        </section>
        <Limits />
      </main>
      <footer className="site">
        <p>
          The full project also has an HTTP API, a command line and a test suite.{' '}
          <a href={REPO}>Read the code on GitHub</a>
        </p>
      </footer>
    </>
  )
}

function Hero() {
  // Enough of the script to hold its four weak sentences.
  const { title, text, flags } = __EXCERPT__
  const end = text.indexOf('Unlike the aristocracy')
  return (
    <div className="hero">
      <div className="lead">
        <span className="folio">Teacher’s workbook</span>
        <h1>One chapter.<br />A plan for every <em>period.</em></h1>
        <p>
          Get a lesson plan, board notes, activities and a test with answers.
          Review the underlined passages against your chapter before you teach.
        </p>
        <div className="actions">
          <a className="button primary" href="#samples">Explore sample lessons</a>
          <a className="button" href="#live">Upload a chapter</a>
        </div>
      </div>
      <figure className="sheet">
        <div className="folio">History <span>Period 02</span></div>
        <h2>{title}</h2>
        <p className="generated">
          <Marked text={(end < 0 ? text : text.slice(0, end)).trim()} flags={flags} />
        </p>
        <figcaption>
          <strong>Margin note</strong> Check the last underline. The chapter never mentions
          doctors or teachers. Other marks may just be changes in wording.
        </figcaption>
      </figure>
    </div>
  )
}

function Samples() {
  const [open, setOpen] = useState<SampleSummary | null>(null)
  const [first] = __SAMPLES__
  return (
    <section id="samples" aria-labelledby="samples-title">
      <div className="intro">
        <h2 id="samples-title">Open a sample chapter</h2>
        <p>
          Both are unedited output from <span className="nowrap">{first.model}</span>. A run fails when more than a quarter of its
          checked claims score below 0.35. History failed, and it is published as it came out.
        </p>
      </div>
      <div>
        <table className="results">
          <thead>
            <tr>
              <th scope="col">Sample</th>
              <th scope="col">Claims below threshold</th>
              <th scope="col">Validation</th>
            </tr>
          </thead>
          <tbody>
            {__SAMPLES__.map((s) => (
              <tr key={s.id}>
                <th scope="row">{s.label}</th>
                <td>
                  {s.below} / {s.checked} ({Math.round((s.below / s.checked) * 100)}%)
                  <ClaimTally below={s.below} checked={s.checked} />
                </td>
                <td><strong className={s.passed ? 'pass' : 'fail'}>{s.passed ? 'PASS' : 'FAIL'}</strong></td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="key">
          One stroke is one checked claim. Red strokes are below the threshold, and the tall line
          is the failing point at 25%.
        </p>
        <div className="sample-cards">
          {__SAMPLES__.map((s) => (
            <div key={s.id}>
              <h3>{s.label}</h3>
              <button
                type="button"
                className="button"
                aria-expanded={open?.id === s.id}
                aria-controls="sample-package"
                onClick={() => setOpen(open?.id === s.id ? null : s)}
              >
                {open?.id === s.id ? 'Close the package' : 'Open the package'}
              </button>
              <ul className="downloads">
                {PDFS.map(([key, label]) => (
                  <li key={key}><a href={`/samples/${s.id}/${key}.pdf`}>{label} (PDF)</a></li>
                ))}
                <li><a href={PACKAGE_URL[s.id]} download={`${s.id}.json`}>Package (JSON)</a></li>
              </ul>
            </div>
          ))}
        </div>
      </div>
      <div id="sample-package" className="wide">
        {open && <SamplePackage key={open.id} sample={open} />}
      </div>
    </section>
  )
}

function SamplePackage({ sample }: { sample: SampleSummary }) {
  const [pkg, setPkg] = useState<Package | 'failed' | null>(null)
  const heading = useRef<HTMLHeadingElement>(null)
  useEffect(() => {
    let current = true
    heading.current?.focus()
    fetch(PACKAGE_URL[sample.id])
      .then((r) => (r.ok ? r.json() : Promise.reject(r.status)))
      .then((p) => current && setPkg(p), () => current && setPkg('failed'))
    return () => { current = false }
  }, [sample.id])
  return (
    <>
      <h3 ref={heading} tabIndex={-1}>{sample.label}</h3>
      {pkg === null && <p role="status">Loading the package…</p>}
      {pkg === 'failed' && <p className="notice problem">The package could not be loaded. Close it and open it again.</p>}
      {pkg !== null && pkg !== 'failed' && <PackageView pkg={pkg} />}
    </>
  )
}

function Pipeline() {
  const science = __SAMPLES__[0]
  return (
    <section id="how" aria-labelledby="how-title">
      <div className="intro">
        <h2 id="how-title">Ten stages, in order</h2>
        <p>
          Seven of them call the model. Reading, checking and publishing run as ordinary code, so
          the model never marks its own work. Times are from the Science sample.
        </p>
        <p>
          Locally the stages run as one LangGraph graph. This site runs the same stage functions
          in short requests, because its host stops any request after five minutes.
        </p>
      </div>
      <ol className="stages">
        {STAGES.map(([id, name, what]) => (
          <li key={id}>
            <h3>{name}</h3>
            <p>{what}</p>
            <span className="number">
              {science.stageCalls[id] ? `${Math.round(science.stageSeconds[id])} s` : 'No model'}
            </span>
          </li>
        ))}
      </ol>
    </section>
  )
}

function Limits() {
  return (
    <section id="limits" aria-labelledby="limits-title">
      <div className="intro">
        <h2 id="limits-title">What it cannot promise</h2>
        <p>Read everything before it reaches a class.</p>
      </div>
      <div className="limits">
        <div>
          <h3>Wrong facts can pass the check</h3>
          <p>
            The topical grounding check measures how close a sentence’s wording is to the chapter.
            It does not measure truth. In our tests, a sentence saying plants turn glucose and
            oxygen into carbon dioxide and water scored 0.92, because it uses the right words in
            the wrong order. The threshold is 0.35.
          </p>
        </div>
        <div>
          <h3>True sentences can fail it</h3>
          <p>
            Honest paraphrases scored between 0.38 and 0.59, close to the line. Teacher talk such as
            “Today is our final session” often falls below it. Most of the History sample’s weak
            claims are of this kind.
          </p>
        </div>
        <div>
          <h3>Not built</h3>
          <p>
            Scanned PDFs are refused, because there is no OCR. Figures are counted but not
            understood. Nothing is matched to an exam board, and only English has been evaluated.
          </p>
        </div>
      </div>
    </section>
  )
}
