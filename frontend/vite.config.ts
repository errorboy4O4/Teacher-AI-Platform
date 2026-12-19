import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'
import type { Package, SampleSummary } from './src/types'

// Every number on the page about the samples is read from the committed packages
// at build time, so the page cannot drift from them.
const samplesDir = new URL('../samples/', import.meta.url)

function summarise(id: string, label: string): SampleSummary {
  const p: Package = JSON.parse(readFileSync(new URL(`${id}.json`, samplesDir), 'utf-8'))
  const { coverage, flagged_claims, passed } = p.validation
  return {
    id,
    label,
    passed,
    checked: coverage.claims_checked ?? 0,
    // Packages written before the count was recorded list every claim (under 40).
    below: coverage.claims_below_threshold ?? flagged_claims.length,
    model: p.run.model,
    seconds: p.run.total_seconds,
    requests: p.run.stage_timings.reduce((n, t) => n + t.llm_calls, 0),
    stageSeconds: Object.fromEntries(p.run.stage_timings.map((t) => [t.stage, t.seconds])),
    stageCalls: Object.fromEntries(p.run.stage_timings.map((t) => [t.stage, t.llm_calls])),
  }
}

/** One lesson script with its weak sentences, for the top of the page. */
function excerpt(id: string, period: number) {
  const p: Package = JSON.parse(readFileSync(new URL(`${id}.json`, samplesDir), 'utf-8'))
  const lesson = p.classroom_content.find((c) => c.period_number === period)!
  const plan = p.teaching_plan.periods.find((x) => x.period_number === period)!
  return {
    title: plan.title,
    text: lesson.teacher_script,
    flags: p.validation.flagged_claims.filter((f) => f.location === `period_${period}.teacher_script`),
  }
}

export default defineConfig({
  plugins: [react()],
  define: {
    __SAMPLES__: JSON.stringify([
      summarise('science_life_processes', 'Science — Life Processes'),
      summarise('history_nationalism_europe', 'History — Nationalism in Europe'),
    ]),
    __EXCERPT__: JSON.stringify(excerpt('history_nationalism_europe', 2)),
  },
  server: {
    fs: { allow: [fileURLToPath(new URL('..', import.meta.url))] },
    proxy: { '/api': 'http://127.0.0.1:8000' },
  },
})
