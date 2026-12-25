// The parts of TeacherKnowledgePackage (app/schemas/package.py) the page reads.

export interface Flag {
  location: string
  claim: string
  similarity: number
  nearest_source: string
}

export interface StageTiming {
  stage: string
  seconds: number
  llm_calls: number
  prompt_tokens: number
  completion_tokens: number
  cached: number
}

export interface Package {
  run: {
    run_id: string
    created_at: string
    model: string
    orchestrator: string
    embedding_backend: string
    total_seconds: number
    estimated_cost_usd: number | null
    stage_timings: StageTiming[]
  }
  document: { filename: string; word_count: number }
  classification: { subject: string; grade: string; topic: string }
  teaching_plan: {
    period_count: number
    sequencing_rationale: string
    periods: {
      period_number: number
      title: string
      duration_minutes: number
      objectives: string[]
      pedagogical_strategy: string
      rationale: string
    }[]
  }
  classroom_content: {
    period_number: number
    entry_ticket: string
    teacher_script: string
    blackboard_notes: string[]
    checkpoint_questions: { question: string; expected_answer: string }[]
    exit_ticket: string
    homework: string
  }[]
  activities: {
    activities: {
      activity_id: string
      period_number: number
      title: string
      duration_minutes: number
      materials_needed: string[]
      teacher_instructions: string[]
      student_task: string
      low_resource_variant?: string | null
      success_criteria: string[]
    }[]
  }
  gap_analysis: {
    gaps: {
      gap_id: string
      misconception: string
      diagnostic_question: string
      diagnostic_answer: string
      remedial_action: string
      remediation_time_minutes: number
    }[]
  }
  assessment: {
    title: string
    total_marks: number
    items: {
      item_id: string
      question: string
      options: string[] | null
      answer_key: string
      marks: number
    }[]
  }
  validation: {
    passed: boolean
    topical_grounding_score: number
    flagged_claims: Flag[]
    coverage: Record<string, number>
    issues: { check: string; severity: 'info' | 'warning' | 'error'; message: string }[]
  }
}

export interface SampleSummary {
  id: string
  label: string
  passed: boolean
  checked: number
  below: number
  model: string
  seconds: number
  requests: number
  stageSeconds: Record<string, number>
  stageCalls: Record<string, number>
}

export interface Health {
  mode: 'live' | 'mock' | 'off'
  model: string | null
  unavailable: string | null
  limits: {
    upload_mb: number
    words: number
    formats: string[]
    periods: number
    runs_per_day: number
  }
}

export interface Step {
  id: string
  periods?: [number, number]
}

export interface ReadResult {
  token: string
  steps: Step[]
  requests: number
  document: { filename: string; words: number; sections: number; tables: number }
}

export type PdfKey = 'lesson_plan' | 'teacher_guide' | 'assessment_book'

export type StepResult =
  | { done: false; token: string; steps: Step[] }
  | { done: true; package: Package; files: Partial<Record<PdfKey, string>> }

declare global {
  const __SAMPLES__: SampleSummary[]
  const __EXCERPT__: { title: string; text: string; flags: Flag[] }
}
