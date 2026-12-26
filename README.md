# Teacher AI Platform

Converts a raw educational document (NCERT chapter, lecture notes, slides, a
paper) into a **Teacher Knowledge Package (TKP)** — a structured JSON artifact
plus three printable PDFs that a teacher can walk into a classroom with.

**Live demo:** <https://teacher-ai-platform-ten.vercel.app/>

The page leads with the two committed samples (Science **PASS**, History **FAIL**).
Live runs use a free-tier key that allows roughly one chapter per day across all
visitors, so a live run may be unavailable until the quota resets.

![The demo page: a sample's activities and learning gaps, then a chapter uploaded and run step by step](docs/demo.gif)

*Recorded on a local copy. The Science sample is real output. The uploaded chapter ran in
mock mode, so no model was called and its text is placeholder. The steps, checks and files are the real code path. For real output,
open the two samples or use the [live demo](https://teacher-ai-platform-ten.vercel.app/).*

There are three ways in: the Vercel demo (`frontend/` and `api/`), the FastAPI gateway
(`app/api.py`) and the CLI (`app/cli.py`). All of them use the same pipeline code in `app/`.

```
chapter.pdf  ──►  10-stage AI pipeline  ──►  TeacherKnowledgePackage.json
                                             LessonPlan.pdf
                                             TeacherGuide.pdf
                                             AssessmentBook.pdf
```

---

## Table of contents

- [Quick start](#quick-start)
- [Architecture](#architecture)
- [Orchestration pattern](#orchestration-pattern)
- [The ten stages](#the-ten-stages)
- [Grounding and traceability (RAG)](#grounding-and-traceability-rag)
- [Validation: the topical grounding check](#validation-the-topical-grounding-check)
- [Cross-domain versatility](#cross-domain-versatility)
- [Cost-aware parse routing](#cost-aware-parse-routing)
- [Progress streaming](#progress-streaming)
- [Performance and cost](#performance-and-cost)
- [API reference](#api-reference)
- [Configuration](#configuration)
- [Testing](#testing)
- [Deployment](#deployment) (Vercel demo: [DEPLOY.md](DEPLOY.md))
- [What is built vs. what is stubbed](#what-is-built-vs-what-is-stubbed)
- [Design decisions and trade-offs](#design-decisions-and-trade-offs)
- [Repository layout](#repository-layout)

---

## Quick start

```bash
git clone <repo> && cd teacher-ai-platform
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env          # NOTE: the app never reads .env.example
                              # edit .env and add your LLM_API_KEY
python scripts/check_llm.py   # verifies key, lists YOUR available models

# API
uvicorn app.api:app --reload --port 8000

# CLI
python -m app.cli path/to/chapter.pdf --period-length 40 --out samples/
```

**Before the first real-key run:** remove any old cache with `make clean` (or
`rm -rf .cache/llm`). The client now includes provider mode in every cache key,
so mock and real responses cannot collide, but clearing the old cache is still a
useful clean-start check.

**No API key?** The system runs anyway. It detects the missing key and switches
to a deterministic offline provider that synthesises schema-valid output from
the real Pydantic schemas. Every stage, the API, the SSE stream, the validator
and the PDF renderer exercise fully — only the *wording* is placeholder. This
is what makes the test suite hermetic and lets a reviewer verify the
architecture in under a minute:

```bash
pytest -q          # 187 tests, no network, no key
```

---

## Architecture

```mermaid
flowchart TB
    subgraph CLIENT[" "]
        DEMO[Vercel demo<br/>frontend/ + api/]
        CLI[CLI]
        HTTP[HTTP client]
    end

    HTTP --> GW[FastAPI gateway<br/>upload · start · SSE · download]
    CLI & GW --> ORCH{{LangGraph StateGraph<br/>10 nodes · shared PipelineState}}
    DEMO -->|same stages,<br/>one step per request| P1

    subgraph P1["Phase 1 — Document Intelligence"]
        S1[1 · Parse<br/>route → PyMuPDF / pdfplumber] --> IDX[Index<br/>structure-aware chunking]
        IDX --> S2[2 · Classify<br/>subject · grade · domain]
        S2 --> S3[3 · Extract knowledge<br/>objectives · concepts · formulae]
    end

    subgraph P2["Phase 2 — Pedagogical Generation"]
        S4[4 · Teaching planner<br/>period count = f content] --> S5[5 · Classroom content<br/>1 concurrent call per period]
        S5 --> S6[6 · Activities]
        S6 --> S7[7 · Assessments<br/>graded ∥ formative]
        S7 --> S8[8 · Gap analysis]
    end

    subgraph P3["Phase 3 — Validation & Publishing"]
        S9[9 · Validate<br/>rules + topical grounding] --> S10[10 · Publish<br/>JSON + 3 PDFs]
    end

    ORCH --> P1 --> P2 --> P3

    RAG[(Retrieval index<br/>TF-IDF cosine + BM25<br/>dense only with API embeddings)]
    IDX -.builds.-> RAG
    RAG -.grounds every<br/>generation call.-> P2
    RAG -.reference corpus.-> S9

    LLM[LLM client<br/>retry · cache · usage accounting]
    P1 & P2 & P3 -.-> LLM
```

The orchestration graph above is not hand-drawn — it is the live LangGraph
topology. Regenerate it any time with:

```bash
make diagram          # or: GET /api/architecture
```

<details>
<summary>Live LangGraph output</summary>

```
__start__ --> document_intelligence
document_intelligence --> classification
classification --> knowledge_extraction
knowledge_extraction --> teaching_planner
teaching_planner --> content_generation
content_generation --> activity_generation
activity_generation --> assessment_generation
assessment_generation --> gap_analysis
gap_analysis --> validation
validation --> publishing
publishing --> __end__
```
</details>

---

## Orchestration pattern

**Pattern: a supervised DAG of specialised single-responsibility agents over a
shared typed state object.** Not a single mega-prompt, and not an autonomous
agent loop.

Each stage is an `async def run(state, bus) -> None`. The orchestrator wraps
every one of them with timing, token accounting and a fault policy. Two
interchangeable executors implement the same DAG:

| Executor | When | Why it exists |
|---|---|---|
| `LangGraphRunner` | default when `langgraph` is installed | Makes the multi-agent topology a first-class, inspectable object — and gives the README a diagram that cannot drift from the code |
| `SequentialRunner` | fallback | ~40 lines, identical semantics. The pipeline must not be hostage to one framework |

**Why a fixed DAG rather than an autonomous agent?** The task has a known
dependency order — you cannot plan periods before you know the concepts. An
agent free to choose its own path would rediscover that order on every run,
non-deterministically, at extra cost, and with no reliability gain. The
interesting engineering here is grounding and validation, not routing.

### Fault policy

Stages are labelled **critical** or **degradable**:

- **Critical** (parse, classify, extract, plan, publish) — failure aborts the
  run. Everything downstream would be built on nothing.
- **Degradable** (activities, assessment, gaps, validation) — failure is
  recorded in `state.errors`, re-surfaced by Stage 9 as a validation *error*,
  and the run continues. A teacher still receives a lesson plan and teacher
  guide, with the gap honestly declared in the package rather than hidden.

Within Stage 5 the isolation is finer still: one LLM call per period, so a
failure on period 3 costs you period 3, not the lesson set.

---

## The ten stages

| # | Stage | Output | Notes |
|---|---|---|---|
| 1 | Document Intelligence | `ParsedDocument` | Headings, sections, tables, figure inventory, page anchors, equation density |
| — | Indexing | retrieval index | Structure-aware chunks, each anchored to exactly one section |
| 2 | Educational Classification | `Classification` | Subject, grade (+confidence), difficulty, topic, chapter, language, **domain type** |
| 3 | Knowledge Extraction | `KnowledgeBase` | Objectives, prerequisites, concepts, definitions, formulae, keywords, examples, applications, misconceptions — each with source anchors |
| 4 | Teaching Planner | `TeachingPlan` | Period count and length derived from content volume, then structurally repaired |
| 5 | Classroom Content | `PeriodContent[]` | Entry ticket, teacher script, board notes, checkpoints, exit ticket, homework, mentor moment — **one concurrent call per period** |
| 6 | Activity Generation | `ActivitySet` | Typed formats, materials, instructions, success criteria, low-resource variant |
| 7 | Assessment Generation | `Assessment` | Graded paper ∥ formative checks, answer keys, rubrics, solution steps |
| 8 | Learning Gap Analysis | `GapAnalysis` | Misconception, severity, cause, diagnostic question, tell-tale signs, costed remedy |
| 9 | Validation | `ValidationReport` | Rule checks + topical grounding score + flagged claims |
| 10 | Publishing | JSON + 3 PDFs | PDFs rendered from the same object as the JSON, so they cannot diverge |

**Everything downstream of Stage 3 is generated from the `KnowledgeBase`, not
from raw document text.** That is the central design decision: it creates one
clean grounding boundary: later stages work from one extracted, source-anchored
object, and Stage 9 gets a reference corpus to compare against.

### Period count is computed, not templated

Stage 4 receives measured evidence — word count, section count, core vs
enrichment concept split, formula count, prerequisite gaps, misconception count
— and must justify its choice in `sequencing_rationale`. The code then
*repairs* the plan deterministically rather than re-prompting:

- renumbers periods contiguously
- enforces a teacher's `max_periods` cap by merging the tail
- applies a fixed `period_length_minutes` if one was supplied (the HTTP gateway accepts 15–120 minutes)
- appends any **core** concept the planner forgot to schedule

Structural invariants are things code enforces better than a model.

---

## Grounding and traceability (RAG)

Retrieval runs over the uploaded document only — no external corpus. The trick
that makes citations honest is in the chunker: **a chunk never crosses a
section boundary**, so it inherits exactly one `section_id` and page range.
A retrieved chunk therefore converts to a citation with a real anchor, with no
second lookup and no LLM guesswork.

```
Retriever.context_block(query)
   ├─► context string  ─────────►  into the prompt
   └─► list[Citation]  ─────────►  into TeacherKnowledgePackage.citations
```

Both come from the same call, so the citations in the package are provably the
chunks the model actually saw — not a post-hoc reconstruction.

**Blended scoring.** `0.7 × vector cosine + 0.3 × BM25`. By default the vectors
are local TF-IDF, so **both signals are lexical** — this is not dense semantic
retrieval. The vector term becomes a dense embedding only when an API embedder is
active (`EMBEDDING_BACKEND=api`, or `auto` with an embeddings key); the manifest's
`embedding_backend` field records which one actually ran. BM25 rescues exact
matches on formula names, dates and proper nouns, which matters
disproportionately for humanities inputs.

Every generated artifact records its sources under a stable key:

```json
"citations": {
  "period_2_content": [
    {"citation_id": "cite01", "chunk_id": "c0007", "section_id": "s003",
     "section_title": "6.3 Respiration", "page": 4, "relevance": 0.91,
     "quote": "In aerobic respiration glucose is broken down completely…"}
  ]
}
```

---

## Validation: the topical grounding check

This check asks whether generated statements **talk about what the source talks
about**. It is cosine similarity, not entailment: it catches invented or
off-topic material, and it does **not** catch a wrong statement written in the
chapter's own vocabulary. [Measured below](#2-topical-grounding-score), not
glossed over.

The FAQ draws the line precisely, so the checker does too. Subject matter must
be faithful to the source; **pedagogy may come from outside knowledge**. A naive
"embed everything and compare" check fails this — it flags every good teaching
instruction as unsupported. So the check runs in two steps.

### 1. Claim segmentation

Generated prose is split into sentences and each is labelled:

- **pedagogy → exempt** — teacher-directed imperatives (`Ask students to…`,
  `Write on the board…`, `Divide the class…`), questions, and explicitly marked
  analogies (`as an analogy`, `you might compare`). These are teaching craft.
- **factual → checked** — everything that asserts subject matter.

### 2. Topical grounding score

Each factual claim is embedded and scored by maximum cosine similarity against
a reference corpus of *source chunks + the extracted knowledge base*. Claims
below `TOPICAL_GROUNDING_THRESHOLD` (default `0.35`) are flagged **with their
nearest source passage attached**, so a human adjudicates rather than trusting
a number.

Measured on the four-sentence source in `tests/test_topical_grounding.py`, with
the default local embedder:

| Claim | True? | Score | Outcome |
|---|---|---|---|
| Sentence restated from the source | yes | **0.89** | passes |
| Genuine paraphrases of source content (5 cases) | yes | **0.38 – 0.59** | pass |
| Fabricated but topically adjacent ("forty-two ribosomes… Dr Alvarez, 1987") | no | **0.06** | **flagged** |
| Off-topic fabrication (Treaty of Versailles) | no | **0.07** | **flagged** |
| `"Ask students to name three things a plant needs."` | — | — | exempt (pedagogy) |
| **Known limitation — wrong facts that pass:** | | | |
| Inputs and outputs swapped ("uses glucose and oxygen… to produce carbon dioxide and water") | **no** | **0.92** | passes ⚠ |
| Negated ("through which *no* gaseous exchange occurs") | **no** | **1.00** | passes ⚠ |
| Reaction reversed ("ethanol and carbon dioxide are converted into glucose") | **no** | **0.89** | passes ⚠ |
| Negated and replaced ("*not* the nephron but the alveolus") | **no** | **1.00** | passes ⚠ |
| Gas exchange reversed ("oxygen is absorbed and carbon dioxide is released") | **no** | **0.45** | passes ⚠ |

Four of the five inverted facts outscore every genuine paraphrase, so **no
threshold can separate them**. The word-level features drop English stop words,
"no" and "not" included, which is why negation is almost invisible.

Locked in by `tests/test_topical_grounding.py`: the separation margin, the
pedagogy carve-out, and the wrong-fact cases as clearly labelled
known-limitation tests that assert today's behaviour.

> **This check was calibrated, not assumed.** The first implementation reduced
> TF-IDF with `TruncatedSVD` and scored **0.83 on a pure fabrication** — the
> check looked like it worked and did not. Cause: a single chapter yields tens
> of chunks, so SVD retains only a handful of components and the LSA space is
> degenerate — every vector sits ~0.8 from every other. Fix: skip SVD below 200
> documents and down-weight character n-grams to 0.25 (at equal weight they
> impose a ~0.2 similarity floor between unrelated English sentences). The
> failing test is still in the suite.

### Honest limitations

- **It does not check truth.** Inverted facts pass, as the table shows. The
  correct upgrade is an NLI model or an LLM-judge entailment pass. It has to run
  over *all* factual claims, not just the flagged set, because the inverted ones
  are never flagged. The seam is `TopicalGroundingChecker.check`, where every
  claim already carries its nearest source passage. The second tier is not
  built: an unvalidated judge would swap one overclaim for another.
- **Statements under six words are skipped.** "Oxygen is absorbed during
  photosynthesis." is wrong and is never scored at all.
- With the local TF-IDF embedder the signal is lexical, so heavy paraphrase
  depresses scores. Setting `EMBEDDING_BACKEND=api` gives dense semantic
  embeddings; the default threshold is tuned conservatively for the local case.

### Rule checks (deterministic)

Schema conformance is already guaranteed upstream, so Stage 9 spends its
attention on cross-artifact coherence — the thing that actually breaks in a
multi-stage generative pipeline:

core-concept coverage · objective coverage · contiguous period numbering ·
content present for every planned period · non-empty teacher scripts, exit
tickets, checkpoints · activity variety · **activity duration ≤ its period** ·
marks summing to `total_marks` · MCQ option counts · rubrics on long answers ·
solution steps on numericals · answer keys present · every core concept
assessed · diagnostics and remedies on every gap.

---

## Cross-domain versatility

Explicitly graded, so it is explicitly engineered and explicitly tested.
Stage 2 sets `domain_type`, which selects a **domain lens** injected into every
downstream system prompt:

| Lens | Sequencing | Activities | Assessment | Misconception focus |
|---|---|---|---|---|
| **STEM** | Prerequisite-strict; concrete → representational → abstract; never open with the formula | Demonstration, experiment, problem sets | Numerical items with worked solutions | Intuitive-but-wrong physical models |
| **Humanities** | Narrative and causal: context → event → consequence → significance | Source analysis, debate, timelines, map work | Source-based and extended response with argument rubrics | Presentism, single-cause explanation |
| **Language** | Literal → inference → craft → personal response | Dramatised reading, annotation, POV rewriting | Textual-evidence answers + extended response | — |
| **Mixed** | Switch mode within the lesson; make the link explicit | — | — | — |

`tests/test_cross_domain.py` runs the full pipeline on a Class 10 Science
chapter and a Class 10 History chapter and asserts the lenses differ.

---

## Cost-aware parse routing

Per FAQ item 7. The user declares a content profile, or picks *"I'm not sure"*
and the system probes the file cheaply (chars per page, embedded image count,
equation density) and decides.

| Profile | Route | Cost |
|---|---|---|
| Mostly text | PyMuPDF raw text | zero |
| Text with tables | + pdfplumber table grids | local |
| Text with figures | + figure inventory | local |
| Text with equations | + equation-aware density and chunking | local |
| Scanned PDF | **detected and rejected with a clear message** | — |

Every implemented branch is local and free. The routing table is the seam where
a paid vision/OCR parser would slot in — the seam exists, the OCR path does not.

---

## Progress streaming

`ProgressBus` is transport-agnostic: stages push events into an `asyncio.Queue`,
and FastAPI drains it into SSE frames. The CLI consumes the same
bus without any knowledge of HTTP.

```
GET /api/runs/{run_id}/events

data: {"stage": "knowledge_extraction", "progress": 24, "kind": "progress",
       "message": "extracted portion 2/3", "detail": {"concepts": 7}}
```

Two details that matter:

- **Weighted, monotonic progress.** Stages declare weights (content generation
  owns 24% of the bar; publishing owns 3%), so the number reflects real work.
  `test_progress_is_monotonic_and_reaches_100` asserts it never goes backwards.
- **History replay.** A late subscriber is replayed the full event history
  before joining the live stream, so a browser that connects slowly loses
  nothing.

---

## Performance and cost

| Technique | Where | Effect |
|---|---|---|
| Concurrent fan-out | Stage 5 (per period), Stage 7 (graded ∥ formative) | Wall clock is the slowest period, not the sum |
| Bounded concurrency | `LLM_MAX_CONCURRENCY` semaphore | Stays under provider rate limits |
| On-disk response cache | keyed by `(provider mode, model, prompt, schema)` | Re-runs and repairs are free; mock responses can never satisfy a later real-key run |
| Model tiering | `LLM_MODEL` / `LLM_STRONG_MODEL` | Cheap model for classification and formative items; strong model for extraction, planning, content |
| Windowed extraction | Stage 3 | Avoids the mid-context loss that kills recall on 30k-char prompts |
| Retry with jittered backoff | LLM client + API embedder | Survives 429/5xx without a thundering herd |
| Model fallback chain | `LLM_FALLBACK_MODELS` | A dead or exhausted model fails over to the next instead of killing the run |
| Per-stage accounting | `RunManifest.stage_timings` | Every run reports seconds, calls and tokens per stage, plus one USD estimate per run when prices are configured |

Every package carries its own receipt under `run`: orchestrator, the models that
**actually answered** (`models_used`, so a fallback cannot hide behind the
configured name), embedding backend, total seconds, and calls and tokens per
stage. `estimated_cost_usd` is tokens × the `LLM_PRICE_IN` / `LLM_PRICE_OUT` you
configured for `LLM_MODEL`. It is `null` when they are unset or when any other
model answered — the code never guesses a price.

This one is copied from
[`samples/science_life_processes.json`](samples/science_life_processes.json), shortened to one stage:

```json
"run": {
  "run_id": "0a8f5c8ac881",
  "created_at": "2026-12-18T07:46:43.922938Z",
  "model": "gemini-3-flash-preview",
  "models_used": {
    "gemini-3-flash-preview": 13
  },
  "embedding_backend": "local:tfidf",
  "orchestrator": "langgraph",
  "total_seconds": 297.77,
  "estimated_cost_usd": 0.149453,
  "stage_timings": [ ..., {"stage": "content_generation", "seconds": 64.703, "llm_calls": 6, "prompt_tokens": 12880, "completion_tokens": 10686, "cached": 0}, ... ]
}
```

The whole run was 13 calls, 26,788 tokens in and 45,353 out, hidden thinking included.
The cost is an **estimate at Google's paid list price** for this model ($0.50 in /
$3.00 out per 1M tokens, checked 2026-12-18). The run itself used the free tier.

---

## API reference

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/health` | Status, active model, orchestrator, supported formats |
| `POST` | `/api/upload` | multipart upload → `{run_id}`; 413 over `MAX_UPLOAD_MB` |
| `POST` | `/api/runs/{id}/start` | Begin the pipeline with teaching preferences |
| `GET` | `/api/runs/{id}/events` | **SSE** progress stream |
| `GET` | `/api/runs/{id}` | Status, progress, validation summary, manifest |
| `GET` | `/api/runs/{id}/package` | The `TeacherKnowledgePackage` JSON |
| `GET` | `/api/runs/{id}/files/{artifact}` | `package` · `lesson_plan` · `teacher_guide` · `assessment_book` |
| `GET` | `/api/architecture` | Live orchestration graph as Mermaid |

Upload and start are separate endpoints so the browser can open the SSE stream
*before* work begins — otherwise the first stage's events are lost.

**The gateway is local-only unless you give it a token.** Every run spends the
model key, and the gateway has no other access control. With no
`TKP_GATEWAY_TOKEN` set it answers only this machine (loopback), except
`/api/health`; any other caller gets 403. To serve other machines (Docker,
Render), set `TKP_GATEWAY_TOKEN` and send `Authorization: Bearer <token>`.
Browsers from other sites are refused unless listed in `TKP_CORS_ORIGINS`.
A run starts once; uploads are deleted once read, and only the last
`TKP_MAX_RUNS` (50) finished runs and their files are kept.

```bash
RUN=$(curl -sF "file=@chapter.pdf" localhost:8000/api/upload | jq -r .run_id)
curl -sX POST localhost:8000/api/runs/$RUN/start \
     -H 'content-type: application/json' \
     -d '{"declared_profile":"mostly_text","period_length_minutes":40}'
curl -N localhost:8000/api/runs/$RUN/events
curl -s localhost:8000/api/runs/$RUN/package | jq .validation
```

### Clarifying questions

The FAQ permits a few up-front questions. All are **optional** — anything left
blank is inferred from the document, which is the behaviour the brief rewards.
Supplied values are treated as hard constraints: grade override, period length,
max periods, teaching style, class size, resource level, language, curriculum
board, and a free-text focus note.

---

## Configuration

Provider-agnostic: any OpenAI-compatible endpoint (Google Gemini, OpenRouter,
OpenAI, Groq, Together, local vLLM/Ollama). See `.env.example` for the full list.

> **`.env.example` is a template — the app never reads it.** Copy it to `.env`
> first. `python scripts/check_llm.py` diagnoses the whole chain: whether `.env`
> loaded, whether the key authenticates, **which model ids your key can actually
> see** (don't guess — they change), whether JSON mode works, and whether
> embeddings are reachable.

### Google AI Studio (Gemini) keys

A Gemini key is not tied to one model; it grants your project access to the
Gemini family. Use Google's OpenAI-compatible endpoint — the `/openai/` segment
and the trailing slash both matter:

```dotenv
LLM_API_KEY=AIza...
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
LLM_MODEL=gemini-3-flash-preview
LLM_FALLBACK_MODELS=gemini-3.5-flash,gemini-3.5-flash-lite   # optional
LLM_MAX_CONCURRENCY=2      # free tier is rate-limited per minute
EMBEDDING_BACKEND=local
```

`EMBEDDING_BACKEND=local` is the setup every score in this README was measured
with. Dense embeddings are available through `EMBEDDING_BACKEND=api` plus
`EMBEDDING_MODEL`, `EMBEDDING_BASE_URL` and `EMBEDDING_API_KEY`, but the 0.35
threshold has not been calibrated for them.

> **Google retires model generations.** `gemini-2.0-flash` is shut down and
> `gemini-2.5-pro` is deprecated, and free-tier quotas differ per model. Run
> `python scripts/check_llm.py` and pick from the list **your** key can see —
> don't copy names blindly, including from this README.

Stage 5 fans out one call per period, so on a free tier keep
`LLM_MAX_CONCURRENCY=2` — the client already retries 429s with jittered backoff,
but staying under the limit is faster than being throttled. If the primary
model's daily quota is exhausted mid-run, the client walks
`LLM_FALLBACK_MODELS` in order instead of aborting the pipeline.

| Variable | Default | Notes |
|---|---|---|
| `LLM_API_KEY` | — | Empty ⇒ deterministic offline mock |
| `LLM_BASE_URL` | `https://openrouter.ai/api/v1` | Any OpenAI-compatible base |
| `LLM_MODEL` | `google/gemini-3-flash-preview` | OpenRouter spelling, matching the default base URL. On Google's endpoint it is `gemini-3-flash-preview` |
| `LLM_STRONG_MODEL` | empty | Optional quality tier for extraction, planning and content. Empty ⇒ `LLM_MODEL` everywhere |
| `LLM_PRICE_IN` / `LLM_PRICE_OUT` | empty | USD per 1M tokens. Empty ⇒ no cost is recorded |
| `LLM_FALLBACK_MODELS` | — | Comma-separated backups, tried in order on 429/5xx |
| `LLM_MAX_TOKENS` | `16384` | Output cap per call, hidden thinking included. A reply cut off here fails loudly instead of being repaired into partial content |
| `LLM_MAX_CONCURRENCY` | `4` | Fan-out ceiling |
| `EMBEDDING_BACKEND` | `auto` | `auto` · `api` · `local`. Without an embeddings key every setting ends up on local TF-IDF (lexical) |
| `TOPICAL_GROUNDING_THRESHOLD` | `0.35` | Tuned for the local embedder. `FAITHFULNESS_THRESHOLD` still works as a deprecated alias |
| `MAX_UPLOAD_MB` | `10` | Larger uploads are refused with a clear message (API: HTTP 413). |
| `MAX_DOCUMENT_WORDS` | `20000` | Checked after parsing, before any LLM call. This is the cap that bounds LLM spend; `0` disables it |
| `TKP_ORCHESTRATOR` | `auto` | `auto` · `langgraph` · `sequential` |
| `TKP_OFFLINE` | `0` | Force the mock provider |

---

## Testing

The pull request checks build the web app and exercise both sample chapters in Chrome at 390 and 1280 pixels. The browser test uses simulated API responses for upload errors, rate limits and retries. Run it from `frontend/` with Chrome and Python Playwright installed using `npm ci`, `npm run build` and `python check_workbook.py`.

```bash
pytest -q        # 187 tests, hermetic — no network, no API key
```

| File | Tests | Covers |
|---|---:|---|
| `test_parsing.py` | 5 | Heading detection, equation density, stable section ids, unsupported files, **NCERT-style PDF structure preserved through both parse tiers** |
| `test_rag.py` | 3 | Every chunk anchors to a real section; retrieval hits the right section; citations are the chunks the model saw |
| `test_topical_grounding.py` | 25 | Grounded > fabricated by a margin; fabrications flagged; **pedagogy exempted**; mixed text split correctly; everyday words do not exempt a fact; **known limitation: inverted facts pass**; old env var and field names still load |
| `test_manifest.py` | 5 | Totals on disk match the run; cost covers one run only; no USD figure without a configured price; the manifest names the models that answered |
| `test_llm_client.py` | 8 | Mock and real caches never mix; bad keys fail fast; strong tier calls the strong model; fallbacks are attributed |
| `test_pipeline.py` | 11 | All ten stages produce output; package round-trips its schema; teacher constraints honoured; activities fit their periods; marks add up; manifest timings; PDFs render; **progress monotonic to 100** |
| `test_pdf_render.py` | 9 | No markup is printed in any PDF; checkpoint questions print in full; timetable text stays inside its cells; `<` and `&` in the content print as text; the committed sample PDFs match the renderer |
| `test_limits.py` | 4 | Size cap (helper and API 413, nothing left on disk); word cap trips before any LLM call |
| `test_office_guard.py` | 8 | DOCX and PPTX zip bombs (too many words, too much XML, too many paragraphs) refused in seconds, before parsing; ordinary Office files still parse; the demo quotes one length limit |
| `test_text_encoding.py` | 16 | UTF-8, UTF-16, UTF-32 and Windows-1252 text read correctly, with or without a byte-order mark; binary or mixed-encoding files refused, so no replacement characters reach the model |
| `test_cross_domain.py` | 2 | Humanities chapter runs end to end; domain lenses differ |
| `test_demo.py` | 32 | The step-by-step demo gives the same package as a local run; time budget, quota and retry; uploads, signed state, rate limits; the key is never in a response; function pins match |
| `test_gateway.py` | 18 | Gateway answers only this machine without a token and only bearers with one; CORS limited to localhost; a run starts once; start options bounded; every SSE subscriber gets the whole run; runs and files bounded; no server paths in errors or events |
| `test_tfidf.py` | 6 | The NumPy TF-IDF used on Vercel equals scikit-learn's numbers and gives both real samples the same verdict |
| `test_replay_store.py` | 19 | With a shared store a replayed step spends nothing on any instance; a running step is not started twice; failed steps can be retried; without a store the per-instance bound holds; an unreachable store refuses old tokens and lets fresh ones run |
| `test_reliability.py` | 16 | Concurrent and interrupted uploads, validation failures, replay contention, JSON replies the parser must accept, and retrieval budgets |
| **Total** | **187** | |

---

## Deployment

**Vercel** (the public demo: a static page plus one Python function, free plan):
settings, variables and limits are in [DEPLOY.md](DEPLOY.md). The page in `frontend/`
shows the two committed samples first. A live run is optional and split into seven
requests, because Hobby stops a function after 300 seconds.

**Replayed steps.** A live run travels between those requests as a signed token, and
the function keeps nothing of its own. With the optional shared step store below,
each step of a run is claimed once across every instance: a replayed or duplicated
token gets the stored answer back and spends no model request, and a step that
failed can still be retried. Without the store, protection is per instance: an
earlier token can spend one step's model requests again on each instance that has
not seen the run, and Vercel starts more instances under load. If the store is set
but does not answer, tokens issued in the last 15 minutes run with per-instance
protection (a visitor's own run always sends fresh ones), and older tokens are asked
to retry later. `/api/health` reports `"replay_protection": "shared"` or
`"per-instance"`.

**Shared step store (optional, free).** Upstash Redis, reached over its REST API:

1. Sign in or sign up at <https://console.upstash.com>.
2. On the **Redis** tab, click **+ Create Database**. Name it (for example
   `teacher-ai-demo`) and choose the primary region **US East (N. Virginia)**, the
   closest to Vercel's default function region `iad1` (Washington, D.C.). Add no read
   regions. Click **Next**, choose the **Free** plan, and create it.
3. On the database page, open **Connect** and the **REST** tab. Copy
   `UPSTASH_REDIS_REST_URL` (the HTTPS endpoint) and `UPSTASH_REDIS_REST_TOKEN` (the
   token, not the read-only one: the demo writes).
4. In Vercel, open the project, then **Settings → Environment Variables**. Add both
   names with those values for **Production** only, as with the model key, and mark
   the token **Sensitive**. Save.
5. Redeploy (**Deployments**, the latest one, **Redeploy**): variables reach new
   deployments only.
6. Check `https://YOUR-PROJECT.vercel.app/api/health`: it should show
   `"replay_protection":"shared"`. `"per-instance"` means a variable is missing in
   Production or the deployment predates it.

Connecting Upstash through the Vercel Marketplace instead sets `KV_REST_API_URL` and
`KV_REST_API_TOKEN`; the demo reads those too. The free plan's 500,000 commands a
month are far more than the demo needs: about two per step, so 16 a run.

**Render** (`render.yaml` provided — the API as one service):

```bash
render blueprint launch        # set LLM_API_KEY and TKP_GATEWAY_TOKEN in the dashboard
```

**Docker:**

```bash
docker build -t teacher-ai . && docker run -p 8000:8000 --env-file .env teacher-ai
```

Set `TKP_GATEWAY_TOKEN` in `.env` first: requests through `-p` do not arrive on
loopback, so without a token the container answers only `/api/health`.

---

## What is built vs. what is stubbed

Stated plainly, and also machine-readable in every package under
`run.stubbed_features`.

### Built

All ten stages · LangGraph orchestration with a fallback executor · cost-aware
parse routing for PDF/DOCX/PPTX/TXT/MD · structure-aware chunking with section
anchors · blended TF-IDF + BM25 retrieval (dense vectors optional via API) · citation traceability on every generated
artifact · Pydantic-schema-constrained generation with a bounded self-repair
loop · a calibrated topical grounding check (similarity, not entailment) with pedagogy
carve-out · 26 deterministic
cross-artifact rule checks · SSE progress streaming with weighted monotonic
progress · concurrent per-period generation · disk response cache · retry with
jittered backoff · **model fallback chain across providers/quota pools** ·
embedding retry with graceful degradation to local scoring · per-stage
token/cost accounting · JSON + 3 rendered PDFs ·
Vercel demo page + FastAPI + CLI on the same stages · 187 hermetic tests.

### Deliberately not built

| Feature | Status | Why |
|---|---|---|
| **OCR for scanned PDFs** | Routing detects and rejects them with a clear message; no extraction path | NCERT chapters are born-digital text. A real OCR path needs a vision model and a table/equation reconstruction layer — a project of its own |
| **Curriculum board alignment** | `CURRICULUM_BOARD` config flag, passed into prompts; no mapping or scoring | Genuine CBSE/ICSE alignment needs the actual curriculum framework as a second corpus |
| **Multilingual generation** | Prompt-level only (`language` propagates); unevaluated | Would need native-speaker evaluation to claim honestly |
| **Semantic figure/equation extraction** | Figure inventory + equation density; no LaTeX or diagram semantics | Needs a vision model; equation density is enough to drive routing and the STEM lens |
| **Entailment / fact checking** | Topical similarity only; inverted facts pass (see the measured table) | Needs an NLI model or an LLM judge, and a labelled set to validate it against. The seam is `TopicalGroundingChecker.check` |
| **Persistent storage** | In-memory run registry; artifacts on local disk | Single-process demo. Swapping to Redis + object storage is a two-file change |

### The committed samples

Both packages in [`samples/`](samples/) are unedited output of live
`gemini-3-flash-preview` runs on the two short fixture chapters in
`tests/fixtures/`, at the default 0.35 threshold. A package fails when more than 25%
of its checked claims fall below it.

| Sample | Claims below threshold | Validation |
|---|---|---|
| Science — Life Processes | 32 / 150 (21%) | **PASS** |
| History — Nationalism in Europe | 57 / 159 (36%) | **FAIL** |

The history failure is published as it came out; the threshold was not tuned to hide
it. The package lists its 40 lowest-scoring claims. Most are teacher talk
("Today is our final session…"), motivational lines, or true statements reworded away
from the chapter's vocabulary, which a lexical score cannot credit. A few do add
detail the source does not contain: "doctors, and teachers" in the new middle class,
and the 1848 constitution being rejected *by the monarchy* where the chapter only says
it was rejected. Those are what the check is for.

Regenerate with `python scripts/generate_samples.py` (about 13 requests per sample, so
two samples do not fit in a 20-requests-a-day free tier). Use `--only <name>` for one.
Without a key the script writes mock placeholder text and `samples/README.md` says so.

---

## Design decisions and trade-offs

**A fixed DAG, not an autonomous agent.** The dependency order is known. An
agent that rediscovers it every run adds non-determinism and cost for no
reliability gain.

**Generate from the knowledge base, not the raw document.** One clean grounding
boundary; small, cheap per-stage prompts; a reference corpus for validation.
Cost: an extraction miss propagates. Mitigated by windowed extraction, the
strong-model tier on Stage 3, and coverage checks in Stage 9.

**A thin LLM client instead of a framework chat model.** The pipeline needs
"prompt in, schema-valid JSON out" plus retry, cache and accounting. Keeping
that explicit makes the repair loop debuggable — which is the part worth
defending in an interview.

**One call per period rather than one call for all periods.** More calls, more
tokens. Buys fault isolation, higher per-period quality, and bounded wall clock.

**Repair the plan in code, not by re-prompting.** Contiguous numbering, period
caps and unscheduled core concepts are structural invariants. Code enforces
them deterministically and for free; a re-prompt costs money and may fail again.

**Local TF-IDF as the default embedder.** Zero cost, zero setup, works offline,
and — after calibration — genuinely discriminates. It is weaker on paraphrase
than a real embedding model, which is why `EMBEDDING_BACKEND=api` exists and
why the limitation is documented rather than buried.

**Degradable stages continue on failure.** A partial package with an honest
validation error beats a 500. The teacher still gets a lesson plan.

---

## Repository layout

```
app/
  api.py                    FastAPI gateway (upload · start · SSE · download)
  cli.py                    command-line entry point
  config.py                 env-driven settings, no hardcoded constants
  limits.py                 upload size cap for the API
  prompts.py                role prompts · grounding contract · domain lenses
  schemas/                  Pydantic v2 contracts for every stage
    base · document · knowledge · teaching · package
  llm/
    client.py               retry · cache · concurrency · usage accounting
    structured.py           schema-constrained generation + self-repair loop
    mock.py                 deterministic offline provider (schema walker)
  parsing/
    router.py               cost-aware parse routing
    common.py               heading detection · section assembly
    pdf_parser · office_parser · text_parser
  rag/
    chunker.py              structure-aware chunking (section-anchored)
    embedder.py             API embedder + calibrated local TF-IDF fallback
    tfidf.py                the same TF-IDF without scikit-learn, for Vercel
    store.py                vector cosine (TF-IDF by default) + BM25
    retriever.py            retrieval + citation minting
  stages/                   s01 … s10, one file per stage
  validation/
    topical_grounding.py    claim segmentation + topical similarity score
    rules.py                deterministic cross-artifact checks
  orchestrator/
    graph.py                LangGraph runner + sequential fallback
    state.py                PipelineState · TeachingPreferences
    events.py               weighted progress bus (SSE source)
  publishing/pdf_render.py  Lesson Plan · Teacher Guide · Assessment Book
  demo/                     the pipeline in short steps, for the Vercel page
    steps · token · guards  stage groups · signed run state · usage limits
api/                        Vercel function (index.py) and its own requirements
frontend/                   demo page (Vite · React · TypeScript)
vercel.json                 Vercel build and function settings, see DEPLOY.md
scripts/generate_samples.py
scripts/build_demo_pdfs.py  renders the sample PDFs the demo page links to
samples/                    committed sample packages
tests/                      187 hermetic tests + STEM, humanities & PDF fixtures
```
