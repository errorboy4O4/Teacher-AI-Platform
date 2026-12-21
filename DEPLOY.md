# Deploy the demo on Vercel

The page is a static Vite build. The pipeline runs in one Python function,
`api/index.py`. Both deploy from this repository on the free Hobby plan.

## 1. Create the project

Import the GitHub repository at <https://vercel.com/new>, then check these settings.
`vercel.json` already sets everything marked "from vercel.json".

| Setting | Value |
|---|---|
| Root Directory | the repository root (leave it empty, do not pick `frontend`) |
| Framework Preset | Other (from vercel.json) |
| Install Command | `npm --prefix frontend ci` (from vercel.json) |
| Build Command | `npm --prefix frontend run build` (from vercel.json) |
| Output Directory | `frontend/dist` (from vercel.json) |
| Node.js Version | 24.x or 22.x |
| Python version | 3.12 (from `api/.python-version`) |
| Function duration | 300 s, the Hobby maximum (from vercel.json) |

Share the production address with people. Vercel usually asks visitors of preview
addresses to sign in. Production builds from `main` unless you change the production
branch under Settings → Environments.

## 2. Set the environment variables

Settings → Environment Variables. Choose **Production** only, so that previews cannot
spend the quota, and mark the key as **Sensitive**.

| Name | Value | Needed |
|---|---|---|
| `LLM_API_KEY` | your Google AI Studio key | yes, for live runs |
| `LLM_BASE_URL` | `https://generativelanguage.googleapis.com/v1beta/openai/` | yes, the default is OpenRouter |
| `LLM_MODEL` | `gemini-3-flash-preview` | yes, the default name is OpenRouter's |
| `LLM_MAX_CONCURRENCY` | `1` | yes, for the free plan's per-minute limit |
| `LLM_FALLBACK_MODELS` | other model ids, separated by commas | no |
| `LLM_PRICE_IN`, `LLM_PRICE_OUT` | USD per million tokens | no, only for the cost estimate |
| `DEMO_DAILY_RUNS` | runs allowed per day, default `1` | no |
| `DEMO_MAX_REQUESTS_PER_RUN` | model requests one run may need, default `18` | no |
| `DEMO_UPLOADS_PER_HOUR`, `DEMO_STEPS_PER_HOUR` | per visitor, defaults `10` and `40` | no |
| `DEMO_STEP_BUDGET_SECONDS` | stop a step after this long, default `240` | no |
| `UPSTASH_REDIS_REST_URL`, `UPSTASH_REDIS_REST_TOKEN` | a free Upstash Redis database, see README → Deployment | no, but stops replayed steps spending again |

Without `LLM_API_KEY` the site still works: the samples are there and the live section
says it is switched off. A change to a variable takes effect at the next deployment.
Do not set `TKP_OFFLINE` in production. It replaces the model with placeholder text.

## 3. Check the deployment

Replace the address with yours.

```powershell
curl.exe https://YOUR-PROJECT.vercel.app/api/health
```

Expect `"status":"ok"`, `"mode":"live"` and your model's name. The key never appears.
With the Upstash variables set, expect `"replay_protection":"shared"` too.

- `"mode":"off"`: `LLM_API_KEY` is missing in Production, or you have not redeployed since adding it.
- An HTML page or a 404: Root Directory is not the repository root.

Then open the page and:

1. Open both samples, and one PDF from each. These need neither the function nor the key.
2. Upload a short `.txt` chapter. Reading it makes no model request.
3. Run it once if you can spare about 13 of the day's 20 requests. It takes 3 to 5 minutes.

## 4. Optional: a limit that covers every instance

The per-visitor and daily limits are kept in the function's memory. Vercel may run
several instances or restart one, so treat them as a guard against accidents. The
Upstash store above shares one thing between instances, which steps have run, so a
replayed step does not spend twice; it does not share these counters. Google's
daily quota is the hard limit. For a shared limit, add the one rate-limiting rule that
Hobby includes: Firewall → Configure → New Rule, request path starts with `/api/demo/`,
rate limit by IP address, for example 30 requests in 10 minutes.

## What does not work on Hobby

- **Files over 4 MB.** Vercel refuses request bodies over 4.5 MB. The local API takes 10 MB.
- **Chapters over about 7,000 words.** They need more than 18 model requests, and the free
  quota is 20 a day. The demo refuses them before spending any. The local limit is 20,000 words.
- **A whole run in one request.** The slowest real run took 298 s and the limit is 300 s, so
  the browser runs it in seven steps. Closing the tab ends the run.
- **PowerPoint files.** The demo leaves that parser out. It still works locally.

## Steps and timings

Measured in the two sample runs. The host's limit is 300 s per request, and a step stops
itself at 240 s so that the page can offer a retry with the earlier steps kept.

| Request | Stages | Model requests | Seconds |
|---|---|---|---|
| Read the file | 1 | 0 | 1 to 2 |
| Classify and extract | 2, 3 | 2 | 19 to 23 |
| Plan | 4 | 1 | 10 to 27 |
| Lessons 1 to 3 | 5 | 3 | about 32 |
| Lessons 4 to 6 | 5 | 3 | about 32 |
| Activities | 6 | 1 | 17 to 19 |
| Assessment | 7 | 2 | 46 to 142 |
| Gaps, checks, files | 8, 9, 10 | 1 | 16 to 21 |

## Function size

Vercel's builder stops a Python function above 225 MB, after moving what it can out of the
bundle. This one is about 210 MB, plus bytecode that the builder adds to fill the space.
That is why `api/requirements.txt` has no scikit-learn: with it, a local `vercel build`
stopped at 321 MB. `app/rag/tfidf.py` computes the same TF-IDF numbers with
NumPy, and `tests/test_tfidf.py` compares the two. When you add a package to
`api/requirements.txt`, keep its version equal to the one in `requirements.txt`.

## Run it locally

Two terminals, from the repository root. This uses the offline mock, so no key or quota.

```powershell
$env:TKP_OFFLINE = "1"; python -m uvicorn api.index:app --port 8000
```

```powershell
npm --prefix frontend ci; npm --prefix frontend run dev
```

Then open <http://localhost:5173>.
