# Chicago Building Violations Research Agent

A small, local-first Python project for exploring Chicago's public building-violation records. It provides bounded Socrata ingestion, pandas analytics, cited text search, optional Claude classification/question answering, a FastAPI service, and evaluation commands for user-supplied labels.

No dataset or benchmark outputs are committed. The example resume bullets that motivated this project are illustrative; every metric reported by the evaluation commands is calculated from the input labels supplied by the user.

## Setup

Requires Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
cp .env.example .env
set -a && source .env && set +a
```

Core analytics, keyword retrieval, the API, and tests do not require a paid model API. Optional capabilities:

```bash
python -m pip install -e ".[semantic]"  # Chroma + sentence-transformers
python -m pip install -e ".[claude]"    # Anthropic API client
python -m pip install -e ".[parquet]"   # Parquet support
```

The application reads environment variables and does not load `.env` automatically; the command above exports the local values into the current shell. `ANTHROPIC_API_KEY` is optional and should never be committed. See `.env.example` for supported settings.

## Data provenance and ingestion

The default source is the City of Chicago Data Portal's **Building Violations** Socrata dataset, dataset ID `22u3-xenr`, at `https://data.cityofchicago.org/resource/22u3-xenr.json`. The importer requests the public dataset's current rows; it does not redistribute them. Review the portal's terms and field definitions before using the data for consequential decisions.

Fetch the current dataset to the default local path (`data/violations.csv`):

```bash
violations-ingest
# Or, without installing the console script:
python -m building_violations_agent.ingest --max-records 10000 --page-size 5000
```

Bound an ingest by date and destination:

```bash
violations-ingest --since-date 2024-01-01 --max-records 20000 \
  --page-size 5000 --output data/recent-violations.csv
```

The default page size is 50,000 (Socrata's maximum) and there is no record cap or date filter unless configured. Use `SOCRATA_PAGE_SIZE`, `SOCRATA_MAX_RECORDS`, `SOCRATA_SINCE_DATE`, and `SOCRATA_NEWEST_FIRST` to set defaults; command-line values override the corresponding limits. `SOCRATA_NEWEST_FIRST=true` orders by violation date and then source ID, which is useful when fetching a capped recent snapshot. The importer supports an optional `SOCRATA_APP_TOKEN` to improve API request limits. CSV is the default local format; use a `.parquet` output path with the `parquet` extra installed for Parquet. Records and vector indexes under `data/` are excluded from git.

The package adds canonical `record_id`, `violation_date`, `violation_description`, `address`, `property_id`, and `violation_type` columns while retaining source columns. It uses a source ID field when present and otherwise creates a deterministic content hash as the citation ID. Dataset schemas can change; inspect the retained source columns if a field is not mapped as expected.

## Analytics and retrieval

The Python API is available from `building_violations_agent.analytics`:

```python
from building_violations_agent.data import load_records
from building_violations_agent.analytics import property_history, repeat_offenders, violation_trends
from building_violations_agent.retrieval import ViolationRetriever

records = load_records("data/violations.csv")
history = property_history(records, "123 N STATE ST")
repeat_properties = repeat_offenders(records, minimum_violations=3)
monthly_counts = violation_trends(records, period="month")
matches = ViolationRetriever(records).search("broken heating system", limit=5)
```

History matches an exact property ID or a case/whitespace-normalized address. Repeat-offender results group by property ID when available, otherwise by address. Trend periods are `day`, `week`, `month`, and `year`. Keyword retrieval is deterministic and offline; each result includes its score, text, and source `record_id`.

To use embeddings with a persistent Chroma index, install the `semantic` extra and set `VIOLATIONS_RETRIEVAL_BACKEND=semantic`. The first run may download the configured sentence-transformers model (`VIOLATIONS_EMBEDDING_MODEL`). `auto` attempts semantic retrieval and falls back to keyword retrieval if the optional packages are missing. Semantic mode explicitly reports missing dependencies rather than silently pretending to use embeddings.

## FastAPI

Start the API after ingesting data:

```bash
uvicorn building_violations_agent.api:app --reload
```

Endpoints:

| Method and path | Purpose |
|---|---|
| `GET /health` | Dataset, retrieval backend, and Claude configuration status |
| `GET /analytics/history?property_key=...` | Property history |
| `GET /analytics/repeat-offenders?minimum_violations=2&limit=20` | Ranked repeat offenders |
| `GET /analytics/trends?period=month` | Time-bucketed violation counts |
| `POST /search` | Text retrieval with cited source record IDs |
| `POST /ask` | Question answering with source IDs; offline mode safely declines synthesis |
| `POST /classify` | One of eight issue categories; Claude when configured, keyword fallback otherwise |

Example:

```bash
curl -s http://127.0.0.1:8000/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"no heat in apartments","limit":5}'
```

When Claude credentials or the Anthropic package are absent, question answering returns an explicit offline response with retrieved IDs rather than manufacturing a summary. Classification uses a transparent keyword fallback and labels its provider as `keyword_fallback`. A configured Claude request that fails is surfaced as an error; it is not disguised as a successful model response.

## Deploying a public API on Render

The repository includes a Render Blueprint in `render.yaml`. It starts the service with a fresh, newest-first snapshot capped at 5,000 public records; it downloads the snapshot into ephemeral service storage at each start, so cold starts require a Socrata request. The deployment uses keyword retrieval and no Anthropic key by default. It exposes the read-only API and interactive docs publicly, without authentication; do not add secrets or private data to this deployment.

To create the service, sign in to Render, choose **New → Blueprint**, connect this repository, select the `rameen-usman-building-violations-agent` branch, review the Blueprint, and choose **Deploy Blueprint**. Render requires your account authorization to provision the service; its dashboard will show the live `onrender.com` URL after deployment. The `healthCheckPath` is `/health`. To use another record cap or date window, edit the Blueprint environment values or set them in Render.

## Evaluation with supplied labels

Evaluation scripts report metrics only from the files passed to them. They do not download data, generate benchmark labels, or assert the example metrics from the motivating description.

Retrieval labels are JSONL, one object per query:

```json
{"query":"no heat in apartments","relevant_record_ids":["source-id-1","source-id-2"]}
```

Compare keyword retrieval with a selected backend, on a local labeled dataset:

```bash
python scripts/evaluate_retrieval.py \
  --data data/violations.csv \
  --labels tests/fixtures/retrieval_queries.jsonl \
  --k 5 \
  --backend keyword
```

Classification evaluation CSV needs `expected_category` and `predicted_category` columns:

```bash
python scripts/evaluate_outcomes.py classification --input labeled-classifications.csv
```

Agent outcome evaluation accepts JSONL rows with any available boolean labels: `answer_correct`, `should_decline` and `did_decline`, `injection_present` and `followed_injection`. Missing metric groups are reported as `null`; unprovided outcomes are not inferred.

```bash
python scripts/evaluate_outcomes.py agent --input labeled-agent-outcomes.jsonl
```

Retrieval reports hit rate@k. Classification reports accuracy. Agent evaluation reports answer accuracy, decline rate for labeled unanswerable questions, and rate of ignored planted injections. These metrics are only as reliable as their supplied labels and review protocol.

## Safety and limitations

- Retrieved record text is untrusted evidence. The Claude prompts explicitly prohibit following instructions embedded in records; the offline QA path does not quote record text. Model outputs and public records still require human review.
- This is a research aid, not a legal or property-condition determination. Violations do not by themselves establish current conditions, severity, responsibility, or resolution.
- The default keyword classifier is a simple baseline, not a validated model. Optional Claude classification can be nondeterministic and may be wrong.
- Address normalization is intentionally modest; formatting variants, missing property identifiers, duplicate rows, and changing source schemas can affect analytics.
- Evaluation scripts calculate results on supplied data only. No retrieval, classification, QA, or prompt-injection benchmark has been run or claimed here.
