# AI Product Builder

[![CI](https://github.com/Tomar606/AI_Product_Builder/actions/workflows/ci.yml/badge.svg)](https://github.com/Tomar606/AI_Product_Builder/actions/workflows/ci.yml)

A hands-on build log that starts at Python basics and ends with a working AI backend: document Q&A with cited sources, tool-calling agents, an eval runner and a small Next.js frontend. Built between May and August 2026, one step per commit.

## What it does

- **Document Q&A (RAG).** Documents are split into overlapping chunks, embedded, and stored in PostgreSQL with pgvector. `/ask` retrieves the closest chunks, answers only from them, and returns the IDs of the chunks it cites. Any ID the model was not given is dropped. If the answer is not in the documents, the model is told to say so.
- **Agents, built twice.** The same contacts assistant is written first as a plain tool-calling loop with a step limit (`/agent`), then as a LangGraph graph (`/agent/graph`), so the two approaches can be compared side by side. Both stop after `max_steps` model calls (default 10, at most 25) and report every tool call with its own result.
- **Two-step research flow.** `/research` runs a researcher node that finds relevant chunks, then a writer node that turns them into a structured report.
- **Swappable model provider.** `llm_provider.py` puts OpenAI and Gemini behind one function, chosen with an environment variable. `/summarize` uses it; the other endpoints call OpenAI directly.
- **Evals.** `evals/run_evals.py` scores `/ask` on keyword coverage, on refusing questions the documents cannot answer, and with a second model acting as judge.
- **Scheduled digest.** `automations/daily_digest.py` calls `/ask` on a schedule and appends the answer to a markdown log.

## Endpoints

Every endpoint needs an `X-API-Key` header.

| Endpoint | Purpose |
|---|---|
| `GET /contacts`, `POST /contacts` | List (with optional age filters) and create contacts |
| `GET`, `PUT`, `DELETE /contacts/{name}` | Read, update and delete one contact |
| `POST /summarize` | Structured summary: topics, sentiment, reading time |
| `POST /documents`, `GET /documents` | Store and list documents |
| `GET /search` | Semantic search over chunks |
| `POST /ask` | Grounded answer with cited chunk IDs |
| `POST /ask/stream` | The same question flow, streamed as plain text |
| `POST /agent` | Contacts agent, hand-written tool loop |
| `POST /agent/graph` | Contacts agent, LangGraph version |
| `POST /research` | Researcher and writer graph |

## Stack

Python, FastAPI, Pydantic, SQLAlchemy, PostgreSQL with pgvector, OpenAI, Gemini, LangGraph, Next.js, TypeScript, Tailwind CSS.

## Run it

You need Python, PostgreSQL with the [pgvector](https://github.com/pgvector/pgvector) extension, Node.js and an OpenAI API key.

**1. Database**

```bash
createdb ai_product_builder
psql ai_product_builder -c "CREATE EXTENSION vector"
```

**2. API**

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Copy the settings file and fill in your keys:

```bash
cp .env.example .env
```

```bash
uvicorn api:app --reload --port 8081
```

Tables are created on first start. Interactive docs are at `http://127.0.0.1:8081/docs`.

**3. Ask something**

```bash
curl -X POST http://127.0.0.1:8081/documents \
  -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" \
  -d '{"text": "pgvector is a PostgreSQL extension for storing and searching embeddings."}'

curl -X POST http://127.0.0.1:8081/ask \
  -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" \
  -d '{"question": "What is pgvector?"}'
```

Set `API_KEY` in your shell first, to the same value as in `.env`.

**4. Frontend (optional)**

Create `web/.env.local`:

```bash
NEXT_PUBLIC_API_URL=http://127.0.0.1:8081
NEXT_PUBLIC_API_KEY=the-same-API_KEY
```

```bash
cd web
npm install
npm run dev
```

`NEXT_PUBLIC_` values are visible in the browser, so this setup is for local use only.

**5. Evals and digest (optional)**

```bash
python evals/run_evals.py
python automations/daily_digest.py
```

The eval questions in `evals/qa_dataset.json` cover pgvector, FastAPI, PostgreSQL and async Python, so add documents on those topics first. If a question cannot be asked (the API is down, a timeout), the runner reports it, leaves it out of the averages instead of scoring it as zero, and exits with 1. The digest runs every 30 seconds by default for demo purposes; the daily schedule is noted in the file.

## Tests

The tests run the API against a real Postgres database and replace the OpenAI calls, so they need no key and cost nothing. They clear their database on every run, so keep it separate.

```bash
createdb ai_product_builder_test
psql ai_product_builder_test -c "CREATE EXTENSION vector"
pip install pytest
pytest
```

`tests/test_evals.py` checks the eval scoring (refusal detection, keyword coverage, averages, exit code) and needs no database.

## Known limits

- `/ask/stream` streams plain text and does not return cited chunk IDs; use `/ask` when you need sources.
- One shared API key and one shared contacts table: there are no per-user accounts.
- Only `/summarize` goes through the provider switch; the other endpoints need an OpenAI key.
- `k` for `/search` and `/ask` must be between 1 and 20.

## Project layout

```
api.py              FastAPI app: contacts, document Q&A, agents, research
llm_provider.py     OpenAI and Gemini behind one chat function
tests/              API tests against Postgres
evals/              Eval questions and runner
automations/        Scheduled digest
web/                Next.js frontend for /ask
learning/           The first weeks: Python exercises and first API calls
```
