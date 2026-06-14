# Post-Launch Checklist

Things to do **after Phases 0–6 are complete** (core product built and deployed). Use this as a final hardening and visibility pass — not something to tackle mid-build.

---

## 1. README — make it interview-ready

The README should reflect **what actually exists**, with real numbers — not the north-star plan.

- [ ] Add a **Current status** section (what works today vs. planned)
- [ ] Add **Quick start** (prerequisites, `docker compose up`, `pytest`, hitting `/health` and `/verify`)
- [ ] Add **Project structure** (`backend/`, `tests/`, `evals/`, etc.)
- [ ] Replace placeholder architecture copy with **headline metrics**:
  - FEVER claim-level F1 (by class: supported / refuted / not-enough-info)
  - Gateway p50 / p95 / p99 latency and throughput
  - Cache hit rate and % cost saved
  - Retrieval recall@k
  - Confidence calibration (ECE)
- [ ] Add a **Key design decisions + tradeoffs** section (decomposition, dual-model verify, abstain policy, gateway-first)
- [ ] Fix phase wording (8 phases, 0–7) and remove anything that oversells incomplete work
- [ ] Add author link: [akshitha2903](https://github.com/akshitha2903)
- [ ] Add CI badge once workflows are expanded
- [ ] Add license if the repo is public

---

## 2. CI — expand what it answers

### What CI does today

CI answers:

> *"Can this code be installed on a clean machine, does it follow basic Python quality rules, and does the health endpoint still work?"*

It does **not** answer:

> *"Is the claim verifier accurate? Does production work? Are the databases connected?"*

### What CI should answer after launch

- [ ] **Install & lint** (keep existing): `pip install`, `ruff check`
- [ ] **Unit tests** per module:
  - Gateway (routing, cache, failover, circuit breaker mocks)
  - RAG (chunking, hybrid retrieval, rerank scoring)
  - Agents (decomposer, verifier, adjudicator with mocked LLM responses)
  - Schemas and aggregation rules
- [ ] **Integration tests** (Docker Compose in CI or testcontainers):
  - Postgres connects and migrations apply
  - Redis semantic cache read/write
  - Qdrant retrieval against a small fixed corpus
  - Full `POST /verify` end-to-end with mocked or recorded LLM responses
- [ ] **Eval regression gate** (Phase 4 seam wired into CI):
  - Fixed small eval set runs on every PR
  - Fail CI if F1 or retrieval recall drops below a threshold
  - Report Ragas metrics as CI artifacts
- [ ] **Docker smoke test**:
  - `docker compose up` (or build image)
  - Hit `/health` and `/verify` against the running container
- [ ] Optional: **accuracy job** on a schedule (nightly) for full FEVER dev run — too slow for every PR

### CI vs. production confidence

| Question | Covered by |
|----------|------------|
| Code quality | Ruff |
| Units work in isolation | Unit tests |
| Services connect | Integration tests + Docker smoke |
| Verdict quality | Eval regression + FEVER harness |
| Live deploy healthy | CD smoke test (see §4) |

---

## 3. Tests — full coverage map

Add tests as each phase ships; **enforce them in CI** at launch.

### Gateway (Phase 1)

- [ ] Provider adapter request/response normalization
- [ ] Routing policy per `task_type`
- [ ] Semantic cache hit / miss
- [ ] Failover when primary provider fails
- [ ] Rate limiter and circuit breaker trip + recovery
- [ ] Token and cost accounting

### RAG (Phase 2)

- [ ] Corpus ingestion and chunk storage
- [ ] Dense + BM25 hybrid retrieval
- [ ] Reranker ordering
- [ ] Query rewriting improves recall (regression set)
- [ ] `rag.retrieve()` returns ranked `Evidence` with sources

### Agents (Phase 3)

- [ ] Decomposer splits compound claims correctly (labeled set)
- [ ] LangGraph fan-out / fan-in state flow
- [ ] Verifier runs two models independently
- [ ] Adjudicator resolves disagreement and attaches citations
- [ ] `not_enough_info` returned when evidence is weak (guardrail tests)
- [ ] `POST /verify` returns valid `ClaimVerdict` JSON

### Eval (Phase 4)

- [ ] FEVER harness produces F1 by class
- [ ] Ragas metrics run without error
- [ ] Calibration / ECE computation
- [ ] Langfuse trace present for a sample run

### Infrastructure

- [ ] `docker compose up` brings up Postgres, Redis, Qdrant, backend
- [ ] Health and verify endpoints respond inside the container
- [ ] `.env.example` documents all required variables

---

## 4. CD — Continuous Deployment pipeline

Today we have **CI only** (lint + test). After launch, add **CD** so green `main` deploys automatically.

### Trigger

- [ ] On push to `main` after CI passes, or on manual workflow dispatch for production

### Pipeline steps (in order)

1. [ ] **Build** Docker image from `backend/Dockerfile`
2. [ ] **Push** image to registry (AWS ECR, or Railway / Render equivalent)
3. [ ] **Run DB migrations** (Postgres schema, corpus metadata)
4. [ ] **Deploy** to target:
   - AWS ECS/Fargate (primary plan in spec), or
   - Railway / Render for a simpler public demo
5. [ ] **Smoke test** deployed URL:
   - `GET https://your-app.com/health` → 200
   - `POST https://your-app.com/verify` with a fixed test claim → expected verdict shape
6. [ ] **Rollback** on smoke failure (revert to previous task definition / image tag)
7. [ ] **Notify** on success/failure (GitHub deployment status, Slack, or email)

### Secrets & config (GitHub Actions)

- [ ] Store in GitHub Secrets: API keys, ECR credentials, AWS role, DB URL
- [ ] Never commit `.env` or credentials

### Observability after deploy

- [ ] Structured logs in CloudWatch (or host equivalent)
- [ ] At least one alert (error rate, health check failure, high latency)
- [ ] Langfuse traces reachable for production runs

---

## 5. Visibility & portfolio (Phase 6 carry-over)

- [ ] Pin repo on [GitHub profile](https://github.com/akshitha2903)
- [ ] Minimal demo UI (paste claim → verdict, sub-assertions, evidence, confidence)
- [ ] One blog post / article: problem, architecture, hardest sub-problem, real numbers
- [ ] Resume bullets filled with measured metrics (not placeholders)

---

## 6. Optional depth (Phase 7 — only if time remains)

- [ ] vLLM self-hosted route in gateway
- [ ] Second benchmark (AVeriTeC / SciFact) for generalization story
- [ ] Bedrock as additional provider route

---

## Quick reference: CI today vs. CI/CD at launch

```
TODAY (CI only)
  push/PR → install → ruff → pytest (1 health test)

AT LAUNCH (CI/CD)
  push/PR → install → ruff → unit tests → integration tests → eval regression
  merge to main → build image → push ECR → migrate → deploy ECS → smoke test URL
```

---

*Complete core phases first. Return to this checklist for the final polish pass.*
