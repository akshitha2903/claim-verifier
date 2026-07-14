# Claim Verifier — Multi-Agent Claim Verification Engine

Claim Verifier is a production-grade, agentic claim verification engine built in Python. Given any claim (or a document containing claims), the engine decomposes it into atomic assertions and, for each one, runs an **adaptive evidence loop**: it retrieves evidence, judges whether that evidence is actually sufficient to rule, and — if it isn't — reformulates the query and searches again, until it can verify with confidence or honestly abstain. Verified assertions are then reconciled into a final grounded verdict with calibrated confidence.

The loop is the point. Most "multi-agent" projects are fixed pipelines in disguise: the developer wires every step, the LLM just fills in the blanks. Here the LLM controls the flow — it decides whether to search again, with what query, and when to stop. That single decision is what makes the system genuinely agentic rather than a chain of prompts, and it is what makes LangGraph and MCP load-bearing instead of decorative.

---

## 🎯 Core Thesis & Intent

In modern AI engineering, building standard RAG pipelines is commodity. Claim Verifier focuses on the three things that distinguish professional-grade systems from demos:
1. **Genuine Agency, Not a Pipeline**: An LLM-driven control loop decides whether retrieved evidence is sufficient, reformulates the search query when it isn't, retries up to a bounded number of times, and abstains when it must. The flow is chosen at runtime by the model — not hard-coded by the developer. This is the difference between an agent and a script.
2. **Resilience over Fragility**: A self-built gateway layer wraps all LLM calls, implementing exact-match response caching, model routing across Groq tiers, optional provider failover when configured, token/cost tracking, and circuit breakers.
3. **Evaluations as a First-Class Citizen**: A continuous evaluation seam measures claim-level $F_1$ against the public **FEVER benchmark**, tracks retrieval precision/recall, and calibrates confidence scoring.
4. **Guardrailed Outputs**: Knowing when *not* to answer. If the evidence loop exhausts its retries without sufficient grounding, the system returns `not_enough_info` instead of hallucinating a guess.

---

## 🏗️ Architecture

```mermaid
graph TD
    User([Claim]) --> Decompose[1 . Decomposer Agent]
    Decompose -->|fan-out: one branch per assertion| Retrieve[2 . Retriever Agent]
    Retrieve -->|MCP Tool: hybrid RAG| Gate{3 . Evidence Gate<br/>Is evidence sufficient?}

    Gate -->|insufficient AND attempts left| Rewrite[Reformulate Query]
    Rewrite -->|loop back, attempt + 1| Retrieve
    Gate -->|sufficient| Verify[4 . Verifier Agent]
    Gate -->|retries exhausted| Abstain[Abstain: not_enough_info]

    Verify -->|independent dual-model judgment| VModel1[llama-3.3-70b-versatile]
    Verify -->|independent dual-model judgment| VModel2[llama-3.1-8b-instant]
    VModel1 & VModel2 --> Adjudicate[5 . Adjudicator Agent]
    Abstain --> Adjudicate

    Adjudicate --> Output([Grounded Verdict + Citations + Confidence])

    Retrieve -.all LLM calls route through.-> Gateway[[Resilient Gateway:<br/>route - cache - failover - cost]]
    Gate -.-> Gateway
    Verify -.-> Gateway
    Adjudicate -.-> Gateway
```

**The agentic core is the Retrieve → Evidence Gate → Reformulate loop.** The Gate is an LLM-driven decision node with three exits: proceed to verification, loop back with a better query, or abstain. The loop is bounded by a retry cap held in graph state — the agent can search again, but it must also know when to stop. This is the one place where control flow is decided by the model at runtime, and it is why LangGraph (stateful cycles + conditional edges) and MCP (a tool the agent *chooses* to re-invoke) are structurally necessary here rather than ornamental.

The dual-model Verifier is a **reliability** mechanism, not an agency one: two providers judge each assertion independently and the Adjudicator reconciles them, so a single model's error or outage does not silently decide a verdict.

---

## 🛠️ Tech Stack

Every tool below earns its place by doing a job the others can't. If a tool is here only because "real systems use it," that's a liability in an interview — so each line states the actual reason.

* **Backend**: Python 3.12, FastAPI (Async), SQLAlchemy (Async).
* **Agentic Orchestration**: **LangGraph** — needed for the bounded retrieve→gate→reformulate **cycle** and conditional routing (verify / loop / abstain). A linear pipeline would not need it; this one does.
* **Tool Protocol**: **MCP** — retrieval is exposed as a tool that the agent *chooses* to invoke, possibly multiple times per assertion with different queries. The agent calls it; the developer does not hard-wire each call.
* **Vector Store**: **Qdrant** — dense semantic retrieval (the embedding side of hybrid search).
* **Relational Store**: **PostgreSQL** — does real work, not just metadata: (a) the **sparse/BM25 side** of hybrid retrieval via `tsvector` full-text search, and (b) **run persistence** — every verification, its sub-verdicts, evidence, and retry trace are stored for the eval harness and audit trail.
* **Cache & Coordination**: **Redis** — two-tier response caching: (1) **exact-match primary** — SHA-256 hash of the prompt, always checked first, fully deterministic and safe for a verification system; (2) **optional semantic layer** — if a Google API key is present, Gemini embeddings + cosine similarity enable fuzzy cache hits above a configurable threshold. The semantic layer is clearly labelled, opt-in (disabled by default via `cache_enabled_*=False`), and never touches the correctness-critical verify/adjudicate tasks. Redis also holds shared rate-limit counters and circuit-breaker state across replicas.
* **LLM Providers**: Groq API — two Groq models enable independent dual-model verification and cost-tiered routing: `llama-3.3-70b-versatile` for high-stakes tasks (verify, adjudicate) and `llama-3.1-8b-instant` for fast gate/decompose decisions. The gateway's provider abstraction supports Gemini as a drop-in secondary when a Google API key is configured.
* **Evaluations & Observability**: **Ragas** (RAG metrics), **Langfuse** (OpenTelemetry tracing — every retry, gate decision, model choice, and cost is visible per run), **FEVER** (claim-level F1), pytest.

---

## 📅 Roadmap & Implementation Phases

The project is structured in **7 deployable slices**. Every phase must be fully functional and verified before starting the next.

```
┌────────────────────────────────────────────────────────┐
│  Phase 0: Repo Skeleton & Contracts (COMPLETE)        │
│  Setup FastAPI, Pydantic schemas, DB config & tests    │
└───────────────────────────┬────────────────────────────┘
                            ▼
┌────────────────────────────────────────────────────────┐
│  Phase 1: Resilient LLM Gateway (NEXT STEP)            │
│  Dual-provider routing, exact-match cache & failover   │
└───────────────────────────┬────────────────────────────┘
                            ▼
┌────────────────────────────────────────────────────────┐
│  Phase 2: Hybrid RAG Retrieval                         │
│  Qdrant + BM25, query rewriting & cross-encoder rerank │
└───────────────────────────┬────────────────────────────┘
                            ▼
┌────────────────────────────────────────────────────────┐
│  Phase 3: Agentic Core (LangGraph cycle + MCP)         │
│  Decompose, retrieve->gate loop, verify x2, judge      │
└───────────────────────────┬────────────────────────────┘
                            ▼
┌────────────────────────────────────────────────────────┐
│  Phase 4: Evaluation & Calibration Seam                │
│  FEVER test suite, ECE calibration & Langfuse tracing  │
└───────────────────────────┬────────────────────────────┘
                            ▼
┌────────────────────────────────────────────────────────┐
│  Phase 5: Cloud Deployment & Monitoring                │
│  AWS ECS/RDS/S3, structured logs, Kubernetes demo      │
└───────────────────────────┬────────────────────────────┘
                            ▼
┌────────────────────────────────────────────────────────┐
│  Phase 6: Verification & Visibility                    │
│  Interactive UI, project blog post & final metrics     │
└───────────────────────────┬────────────────────────────┘
                            ▼
┌────────────────────────────────────────────────────────┐
│  Phase 7: Deep Integrations                            │
│  Self-hosted vLLM route & generalization benchmarks    │
└────────────────────────────────────────────────────────┘
```

---

## 🔍 Benchmark Dataset — FEVER

All claim-level evaluation runs against the **FEVER (Fact Extraction and VERification)** dataset — a public, gold-standard benchmark of ~185,000 claims sourced from Wikipedia, each pre-labeled `SUPPORTED`, `REFUTED`, or `NOT ENOUGH INFO`, with the exact evidence sentences annotated.

FEVER is the evaluation spine of the project. It provides:
- A free, expert-labeled answer key so every verdict the system produces can be scored objectively.
- Three classes that map directly to the system's output labels — no translation layer needed.
- A widely-cited standard so reported F1 numbers are comparable to published research.

Without a labeled dataset like FEVER, a verification system can only be demonstrated, not measured. The evaluation seam (Phase 4) ingests the FEVER dev set, runs every claim through the pipeline, and reports precision / recall / F1 per class plus Expected Calibration Error (ECE) on the confidence scores. These numbers are the proof the system works — not a screenshot of one correct answer.

---

## 📋 End-to-End Workflow

```
POST /verify {claim}
        │
        ▼
┌──────────────────┐
│  1. Decompose    │  LLM splits claim into atomic checkable assertions
└────────┬─────────┘
         │ fan-out via LangGraph Send API (one parallel branch per assertion)
         ▼
┌──────────────────────────────────────────────────────────────┐
│  Per-assertion branch (runs in parallel)                     │
│                                                              │
│  ┌─────────────┐                                             │
│  │ 2. Retrieve │  MCP tool call → Qdrant (dense) +          │
│  │             │  Postgres BM25 (sparse) → RRF fusion →     │
│  │             │  cross-encoder rerank → top-5 snippets     │
│  └──────┬──────┘                                             │
│         │                                                    │
│         ▼                                                    │
│  ┌──────────────────┐                                        │
│  │ 3. Evidence Gate │  LLM decision node — three exits:      │
│  └──────┬───────────┘                                        │
│         ├── sufficient ──────────────────────────────────┐  │
│         ├── retry (attempts < max) → rewrite query ──┐   │  │
│         │     └─────────────────────────────────────▶ │   │  │
│         │                                    (loop to Retrieve) │
│         └── exhausted ──────────────────────────────┐ │   │  │
│                                                     │ │   │  │
│  ┌──────────────────────────────────────────────┐  │ │   │  │
│  │ 4. Verify (on sufficient evidence)           │◀─┘─┘   │  │
│  │    asyncio.gather → two Groq models in       │        │  │
│  │    parallel → two independent verdicts       │        │  │
│  └──────────────────────────┬───────────────────┘        │  │
│                             │                            │  │
│  ┌──────────────────────┐   │                            │  │
│  │ Abstain (NEI)        │◀──────────────────────────────┘  │
│  └──────────────────────┘   │                               │
└─────────────────────────────┼───────────────────────────────┘
                              │ fan-in: reducer merges all branch verdicts
                              ▼
                   ┌──────────────────┐
                   │  5. Adjudicate   │  reconcile dual-model disagreements
                   │                  │  weakest-link rule across assertions
                   │                  │  LLM call for citations
                   └────────┬─────────┘
                            │
                            ▼
                   Persist to Postgres
                   (claim, assertions, evidence,
                    retry trace, both model verdicts,
                    final verdict — eval + audit source)
                            │
                            ▼
             {label, confidence, citations}
```

**Every LLM call in steps 1, 3, 4, 5 routes through the Gateway:**
`route → cache check (Redis, exact-match SHA256) → rate limit → call primary → retry with backoff → failover to secondary → circuit breaker → cost tracking → cache write`

**Every run is traced in Langfuse:** each node, each retry iteration, gate decision, model chosen, cache hit/miss, token count, and cost — one trace tree per `/verify` call.

---

## 🔄 Development Workflow

Every phase must be fully functional and verified before starting the next:
1. **Plan & Design**: Draft design files and schemas before writing code.
2. **Implement**: Type-safe, async Python throughout.
3. **Verify**: `pytest` + `ruff check` gate every change.
4. **Benchmark**: Capture throughput, cost-per-claim, and accuracy metrics before moving on.

---

## 📊 Evaluation Commands

All three eval scripts require the Docker stack (`docker compose up`) and an ingested FEVER corpus (`python scripts/ingest_fever.py`).

### Retrieval recall@k (fast, no LLM calls)
```bash
python scripts/eval_retrieval.py --k 10 --subset-size 500
# Prints: Recall@10: X.XXX  (fraction of claims where ≥1 gold evidence sentence was retrieved)
```

### End-to-end FEVER verdict accuracy (F1 / ECE)
```bash
python scripts/eval_fever.py --subset-size 100
# Prints per-class precision/recall/F1, macro-F1, accuracy, ECE
```

### Ragas RAG quality metrics
```bash
python scripts/eval_ragas.py --subset-size 20 --output results/ragas.json
# Prints: LLMContextRecall, ContextPrecision, Faithfulness, AnswerRelevancy
# Uses Groq (llama-3.3-70b-versatile) as the Ragas judge LLM — same GROQ_API_KEY
```

| Ragas metric | What it measures |
|---|---|
| **LLMContextRecall** | Did retrieval surface the evidence the verifier actually needed? |
| **ContextPrecision** | Of what was retrieved, how much was used/relevant? |
| **Faithfulness** | Does the verdict reasoning stay grounded in retrieved snippets? |
| **AnswerRelevancy** | Is the reasoning actually responsive to the assertion? |

### Regression tests (CI, no live services required)
```bash
pytest tests/test_eval_regression.py -v
# Fully mocked golden-claim tests: SUPPORTED / REFUTED / NEI paths
# Gate-loop regression tests and ECE unit tests
# Runs in GitHub Actions CI on every PR
```

> **Eval numbers (fill in after first run):**
> | Metric | Value |
> |---|---|
> | FEVER Accuracy | TBD |
> | FEVER Macro-F1 | TBD |
> | ECE (10 bins) | TBD |
> | Retrieval Recall@10 | TBD |
> | Ragas Faithfulness | TBD |
> | Ragas Context Recall | TBD |
