# Claim Verifier — Multi-Agent Claim Verification Engine

Claim Verifier is a production-grade, multi-agent claim verification engine built in Python. Given any claim (or a document containing claims), the engine decomposes it into atomic assertions, retrieves evidence in parallel via a hybrid RAG pipeline, verifies assertions using independent LLM judgments, and adjudicates the final grounded verdict with calibrated confidence.

---

## 🎯 Core Thesis & Intent

In modern AI engineering, building standard RAG pipelines is commodity. Claim Verifier focuses on the **production reliability and evaluation layers** that distinguish professional-grade systems:
1. **Resilience over Fragility**: A self-built gateway layer wraps all LLM calls, implementing semantic caching, automated failovers across different providers (Anthropic & Gemini), token/cost tracking, and circuit breakers.
2. **Evaluations as a First-Class Citizen**: A continuous evaluation seam measures claim-level $F_1$ against the public **FEVER benchmark**, tracks retrieval precision/recall, and calibrates confidence scoring.
3. **Guardrailed Outputs**: Knowing when *not* to answer. If evidence is insufficient, the system returns `not_enough_info` instead of hallucinating a guess.

---

## 🏗️ Architecture

```mermaid
graph TD
    User([User Request]) --> GatewayRoute[Gateway Router]
    GatewayRoute --> Graph[LangGraph Orchestrator]
    
    subgraph Agent Layer
        Graph --> Decomposer[1. Decomposer Agent]
        Decomposer -->|Split into Assertions| ParallelAssert[Assertions 1..N]
        
        ParallelAssert -->|Parallel Fan-out| Retriever[2. Retriever Agent]
        Retriever -->|MCP Tool| RAG[RAG Layer]
        
        RAG --> Verifier[3. Verifier Agent]
        Verifier -->|Independent Dual-Model Run| VModel1[Claude 3.5 Sonnet]
        Verifier -->|Independent Dual-Model Run| VModel2[Gemini 1.5 Pro]
        
        VModel1 & VModel2 -->|Fan-in| Adjudicator[4. Adjudicator Agent]
    end
    
    subgraph Gateway Layer
        AllLLMCalls[All Agent LLM Calls] --> Gateway[Resilient Gateway API]
        Gateway --> Cache{Semantic Cache?}
        Cache -->|Hit| ReturnCache[Cached Response]
        Cache -->|Miss| CallLLM[Provider Call]
        CallLLM --> Failover{Failover?}
        Failover -->|Primary Failed| Secondary[Backup Provider]
        CallLLM & Secondary --> Circuit[Circuit Breakers & Rate Limiters]
        Circuit --> CostTracker[Token & Cost Tracking]
    end

    Adjudicator --> Output([Grounded Verdict + Citations + Confidence])
```

---

## 🛠️ Tech Stack

* **Backend**: Python 3.12, FastAPI (Async), SQLAlchemy (Async), PostgreSQL
* **Agentic Orchestration**: LangGraph, Model Context Protocol (MCP)
* **Vector Store & Cache**: Qdrant (Dense Retrieval), Redis (Semantic Cache & Rate Limiting)
* **LLM Gateways**: Anthropic API (Claude), Google Gemini API
* **Evaluations & Observability**: Ragas, Langfuse (OpenTelemetry Tracing), pytest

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
│  Dual-provider routing, semantic caching & failover    │
└───────────────────────────┬────────────────────────────┘
                            ▼
┌────────────────────────────────────────────────────────┐
│  Phase 2: Hybrid RAG Retrieval                         │
│  Qdrant + BM25, query rewriting & cross-encoder rerank │
└───────────────────────────┬────────────────────────────┘
                            ▼
┌────────────────────────────────────────────────────────┐
│  Phase 3: LangGraph Agent Core                         │
│  Decomposer, Parallel Retriever, Verifiers, Adjudicator│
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

## 🔄 Development Workflow

To ensure high-quality software delivery, every iteration follows this sequence:
1. **Plan & Design**: Draft design files/schemas.
2. **Implement**: Code features with type-safety and asynchronous programming models.
3. **Verify**: Run `pytest` and linter validation (`ruff check`).
4. **Benchmark**: Capture throughput, cost efficiency, and accuracy metrics.
