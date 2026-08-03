# Job Hunt Crew

A multi-agent crew that turns a job posting into a ready-to-send application package — resume highlights, an outreach message, and a QA audit that checks every claim against the candidate's real professional facts before anything gets sent. Built with LangGraph, running entirely on local, open-source models (no API cost).

Repository: https://github.com/samu-lima/job-hunt-crew

## Overview

This is a rebuild of an existing personal multi-agent system (previously named NEXUS), reconstructed from scratch for this portfolio using a market-standard framework (LangGraph) instead of a custom orchestration layer, with agents renamed by role instead of by (previously Genshin Impact–inspired) character names.

The crew solves a real, personal problem: turning a job posting into tailored application material, grounded strictly in real career facts — with an explicit QA step designed to catch and block any AI-fabricated claim before it reaches a hiring manager.

## Architecture

```
Job posting (input)
        │
        ▼
   Research ──── searches the web for context on the company/role
        │
        ▼
   Tailoring ──── suggests resume highlights, grounded in real profile facts
        │
        ▼
   Outreach ──── drafts a short application message
        │
        ▼
      QA ──── audits both outputs against the real profile — flags
        │      invented facts AND facts misattributed to the wrong
        │      employer/project
        ▼
 Chief of Staff ──── consolidates everything into a final package,
        │             with a deterministic PASS/FAIL verdict (Python
        │             logic, not another LLM call) driving whether it's
        ▼             marked ready to send or flagged for manual review
  Final output
```

Sequential flow (no branching) — formalized as a LangGraph `StateGraph` with 5 nodes connected by direct edges.

## Tech Stack

- **Orchestration**: LangGraph (`StateGraph`, typed state, sequential edges)
- **LLM runtime**: `llama.cpp` (compiled with CUDA support) + `llama-swap`, serving an OpenAI-compatible API locally — no cloud LLM cost
- **Model**: Qwen2.5 7B Instruct (Q4_K_M quantization), running on a local RTX 3060 (12GB VRAM)
- **Web search**: DuckDuckGo Search (`ddgs`) — free, no API key required
- **Observability**: Langfuse Cloud (`@observe` decorators on every node and the top-level run)
- **Environment**: Python virtual environment, credentials via `.env` (Langfuse keys) — nothing hardcoded

## Why Local, Open-Source Models

The entire crew runs on a self-hosted Qwen2.5 7B model instead of a paid API (OpenAI, Anthropic), to keep the project reproducible at zero marginal cost — and to demonstrate the infrastructure side of running LLMs outside of a managed cloud (compiling `llama.cpp` with GPU support, running `llama-swap` as a model-serving layer). The architecture is provider-agnostic: swapping to a paid API or a different local model is a one-line configuration change in `llm_client.py`, not a rewrite.

## Personal Data Handling

`profile_context.py` contains the candidate's real career facts, used to ground the Tailoring, Outreach, and QA agents (the same anti-hallucination pattern as the Olist Data Agent's restricted SQL schema). It is excluded from version control (`.gitignore`) since it contains detailed personal career history — see `profile_context.example.py` for the expected structure. Real example runs are included below as output excerpts instead.

## The Anti-Hallucination Guardrail — an Iteration Story

The QA agent's prompt went through three real, evidence-driven revisions during development — not designed upfront, but discovered by testing:

### 1. Invented aggregate experience
Early runs had the Outreach agent state things like "With 4 years of experience..." or "With 5 years of experience..." — a different number each run, none of them stated anywhere in the profile (which only lists individual role dates, not a total). 
**Fix**: prohibited any aggregate experience claim; agents must cite specific roles and real dates instead of summarizing into a number.

### 2. False positives after the first fix
The QA agent then started flagging real facts (e.g. the LangGraph/pgvector/Langfuse work from the independent projects section) as "unsupported," because it wasn't checking that section of the profile carefully enough. 
**Fix**: explicitly instructed the QA agent that the "Recent Independent Projects" section counts as valid, supported fact — and required it to quote the exact phrase before flagging anything, forcing a real check instead of a pattern-match.

### 3. Cross-employer misattribution
The subtlest bug: the Tailoring agent once attributed a real fact (Databricks Jobs orchestration with retries/failure alerting) to the wrong employer — it actually came from the Olist Lakehouse Pipeline project, not Michelin, where it was placed. The fact was real; the attribution was fabricated. 
**Fix**: the QA prompt now explicitly checks two things per claim — (1) does this fact exist anywhere in the profile, and (2) is it attached to the correct employer/project. A true fact attached to the wrong company now correctly counts as a hallucination.

### Known limitation
Even after these fixes, QA is not perfectly reliable — running on a local 7B model trades off some precision for zero cost and full local control. One later test run still misattributed a skill between two real employers in the QA's own reasoning. This is documented rather than hidden: **the deterministic PASS/FAIL gate in the Chief of Staff node means any QA-flagged output is marked "NEEDS MANUAL REVIEW," not silently sent** — the safety net catches imperfect QA reasoning at the output level, even when the QA agent itself isn't 100% precise.

## Design Decision: Deterministic Verdict, Not Another LLM Call

The Chief of Staff node's PASS/FAIL banner is decided by a plain Python check (`"status: PASS" in qa_review`), not by asking yet another LLM to interpret the QA result. The most consequential decision in the pipeline — can this be trusted or not — doesn't get an extra layer of LLM interpretation stacked on top, where more error could accumulate.

## Project Structure

```
├── llm_client.py             # OpenAI-compatible client for llama-swap
├── observability.py          # Langfuse client configuration, re-exports @observe
├── tools.py                  # Web search (ddgs), with query/result length limits and timeout
├── profile_context.example.py # Template for real career facts (real file is gitignored)
├── job_posting.py            # Sample job posting used for development/testing
├── state.py                  # AgentState (TypedDict)
├── nodes.py                  # The 5 agents: research, tailoring, outreach, qa, chief_of_staff
├── graph.py                  # LangGraph StateGraph assembly
├── main.py                   # Entry point (run_crew)
├── test_nodes_manual.py      # Manual step-by-step validation, used before formalizing the graph
├── .env.example               # Template for Langfuse credentials
└── README.md
```

## How to Run

1. Install `llama.cpp` with CUDA support and `llama-swap` (see their respective docs)
2. Download a Qwen2.5 7B Instruct GGUF model (Q4_K_M or similar quantization)
3. Configure `llama-swap`'s `config.yaml` pointing to your `llama-server` binary and model path, and run it (`llama-swap --config config.yaml --listen :8080`)
4. Create a Python virtual environment and install dependencies: `pip install openai langgraph ddgs langfuse python-dotenv`
5. Copy `profile_context.example.py` to `profile_context.py` and fill in your real career facts
6. Set up a free [Langfuse Cloud](https://cloud.langfuse.com) project, copy `.env.example` to `.env`, and fill in your keys
7. Run `python3 main.py`

## What I'd Do Differently in Production

- **Model comparison**: systematically compare QA precision across model sizes (7B vs. a larger local model, or a paid API) to quantify the real cost/accuracy trade-off, rather than relying on qualitative observation
- **Structured QA output**: parse the QA response as structured JSON instead of matching a text pattern (`"status: PASS" in qa_review`), reducing risk of a formatting drift silently breaking the deterministic gate
- **Real web search integration testing**: the fictional test job posting has no real company to research; testing against real postings would better validate the Research agent
- **Dashboard**: a simplified web UI (reusing lessons from the original NEXUS Next.js dashboard) is a natural next step, deferred to keep focus on the agent logic first
- **Broader test set**: validate against multiple real job postings across different roles, not just one fictional example

## Author

Samuel Lima — Data Engineer | [LinkedIn](https://www.linkedin.com/in/samu-lima)
