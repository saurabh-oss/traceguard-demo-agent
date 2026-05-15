# traceguard-demo-agent

A LangGraph agent with intentional failure modes, used as the monitored target for [TraceGuard AI](https://github.com/saurabh-oss/traceguard-ai).

Every run sends real traces to LangSmith. TraceGuard picks up failed runs, classifies them, generates patches, and opens PRs on this repo automatically.

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Fill in GROQ_API_KEY and LANGCHAIN_API_KEY
```

## Run

```bash
# All failure scenarios
python scripts/run_failures.py

# One specific scenario
python scripts/run_failures.py hallucination
python scripts/run_failures.py infinite_loop
python scripts/run_failures.py context_overflow
python scripts/run_failures.py empty_response
python scripts/run_failures.py healthy
```

## GitHub Actions

The workflow in `.github/workflows/run-agent.yml` runs all scenarios every 6 hours automatically.

Add these secrets in **Settings → Secrets → Actions**:
- `GROQ_API_KEY`
- `LANGCHAIN_API_KEY`

## Failure Types

| Scenario | What breaks | Expected TraceGuard patch |
|---|---|---|
| `infinite_loop` | No recursion limit set | Add `recursion_limit` guard |
| `hallucination` | High temperature, no grounding | Add system prompt with citation rules |
| `context_overflow` | 75K token padding injected | Add chunking before LLM call |
| `empty_response` | Output discarded | Return model response |
| `healthy` | Nothing — baseline run | No patch generated |
