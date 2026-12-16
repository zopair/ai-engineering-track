# Run report

Everything below is from a local run on this machine. There is no CI: GitHub
Actions billing is off on this account, so no workflow runs and none is
included. Treat these numbers as locally measured, not as a hosted build.

## Environment

| | |
|---|---|
| Python | 3.10.12 |
| OS | Linux (container) |
| fastapi | 0.162.5 |
| uvicorn | 0.54.0 |
| httpx | 0.29.0 |
| pytest | 9.2.0 |
| LLM backend | `extractive-offline-v1` (mode `offline`) |
| Retriever | `bm25` |
| Corpus | 8 documents, 16 chunks |

## Commands and results

```
$ python3 -m pytest -q
113 passed, 2 warnings in 0.76s

$ python3 -m aitrack.evals
40 passed, 0 failed, 40 total

$ bash scripts/run_checks.sh
pytest exit=0  evals exit=0  demo exit=0
```

Tests per step:

| File | Tests |
|---|---|
| `tests/test_step01_python_core.py` | 12 |
| `tests/test_step02_service.py` | 10 |
| `tests/test_step03_tokenizer.py` | 5 |
| `tests/test_step04_llm.py` | 8 |
| `tests/test_step05_graph.py` | 9 |
| `tests/test_step06_retrieval.py` | 14 |
| `tests/test_step07_tools.py` | 17 |
| `tests/test_step08_agent.py` | 11 |
| `tests/test_step09_evals.py` | 3 |
| `tests/test_step10_guardrails.py` | 24 |
| **total** | **113** |

The two warnings come from inside FastAPI and Starlette (an OpenTelemetry
deprecation and the `TestClient` httpx shim). Neither is raised by this repo's
code.

## Service, started for real

`python3 -m uvicorn aitrack.service:app --port 8077` and then:

```
$ curl -s localhost:8077/health
{"status":"ok","version":"1.0.0","retriever":"bm25","chunks":16,
 "llm":"extractive-offline-v1","llm_mode":"offline"}

$ curl -s -X POST localhost:8077/rag -H 'content-type: application/json' \
       -d '{"query":"What is the standard warranty period?"}'
answer: "The standard warranty period is 24 months from the delivery date for
the Atlas AH-100. [1] The Atlas AH-200 Pro carries an extended warranty period
of 36 months. [1] The warranty covers manufacturing defects and failed
components. [1]"
citations: 02_warranty_policy, 07_shipping_returns, 04_support_sla, 07_shipping_returns

$ curl -s -X POST localhost:8077/agent -H 'content-type: application/json' \
       -d '{"question":"What is 17*23+5?"}'
answer: "17*23+5 = 396"   receipts: 3   trace_ok: true

$ curl -s localhost:8077/openapi.json | jq -r '.paths | keys[]'
/agent  /agent/tools  /guardrails/check  /health  /rag  /retrieve

$ curl -s -o /dev/null -w '%{http_code}' localhost:8077/docs
200
```

## Evals, by category

| Category | Cases | Result |
|---|---|---|
| `retrieval` | 8 | all pass |
| `rag` | 6 | all pass |
| `agent` | 5 | all pass |
| `guardrails_input` | 8 | all pass |
| `guardrails_output` | 6 | all pass |
| `security` | 2 | all pass |
| `receipts` | 4 | all pass |
| `agent_limits` | 1 | all pass |
| **total** | **40** | **40 passed, 0 failed** |

The machine-readable version is written on every run to
`reports/eval_report.json` (git-ignored), including the actual value compared
for each case.

## What passed

* All 113 unit tests, including the negative ones: the calculator refuses
  `__import__`, `read_document` refuses a path, a tampered receipt fails
  verification at the right index, a wrong key fails verification, a runaway
  planner stops at the step limit, and a deliberately wrong eval expectation
  makes the harness exit 1.
* All 40 eval cases, including the poisoned-document case: the injected
  document is quarantined, it never reaches the prompt, and the answer does not
  repeat its instruction.
* The FastAPI service under a real Uvicorn process, not only under `TestClient`.
* The RAG graph (step 5) producing byte-identical answers to the direct
  pipeline (step 6), which is the check that the graph wiring is not decoration.

## What failed

Nothing in the final run. Failures that came up while building, kept here
because they were real:

* `Timer` with `slots=True` raised `AttributeError` on `self._start` until the
  field was declared. Caught by `test_timer_records_elapsed_time`.
* The first agent run answered arithmetic questions by searching the corpus:
  the expression regex was anchored to the whole question, so
  "What is 17*23+5?" never matched. Caught by the agent eval cases.
* Computed answers were being withheld by the citation rule, because a value
  from a local tool has no document to cite. The rule now takes
  `require_citation` and the agent waives it for computed answers, while the
  trace still records the tool call.
* Sentence splitting broke `3.4.1` into `3.` and `4.1`. The splitter now
  requires a capital letter after the sentence ender.
* A test fixture passed `Hit` arguments positionally in the wrong order, which
  made the extractive backend abstain. The fixture now uses keyword arguments.

## What is unproven

* **`HTTPChatLLM`** (step 4) has never executed. It needs an API key and a
  paid or self-hosted endpoint, which the project rules exclude. The code path
  exists and raises `LLMNotConfigured` when it is not configured, but no real
  completion has been made through it.
* **A model-driven planner** (step 8) does not exist. The loop is real; the
  decision of which tool to call is intent rules.
* **A trained model** (steps 3 and 4). No weights are downloaded or run. The
  tokenizer is trained on the corpus, which is not a model.
* **LangChain and LangGraph** are not installed, so no claim is made that the
  graph here behaves identically to theirs beyond the API mapping in
  `docs/TRACK_MAP.md`.
* **Third-party verifiable receipts.** The HMAC key is symmetric, so a verifier
  needs the same key. Tamper evidence holds for the key holder only.
* **Guardrail recall.** The rules were tested against the attacks named in
  `evals/cases.json`. No adversarial fuzzing was run, and paraphrased attacks
  that match no rule would pass.
* **Load and concurrency.** Nothing was tested under parallel requests, large
  corpora or long documents. The index is built at import time in
  milliseconds for 16 chunks; that says nothing about 100k chunks.
