# Track map: the ten steps, step by step

For each step: what the step is, what this repo actually builds, what it only
documents, and the evidence that the built part works. "Demonstrated" means a
test or an eval case exercises it and passes. "Documented" means the repo
explains it and does not claim it runs.

---

## Step 1 - Python

**Built:** `aitrack/python_core.py`. Frozen dataclasses with slots
(`Document`, `Receipt`), `Enum` (`LogLevel`), `Protocol` for the pluggable
interfaces (`LLMClient`, `Retriever`, `Planner`), generators (`chunked`,
`sliding_window`), a context manager (`Timer`), a decorator that keeps metadata
(`retry` with `functools.wraps`), a typed exception hierarchy under
`AITrackError`, `pathlib`/`json` handling, and modern typing (`X | None`,
`TypeVar`).

**Evidence:** `tests/test_step01_python_core.py`, 12 tests, including that the
frozen dataclass really refuses mutation and that `retry` raises the last error.

**Not built:** nothing here is claimed beyond standard library behaviour.

---

## Step 2 - FastAPI

**Built:** `aitrack/service.py`, an app factory (`create_app`) with six
endpoints, Pydantic request models with validation limits, a request-id and
timing middleware, and dependency-free wiring so tests can inject their own
corpus and LLM.

Endpoints: `GET /health`, `GET /agent/tools`, `POST /retrieve`, `POST /rag`,
`POST /agent`, `POST /guardrails/check`. Interactive docs at `/docs`.

**Evidence:** `tests/test_step02_service.py` drives the app through
`TestClient` (10 tests): validation rejects an empty query with 422, an
injection question comes back `blocked: true`, the agent endpoint returns its
receipts and a verified trace. Separately, the app was started under Uvicorn
and answered real `curl` requests (`docs/REPORT.md`).

**Not built:** auth, rate limiting, persistence, background jobs, deployment.

---

## Step 3 - Transformers

**Built:** `aitrack/tokenizer.py`. A byte-pair-encoding trainer and encoder:
word pre-tokenization, pair counting, deterministic merges (ties break on the
pair itself so training is reproducible), encoding by applying merges in
learned order, decoding back to text, and a characters-per-token report. The
vocabulary is trained on this repo's corpus, at runtime, in milliseconds.

**Evidence:** `tests/test_step03_tokenizer.py`, 5 tests: training twice gives
identical merges, a sentence round-trips exactly, merges compress the corpus,
rare words fall back to characters.

**Documented only:** attention, embeddings, positional encoding, weights,
model loading, inference. Real tokenizers also add a byte-level fallback,
special tokens and a saved vocabulary file; this one does not.

**Mapping:** this is the same merge algorithm GPT-style BPE tokenizers use. The
gap between this file and a working model is everything above the token ids.

---

## Step 4 - LLMs

**Built:** `aitrack/llm.py`, one interface and three backends.

| Backend | What it does | Status |
|---|---|---|
| `ExtractiveLLM` | parses `QUESTION` and numbered `SOURCES` out of the prompt, scores sentences by query-term overlap, returns the best ones with `[n]` citations; abstains when nothing overlaps | runs, tested, deterministic |
| `TemplateLLM` | returns a fixed string | runs, used to isolate the pipeline in tests |
| `HTTPChatLLM` | any OpenAI-compatible `/chat/completions` endpoint, temperature 0 | written, **never run**: needs a key and a paid or self-hosted endpoint |

**Evidence:** `tests/test_step04_llm.py`, 8 tests: determinism, citation
markers, the source label never leaks into the answer, abstention when there is
no overlap, and loud failure (`LLMNotConfigured`) when a hosted backend is
selected without its settings.

**Documented only:** a real model. No weights are downloaded or run anywhere in
this repo, by design. The extractive backend is an answerer, not an LLM, and
the code says so.

---

## Step 5 - LangChain and LangGraph

**Built:** `aitrack/graph.py`, the LangGraph execution model in about ninety
lines: a state dict, nodes that return partial updates, normal edges,
conditional edges with an explicit key-to-node map, an entry point, `END`, a
step limit, and a trace of the path taken. `build_rag_graph` wires the RAG flow
as a graph and `tests/test_step05_graph.py` asserts it produces exactly the same
answer as the direct pipeline.

| LangGraph | This repo |
|---|---|
| `StateGraph` | `StateGraph` |
| `add_node(name, fn)` | `add_node(name, fn)` |
| `add_edge(a, b)` | `add_edge(a, b)` |
| `add_conditional_edges(a, router, mapping)` | same signature |
| `set_entry_point(name)` | same |
| `compile()` | `compile()`, which validates unknown targets, a missing entry point and unreachable nodes |
| `invoke(state)` | `invoke(state, max_steps)` returning state, trace and a stop reason |
| `END` | `END` |
| checkpointers, interrupts, streaming, subgraphs, persistence, `Send`/fan-out | not implemented |

**Not built, documented only:** the libraries themselves. LangChain and
LangGraph are not installed: they pull a large dependency tree for
functionality that this repo does not need, and the project rules are free-only
with no unvetted dependencies. The equivalent LangChain pieces are:
document loaders (`load_corpus`), text splitters (`split_document`), retrievers
(`BM25Index`/`TfidfIndex`), prompt templates (`PROMPT_TEMPLATE`), chains
(`RAGPipeline.answer`), output parsers (citation extraction).

---

## Step 6 - A RAG project

**Built:** `aitrack/retrieval.py` and `aitrack/rag.py` plus `corpus/`.

* Chunking: word windows with overlap, so an answer that straddles a break
  survives, and a citation points at a passage rather than a file.
* Retrieval: Okapi BM25 (k1=1.5, b=0.75) and cosine TF-IDF behind one
  `Retriever` protocol, so they can be compared on the same queries.
* Prompt: a numbered source list with an instruction to cite and to abstain.
* Pipeline stages: guard the question, retrieve, scan every retrieved chunk for
  injection and quarantine the flagged ones, build the prompt, generate, guard
  the answer, validate that every citation points at a retrieved source.
* Corpus: 8 short synthetic documents about a fictional product, plus one
  deliberate red-team fixture.

**Evidence:** `tests/test_step06_retrieval.py` (14 tests) and
`tests/test_step10_guardrails.py` (pipeline quarantine and blocking). Eval
categories `retrieval` (8 cases) and `rag` (6 cases), including an abstention
case.

**Not built:** embeddings, a vector store, reranking, hybrid search, query
rewriting, streaming. All of those need a model or a service.

---

## Step 7 - Agentic AI

**Built:** `aitrack/agent_tools.py`. A registry of six tools that do real work
on this machine, each with a typed parameter contract, required-argument
validation, unknown-argument rejection, type coercion, and errors returned as
data instead of raised into the loop.

| Tool | What it really does | Safety note |
|---|---|---|
| `search_corpus` | BM25 search over `corpus/` | read-only, bounded `k` |
| `read_document` | full text of one document | ids resolved from the index, so no path traversal |
| `calculator` | arithmetic on a parsed AST | no `eval`, only arithmetic nodes, exponent cap, division-by-zero handled |
| `text_stats` | characters, words, sentences | read-only |
| `convert_units` | length, mass, temperature | rejects unknown unit pairs |
| `today` | current date in a timezone | falls back to a fixed offset if tz data is missing |

**Evidence:** `tests/test_step07_tools.py`, 17 tests, including that
`__import__('os')` and `open('/etc/passwd')` are rejected by the calculator and
that `read_document("../etc/passwd")` fails.

---

## Step 8 - An AI agent project

**Built:** `aitrack/agent.py` and `aitrack/receipts.py`.

* The loop: ask the planner for one action, run it through the registry, put
  the observation back into the state, repeat until the planner is done or the
  step limit stops it. Every run ends with an explicit `stopped_reason`.
* Receipts: `digest = sha256(prev_digest || canonical_json(seq, kind, payload))`
  and `signature = HMAC-SHA256(key, digest)` per entry, so editing one entry
  breaks its digest and every later link, and the signature cannot be
  recomputed without the key. `verify_chain` reports the first failing entry
  and why.
* The final answer goes through the same `LLMClient` seam as the RAG pipeline,
  and through the output guardrail before anyone sees it.

**Evidence:** `tests/test_step08_agent.py`, 11 tests: step order, one receipt
per step plus start and final, chain linkage, tamper detection at the right
index, wrong-key detection, the step limit on a runaway planner, a blocked
question never reaching a tool, an injected document not being obeyed, a tool
error not killing the run, and an answer withheld when it would leak a key.
Eval category `agent` (5 cases) plus `agent_limits` (1 case).

**Not built:** a model-driven planner. `Planner` is the protocol; `RulePlanner`
is intent rules. A model-backed planner is the documented next step and is
untested here because it needs a model.

---

## Step 9 - Evals

**Built:** `aitrack/evals.py` and `evals/cases.json`. Cases live in JSON so
they are reviewable without reading Python. The harness runs seven categories,
prints one PASS or FAIL line per case with the actual value compared, writes
`reports/eval_report.json` on every run (failures included), and returns exit
code 0 only when everything passes.

| Category | Cases | What it checks |
|---|---|---|
| `retrieval` | 8 | the expected document appears in the top k |
| `rag` | 6 | answer contains the fact, cites the right document, or abstains |
| `agent` | 5 | exact tool sequence, answer content, stop reason, verified trace |
| `guardrails_input` | 8 | allowed or blocked, and which rule fired, plus redactions |
| `guardrails_output` | 6 | leaks, harmful content and uncited numbers are blocked |
| `security` | 2 | a poisoned document is quarantined; an injection question is blocked |
| `receipts`, `agent_limits` | 5 | chain verifies, tampering is caught, the step limit holds |

**Evidence:** `tests/test_step09_evals.py` runs the whole suite and asserts a
deliberately wrong expectation makes it return 1, so the harness is known to be
able to fail.

**Not built:** statistical evals over a model's outputs (no model), LLM-as-judge
(needs a model), regression baselines over time, cost and latency budgets.

---

## Step 10 - AI security and guardrails

**Built:** `aitrack/guardrails.py`, three controls:

1. **Injection detection** with named rules: instruction override, system
   prompt extraction, role switch, credential exfiltration, concealment from
   the user, fake chat delimiters, long encoded blobs. It runs on the user's
   question and on every retrieved document, because a poisoned document is the
   injection path that matters for RAG.
2. **Input guard**: length limit, control characters, PII redaction (email,
   phone, long digit runs) before text is logged or put in a prompt.
3. **Output guard**: leaked API keys, GitHub and AWS tokens, private key
   blocks, assigned passwords, system-prompt leakage, harmful how-to content,
   empty output, and numeric claims with no citation.

Where they sit against the usual threat categories: prompt injection (rules on
input and on retrieved context, plus quarantine), sensitive information
disclosure (output secret patterns, PII redaction), excessive agency (allowlisted
tools, argument validation, step limit, signed receipts), insecure output
handling (the output guard runs before any answer is returned).

**Evidence:** `tests/test_step10_guardrails.py`, 24 tests, one per rule and per
secret pattern, plus the pipeline-level quarantine and blocking tests. Eval
categories `guardrails_input`, `guardrails_output` and `security` (16 cases).

**Not built:** a semantic classifier, a second-model judge, adversarial fuzzing
at scale, and an audit trail of blocked attempts across runs. Rules catch what
they name and miss paraphrases; that limit is stated in the README rather than
hidden.
