# agent-check vs Promptfoo vs DeepEval vs Ragas

An honest comparison. The three projects below are mature, widely used
evaluation tools; agent-check is a small, young, zero-dependency CLI.
This page exists so you can pick the right tool, not to pretend the
small one wins everywhere.

## The short version

- **Promptfoo** — a comprehensive LLM evaluation and red-teaming
  framework (Node.js). Huge assertion library, many providers, web UI,
  prompt/model matrices, CI integrations. If you need breadth, it is
  very hard to beat.
- **DeepEval** — a Python evaluation framework with a rich catalogue of
  research-backed metrics (answer relevancy, faithfulness, hallucination,
  toxicity, agent/task metrics, ...), pytest integration, and dataset
  tooling. If you need metric depth in Python, start here.
- **Ragas** — focused on evaluating RAG pipelines (context precision /
  recall, faithfulness, answer relevancy, ...), with synthetic test-set
  generation. If your system is a RAG pipeline and you want RAG-specific
  metrics, it is the specialist.
- **agent-check** — one small Python CLI, standard library only, that
  answers one question well: *did my prompt/model change break anything
  on my golden set?* Five minutes to a CI gate, readable end to end.

## Side by side

| Aspect | agent-check | Promptfoo | DeepEval | Ragas |
| --- | --- | --- | --- | --- |
| Positioning | Golden-set acceptance gate for LLM/Agent outputs | Full eval + red-teaming platform | Metric-rich Python eval framework | RAG pipeline evaluation |
| Runtime dependencies | **None** (Python ≥ 3.10 stdlib) | Node.js ecosystem | Python packages (incl. ML/data stack) | Python packages (incl. ML/data stack) |
| Install weight | Tiny; `pip install` and run | Heavier; npm toolchain | Heavier; many transitive deps | Heavier; many transitive deps |
| Language / config | Python CLI, JSONL cases, optional TOML | YAML/JS config, web UI | Python code / pytest | Python code |
| Deterministic checks | contains/regex/JSON/numeric/latency/TTFT | Very broad assertion library | Some, metric-first | Metric-first |
| Semantic metrics | n-gram similarity, embedding similarity, LLM judge (multi-judge voting + calibration) | Model-graded assertions, many graders | **Richest metric catalogue** | **RAG-specific metrics** |
| Tool-call trajectory checks | Built in (exact/subsequence/set, argument subset) | Possible via custom assertions | Agent metrics available | Not the focus |
| Multi-model matrix | Built in (`compare-models`) | **Built in, mature, with UI** | Via datasets/runs | Via experiments |
| Flaky detection | Built in (`--repeat`, stability, CI gate) | Repeat options exist | Via repeated runs | Via repeated runs |
| Cost / latency tracking | Tokens, per-model pricing, latency, TTFT | Yes | Partial (depends on setup) | Partial |
| Baseline regression gate | Built in (`--baseline`, history trend) | CI integrations | CI / pytest integration | CI integration possible |
| Red-teaming / safety suites | No | **Yes, a headline feature** | Some safety metrics | No |
| Web UI / dashboards | Static HTML report only | **Yes** | Hosted platform optional | Hosted platform optional |
| Chinese-and-English friendliness | Designed for it (n-gram similarity, docs, examples) | English-first | English-first | English-first |
| Learning curve | Read the whole codebase in an afternoon | Moderate; large surface area | Moderate; many metrics to learn | Moderate; RAG concepts required |
| Community / maturity | Young, small | **Large, mature** | **Large, mature** | **Established in RAG niche** |

## Where the others are stronger (plainly)

- **Breadth**: Promptfoo covers providers, assertions, red-teaming, and
  UI workflows agent-check does not attempt.
- **Metric depth**: DeepEval's catalogue of validated metrics goes far
  beyond agent-check's similarity + judge checks. If a stakeholder asks
  "what is our faithfulness score?", DeepEval/Ragas have a researched
  answer; agent-check would need a judge rubric you write yourself.
- **RAG evaluation**: Ragas measures retrieval quality (context
  precision/recall) that agent-check simply does not model.
- **Ecosystem**: all three have bigger communities, more integrations,
  and more battle-testing than a young single-maintainer project.

## Where agent-check fits

- You want a **CI gate this afternoon**, not a platform adoption:
  `pip install jokerlei-agent-check`, write JSONL cases, fail the build
  on regressions, flaky cases, or cost/latency blowups.
- Your environment **cannot install heavy dependency trees** (locked-down
  CI, offline mirrors, minimal containers) — stdlib only is the point.
- Your Agent's **tool-call trajectory** matters as much as its final
  text, and you want that checked declaratively.
- Your cases are **Chinese-and-English mixed** and you want similarity
  checks that work without an embedding model.
- You are **learning** LLM evaluation and want a codebase small enough
  to read, fork, and extend with plugin checks.

## They compose fine

Nothing stops you from gating CI with agent-check's golden set while
running DeepEval metrics or a Ragas RAG suite on a schedule, or using
Promptfoo for red-teaming before release. Acceptance gate, metric depth,
and adversarial testing are different jobs.
