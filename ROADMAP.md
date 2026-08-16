# BioAgents Roadmap

Status: planning document. Nothing here is implemented yet.

This roadmap covers the evolution of the **swarm reasoning engine** (`bioagents.core`,
`bioagents.policies`, `bioagents.agents`). The structured-output composition layer
(`bioagents.llm.provider`, `bioagents.workflows.travel.composer`) is planned for
extraction into a companion repository — see [Companion repository](#companion-repository-structured-output-library).

---

## 1. Where we are

BioAgents currently implements **half of an evolutionary algorithm**. Every
population-based search method has three parts:

| Part | In ACO / ABC / AIS / GA | In BioAgents today |
|---|---|---|
| **Variation** — derive new candidates from existing ones | pheromone-biased construction, scout flights, clonal mutation, crossover | **Missing.** Agents re-prompt from scratch each step; the only shared context is the first three hypotheses' raw text |
| **Fitness** — measure a candidate against the problem | path length, nectar amount, antigen affinity | **Missing.** `confidence` is arithmetic over hardcoded constants; nothing compares a hypothesis to the input |
| **Selection** — keep the good, discard the weak | pheromone update, abandonment, apoptosis | **Present.** `DecayRule`, `PruneRule`, policy `ranking_key` |

Selection is faithful. Variation and fitness were never built. This is why the
policies read as flavour text: they are tuning knobs on a process that is sorting
noise.

Concrete consequences in the current code:

- **Population is tiny.** `bioagents/llm/prompts.py` instructs "exactly one short
  plain sentence" and `bioagents/agents/base.py` discards everything after the
  first non-empty line. Five agents over three steps yields at most fifteen
  sentences.
- **Reinforcement rarely fires under an LLM.** `Blackboard` keys hypotheses on
  exact normalized text. Two agents must emit byte-identical sentences to support
  each other. It fires reliably only in fallback mode, where `fallback_text` is a
  constant — so the telemetry looks healthiest when no model is involved.
- **The critic is not a critic.** `CriticAgent.act` always targets
  `hypotheses[0]` — dictionary insertion order, not the weakest or most contested
  hypothesis.
- **Clustering is near-duplicate detection.** `difflib.SequenceMatcher >= 0.85`
  cannot merge two identical ideas phrased differently.
- **Policies are inert outside PR review.** `BeePolicy` and `ImmunePolicy` gate on
  hardcoded agent names (`bug_agent`, `performance_agent`, ...). No travel agent
  matches, so `plan_agents` falls through to `planned or list(agents)` and
  `prepare_hypothesis` never fires. Verified: on `travel_planning`, every policy
  produces `novelty_score = 0.0` and `anomaly_score = 0.0`, and `bee` ranks
  identically to `default` — including in the README's headline demo command.

**Answering the open question:** yes, putting a model inside the exploration
policy is worth it. It is not an enhancement — it is the missing half.

---

## 2. Thesis

> **BioAgents is a population-based search engine over LLM outputs.**
> Fitness comes from adversarial evaluation, variation comes from model-driven
> operators, and bio-inspired policies schedule the balance between the two.

This is deliberately *not* an agent-orchestration framework. LangGraph, CrewAI and
AutoGen are control-flow graphs over agents; BioAgents is a search procedure you
would call *from* one of their nodes when a single answer is not good enough and
best-of-N is not smart enough. Different shelf, no incumbent.

Two properties must hold for the thesis to be worth anything:

1. Population dynamics beat best-of-N at equal token cost.
2. Different policies measurably win on different task classes.

Phase 6 exists to test both, publicly, with error bars.

---

## 3. Phases

### Phase 0 — Hygiene and honesty — ✅ done

Cheap, unblocks publishing at all.

- ✅ Added `LICENSE` (MIT). Without it the repo was not open source — default
  copyright applied and nobody could legally use it.
- ✅ Added `.gitignore`; untracked the 75 `.pyc` files, `bioagents.egg-info/`,
  `bioagents.zip`, and the `.bioagents/` runtime output directory. Tracked file
  count went from 167 to 82. Nothing was deleted from disk.
- ✅ Replaced the dangling `EXAMPLES.md` reference in `README.md` with a section
  pointing at the real demos and this roadmap.
- ✅ Renamed `Hypothesis.confidence` to `score` throughout, and documented it as a
  heuristic ordering weight rather than a probability. The README's
  `"confidence": 0.61` was the single largest credibility liability in the repo.
- ✅ Stated plainly in `README.md` and `bio_policies_explained.md` that `bee` and
  `immune` affect only PR-review-style tasks until Phase 4 lands, and that the
  policy comparison table is design intent rather than measured result.
- ✅ Added `role: Literal["generator", "critic", "synthesizer", "evaluator"]` to
  `Agent` and `CriticAgent`, with a docstring stating that policies must dispatch
  on role, never on name. Roles are assigned but not yet *consumed* — that is
  Phase 4.
- ✅ Added a "Status and known limitations" section to `README.md` covering all
  six structural weaknesses, each linked to its roadmap phase.

**Acceptance — met:** `git ls-files` contains no build artifacts; the suite passes
(151 tests, offline); no claim in the README is contradicted by a five-minute read
of the source.

**Deliberately deferred:** the `role` field is inert until Phase 4, and
`similarity_threshold` still defaults inconsistently (`0.8` in `RuntimeConfig`,
`0.85` in `SwarmRuntime` and every policy). The latter is a real inconsistency but
changing it shifts clustering behaviour, so it belongs with Phase 3 where
clustering is reworked and can be re-tested as a unit.

---

### Phase 1 — Fitness: make survival mean something

The highest-leverage change in the roadmap. Nothing downstream matters until a
hypothesis can be *wrong*.

**1a. Grounded refutation.** A critic must produce a specific refutation that
cites the input — quoting or referencing source data. Refutations that fail to
ground are discarded before they cost anything. The originating agent gets one
defence. A judge rules `refuted` / `weakened` / `survived`.

Fitness becomes *how much falsification pressure a hypothesis has withstood* — a
quantity that is real, explainable, and matches the project's own framing
("which idea survives competition?").

**1b. Tournament rating.** Self-reported absolute confidence from an LLM is
poorly calibrated; relative comparison is substantially better. Run sparse
pairwise comparisons (Swiss pairing or single-elimination) and fit
**Bradley-Terry / Elo** ratings across the population.

This yields a rating *with uncertainty*. The pair `(rating, comparisons_played)`
identifies under-evaluated hypotheses, which is precisely the signal ABC's
onlooker phase needs in Phase 4.

**1c. Cost control.** A heuristic prefilter (length, specificity, token overlap
with the input) trims the population before judge calls are spent. Variation uses
a cheap model; judging uses a strong one.

Sketch:

```
Evaluator.compare(a: Hypothesis, b: Hypothesis, task) -> Verdict
Evaluator.refute(h: Hypothesis, task) -> Refutation | None
Fitness = (rating: float, uncertainty: float, refutations_survived: int)
```

`support` and `opposition` are retained as **evidence counts**, not as score
inputs. They describe what happened; `rating` describes how good the idea is.

**Acceptance:** on a PR-review task with deliberately planted bugs,
tournament-derived ranking achieves higher recall@3 than the current
`confidence`-based ranking, at n≥20 runs with a reported confidence interval. If
this fails, stop and reconsider before building Phase 2.

---

### Phase 2 — Variation operators

Model-driven operators that take existing hypotheses as input and produce new
ones. This is the "AI in the exploration policy."

| Operator | Signature | Biological analogue |
|---|---|---|
| `mutate` | one hypothesis → sharper, more specific variant | point mutation |
| `crossover` | two hypotheses → one combining both mechanisms | recombination |
| `repair` | hypothesis + surviving refutation → amended hypothesis | affinity maturation |
| `abstract` | several related hypotheses → the principle behind them | generalization |
| `scout` | task + everything already proposed → deliberately different direction | scout bee |

Only `scout` resembles current behaviour, and even that needs the "here is what
has been tried, go elsewhere" framing that is absent today.

Also in this phase: **lift the one-sentence constraint.** Request *k* structured
candidates per call instead of one sentence. One call returning five hypotheses is
cheaper than five calls returning one, and removes the truncation in
`Agent._clean_generated_text`.

Every hypothesis records `parents: list[HypothesisId]` and
`operator: OperatorName`. Lineage is not optional metadata — Phase 5 depends on it.

Realistic population: generation 0 produces ~18–30 candidates from the agent
roster; generations 1–4 apply operators to survivors; a run explores 60–100
hypotheses. That is a search.

**Acceptance:** at fixed token budget, a run using variation operators outranks a
flat best-of-N sample of the same size on the Phase 6 suite. Every hypothesis in
the final output can be traced to its ancestors.

---

### Phase 3 — Semantic space

Replacing `difflib` with embeddings is not just better deduplication. It makes
three permanently-zero fields real:

- **`novelty_score`** = distance to k nearest neighbours in the population.
  BeePolicy's novelty term starts working.
- **`anomaly_score`** = distance from the dominant cluster centroid. This is
  literally what AIS negative selection measures. ImmunePolicy starts working.
- **Population diversity** = mean pairwise distance — the *control signal* for
  exploration/exploitation switching. Bee currently switches on a hardcoded step
  count, which is why it has no effect.
- **Reinforcement** finally fires: support accrues when two agents land in the
  same region of idea space, not on identical strings.

Ship a `HashEmbedder` fallback so the offline path and the no-API-key mode keep
working. The fast hermetic test suite is the most valuable asset in this repo and
must not regress.

**Acceptance:** semantically equivalent, differently-worded hypotheses merge.
`novelty_score` and `anomaly_score` are non-zero and vary across a run for every
task type, including `travel_planning`. Full suite still runs offline.

---

### Phase 4 — Policies as real algorithms

With variation, fitness, and semantic distance available, each policy becomes the
algorithm it claims to be.

- **Ant (ACO).** Pheromone belongs on *regions* of idea space (embedding
  clusters), not individual hypotheses. Variation operators sample parents in
  proportion to regional pheromone; evaporation applies to regions. "The colony
  converges on a path" becomes literally true.
- **Bee (ABC).** Employed / onlooker / scout phases with a real **abandonment
  counter** (`limit`) — the defining feature of ABC and entirely absent today.
  Onlookers allocate evaluation budget in proportion to fitness. Exhausted
  sources trigger scouts.
- **Immune (CLONALG).** Clonal selection: high-affinity hypotheses are cloned in
  proportion to affinity, with **mutation rate inversely proportional to
  affinity** — strong ideas refined gently, weak ones mutated hard. Plus a memory
  pool that persists across runs on the same task type. Nobody in the LLM-agent
  space has this.
- **Island model (new).** Several sub-populations evolving independently with
  occasional migration. Cheap once operators exist, and the strongest baseline for
  testing whether diversity preservation actually helps.

Each policy declares an `EvaluationBudget` so cost becomes a first-class,
comparable property rather than an emergent surprise.

**Acceptance:** each policy's distinguishing mechanism is observable in the
lineage log (pheromone concentration by region, abandonment events, clone counts
by affinity band, migration events). Policies produce measurably different
rankings on all task types.

---

### Phase 5 — Observability and replay

The differentiator. Every run emits a **lineage graph**: nodes are hypotheses,
edges are operators, annotated with generation, fitness trajectory, refutations
survived, and cluster membership.

- **Deterministic replay** via a content-addressed cache of model calls. An entire
  evolution re-runs offline, free, inside the test suite. This is what keeps
  Phase 6 runnable in CI.
- **Visualization**: fitness across generations, diversity collapse, and the
  genealogy of the winning idea.

LangGraph shows a control-flow graph. BioAgents would show an *evolutionary
history* — "here is which ancestor the winning idea descends from, and which
refutation killed its rival." That is the screenshot that carries the README.

**Acceptance:** any run can be replayed byte-identically from cache with zero
network calls. The lineage graph renders and the winning hypothesis's ancestry is
legible without reading source.

---

### Phase 6 — Benchmark and ablation

`bio_policies_explained.md` currently asserts that bee is "more robust than
AntPolicy" with no evidence. In open source, that is the claim someone will demand
you defend.

Build a task suite with **ground truth**:

- PR review with planted bugs (known correct findings)
- Incident RCA with a known root cause
- Constraint-satisfaction planning with mechanically checkable constraints
- Test generation where fitness is actual execution (see Phase 6b)

Then publish:

```
policy | task class | recall@3 | cost | generations to converge | n, 95% CI
```

Required ablations: no-variation (best-of-N), no-fitness (current `confidence`),
no-diversity (single island), and each policy against the others.

With replay caching this runs in CI. If bee genuinely beats ant on noisy inputs,
that is a *result*. If it does not, you learn it before strangers do.

**Acceptance:** the README's policy comparison table is generated from benchmark
output, not written by hand.

---

## 4. How AI is used, layer by layer

Every model call in the target architecture, with its cost tier. "Cacheable" means
deterministic replay can serve it from disk in tests and benchmarks.

| Call site | Purpose | Model tier | Calls per run | Cacheable |
|---|---|---|---|---|
| Agent generation (gen 0) | seed the population, k candidates per call | cheap | ~6 | yes |
| `mutate` / `crossover` / `abstract` | derive new candidates from survivors | cheap | ~20–40 | yes |
| `scout` | escape a converged population | mid | ~5 | yes |
| Embedding | dedup, novelty, anomaly, diversity | embedding model | ~100 (batched) | yes |
| `refute` | attempt grounded falsification | mid | ~30 | yes |
| `repair` | amend a hypothesis against a surviving refutation | mid | ~10 | yes |
| `compare` (tournament judge) | pairwise verdicts feeding Bradley-Terry | **strong** | ~40–80 | yes |
| Final synthesis | narrate the surviving set | mid | 1 | yes |

Design rules that follow from this table:

- **Judging is the only place a strong model is required.** Everything else
  tolerates a cheap model. Getting this tiering wrong is the difference between a
  usable tool and an expensive toy.
- **Cost scales with tournament size, not population size.** Pairwise comparison
  is `O(n log n)` under Swiss pairing, and the heuristic prefilter caps `n` before
  the tournament begins.
- **Every call is cacheable**, which is why Phase 5 must precede Phase 6.
- **The offline path stays viable end to end.** Heuristic fitness, `HashEmbedder`,
  and template operators must produce a complete (if weaker) run with no network
  access. This preserves the current test discipline and gives users a free tier.

An indicative envelope for a mid-size run is low single-digit cents to low
tens of cents — but that figure must be *measured and published* in Phase 6, not
asserted. Cost per run belongs in the benchmark table alongside quality.

---

## 5. Applications

The engine pays off when three conditions hold:

1. Many plausible answers exist.
2. Recognising a good answer is easier than producing one — a real
   generation-verification gap.
3. A better answer is worth more than the extra model calls.

### 5a. Applications with objective fitness — build these first

These sidestep LLM-judge calibration entirely: fitness comes from running code,
not from asking a model. They are the strongest proof that the engine works,
because nobody has to trust a judge to believe the numbers.

**Test and edge-case generation.** Population = test inputs. Variation =
`mutate`/`crossover` over inputs. **Fitness = does it actually fail the code, and
does it cover a new branch.** This is LLM-guided fuzzing with coverage as nectar.
Immune policy fits naturally: anomaly score maps to unusual input regions. AI
generates and mutates candidates; the test runner scores them for free.

**Prompt and system-prompt optimization.** Population = prompts. **Fitness = score
on a labelled eval set.** Well-trodden ground (EvoPrompt, PromptBreeder) which is
exactly why it is a good validator: if BioAgents cannot reproduce a known-positive
result here, the architecture is wrong. AI performs the mutation and crossover of
prompt text; the eval harness supplies fitness.

**Code optimization candidates.** Population = refactorings or implementations.
**Fitness = benchmark runtime plus test suite passing.** Ant policy suits it —
reinforce the regions of implementation space that keep winning. AI proposes and
recombines implementations; the compiler and benchmark decide.

**Constraint-satisfaction planning** (scheduling, resource allocation, and yes,
travel). **Fitness = fraction of hard constraints satisfied plus soft-constraint
score**, computed deterministically. AI generates and recombines candidate plans;
a checker scores them. This is the honest version of the existing travel demo —
today the composer *repairs* one plan, whereas here many plans compete and the
checker picks the winner.

### 5b. Applications with judged fitness

Softer signal, higher ceiling, and where the adversarial mechanics earn their keep.

**Incident root-cause analysis.** Logs, metrics, and deploy history in; ranked
competing causal hypotheses out, each carrying its surviving refutations. Immune
policy. Resolved incidents provide ground truth, so this is benchmarkable after
the fact. AI generates causal hypotheses, attempts grounded refutation against the
telemetry, and judges which explanation survives.

**Security threat modelling.** Coverage matters more than a single best answer, so
diversity preservation *is* the product. Island model plus immune policy. AI
enumerates attack paths, mutates them into variants, and refutes those blocked by
existing controls. Output is a ranked, deduplicated attack surface with reasoning
for each dismissal.

**Architecture decision records.** Generate competing designs, refute each against
stated constraints, emit an ADR that includes the *runners-up and why they lost*.
The lineage graph is the deliverable — an ADR that shows its own search history is
strictly more useful than one that shows a conclusion.

**Research hypothesis generation.** Native fit: propose mechanisms, attempt
falsification against the literature, rank survivors. Highest ceiling, hardest to
benchmark, worst first project.

**Product and strategy exploration, red-teaming.** Competing options subjected to
adversarial critique. Weakest fitness signal in the list; treat as a demo rather
than a headline.

### 5c. What this is bad at

Worth stating in the README to set expectations. Single-correct-answer tasks
(arithmetic, lookup, translation) — there is nothing to evolve. Latency-sensitive
paths — a run is seconds to minutes. Tasks where verification is as hard as
generation — no generation-verification gap means no leverage.

---

## Companion repository: `proofmark`

Layer B — the schema/composition machinery — is planned for extraction into its
own repository, **`proofmark`**. **Not yet; this roadmap does not depend on it.**

*A proof mark is the stamp struck into a barrel or an ingot after it has passed a
proof test — evidence that the piece was actually put under load and survived,
applied by the proof house rather than the maker.* That is precisely the library's
job: it does not merely shape output to a schema, it tests the output and stamps
it, and when the piece fails it tells you which test it failed. The name was
checked as unclaimed on PyPI; verify GitHub and do a trademark sanity-check before
publishing.

Tagline: *proofmark — structured LLM output that has been tested, not just typed.*

The extraction is clean because **Layer B has no opinion about swarms.** It takes
a schema, a prompt, validators, and normalizers, and returns a typed result with a
failure taxonomy. It has zero dependency on hypotheses, agents, or policies.
Dependency runs one way: `bioagents` → `structured-lib`, never back.

**Moves out:**

- `bioagents/llm/provider.py` — three-tier degradation
  (`native_structured` → `json_mode` → `text_json`) with the tier recorded in the
  result
- `preflight_json_schema` in `workflows/travel/models.py` — catch schema
  constructs a provider will reject *before* spending a call
- The composer's repair loop and `Decimal`-exact normalization scaffolding —
  deterministic repair *before* asking a model to try again
- The failure taxonomy (`invalid_schema`, `provider_refusal`,
  `incomplete_response`, `empty_response`, `validation_failed`)
- The sanitized, diffable debug trace format

**Stays here:** travel-specific validators, prompts, and agents, as a demo that
consumes the library.

**Its pitch:** Instructor and Outlines get you schema conformance and stop.
This gets you schema conformance *plus* semantic validity (budgets that sum,
currencies that match, required categories present), deterministic repair before
another token is spent, and a machine-readable reason when it fails.

The travel workflow then becomes the library's integration test — proof it handles
a genuinely hard nested schema. That is a better story than a travel demo standing
alone. Smaller scope than BioAgents, faster to ship, probably more stars per line
of code — but BioAgents is the more interesting project.

---

## Non-goals

- Competing with LangGraph / CrewAI / AutoGen on orchestration.
- Agents that take actions (writing files, calling APIs). The engine ranks ideas;
  acting on them belongs to the caller.
- Being a general LLM framework. It is one algorithm, done properly.
- Claiming biological fidelity. These are search strategies over hypothesis space;
  the biology is a naming convention and the docs should keep saying so.

---

## Sequencing

**Phase 0** first — a few hours, unblocks publishing.

**Phase 1 before anything else.** Not Phase 2. Variation without fitness generates
noise faster and pays for the privilege. Get one honest fitness signal working
end-to-end on planted-bug PR review, where recall is measurable. If
tournament-judged fitness beats current ranking, everything downstream is
justified. If it does not, you have learned that for the price of one phase
instead of six.

**Phases 2 and 3 together** — operators need embeddings for their "go somewhere
different" instruction anyway.

**Phase 4** follows naturally. **Phases 5 and 6** are what make the project
publishable rather than merely public.

The companion repository can start at any point after Phase 0; it shares no code
paths with Phases 1–6.
