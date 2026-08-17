
# BioAgents

**BioAgents** is a bio-inspired multi-agent reasoning framework where specialized agents collaborate, compete, and converge on the best insights for a given task.

Instead of a single LLM or agent response, BioAgents simulates a **team of reasoning agents** that generate, debate, and refine ideas.

BioAgents is not about generating answers.

👉 It is about **evolving the best answer through competition**.

BioAgents demonstrates how specialized agents, coordination policies, structured composition, and deterministic validation can be combined into domain workflows.

---

# 🧠 TL;DR

- Provide input + objective  
- Multiple agents generate hypotheses  
- Agents reinforce or challenge each other  
- Weak ideas decay, strong ones survive  
- Similar ideas are merged  
- You get a ranked set of insights  
- Structured travel-planning workflow with specialized agents for destination research, itinerary planning, budget optimization, transport planning, food experiences, and feasibility evaluation
- Policy-driven coordination using default, ant, bee, and immune strategies
- Native structured output with deterministic validation and normalization
- Budget, required-category, and verification-field normalization

👉 Think: *a team of AI specialists reasoning together*

---

# ⚡ Why BioAgents?

Most **AI agent systems today**:
- produce a **single final answer**
- hide intermediate reasoning
- lack structured disagreement
- do not explore alternative hypotheses

BioAgents takes a different approach:

- explores **multiple competing hypotheses**
- enables **explicit collaboration and conflict**
- models reasoning as an **evolutionary process**
- produces **ranked, structured outputs**

👉 Instead of asking *“what is the answer?”*  
👉 BioAgents asks *“which idea survives competition?”*

---

# 🧩 How it works

BioAgents runs a **swarm loop over hypotheses**:

1. Agents generate ideas (hypotheses)  
2. Agents support or contradict each other  
3. Confidence evolves over iterations  
4. Weak ideas decay and get pruned  
5. Similar ideas are merged  
6. Final outputs are ranked  

This is inspired by biological systems:
- Ant colonies (reinforcement)
- Bee colonies (exploration + exploitation)
- Immune systems (anomaly detection)

---

# 🧪 Example: PR Review

## CLI Command

```bash
bioagents run demos/sample_task.json --policy bee --top-k 3
```

---

## Input

```json
{
  "task_type": "pr_review",
  "data": "This PR loops over all users and accesses user.profile.email without checking if profile exists. It also performs a DB query inside the loop.",
  "objective": "identify risks and suggest improvements",
  "config": {
    "top_k": 3
  }
}
```

---

## Internal reasoning (simplified)

### Step 1 — Generation
- bug_agent → null access risk
- performance_agent → N+1 query issue
- solution_agent → add null checks
- strategy_agent → batch fetch profiles

### Step 2 — Interaction
- critic_agent challenges weak hypotheses
- performance_agent reinforces DB issue
- strategy_agent supports batching approach

### Step 3 — Refinement
- duplicate ideas merged
- weak hypotheses decay
- strong hypotheses accumulate support

---

## Final Output

```json
[
  {
    "text": "Database query inside loop creates N+1 performance issue; batch fetch profiles instead.",
    "source": "performance_agent",
    "score": 0.61
  },
  {
    "text": "Accessing user.profile.email without null check may cause runtime errors.",
    "source": "bug_agent",
    "score": 0.55
  },
  {
    "text": "Refactor loop to prefetch related data and add null-safe access.",
    "source": "solution_agent",
    "score": 0.52
  }
]
```

> **What `score` is not.** It is a heuristic ordering weight, not a probability
> and not a measure of correctness. Every hypothesis starts at 0.5 and is moved by
> fixed increments for agreement, contradiction, and decay. Nothing in the current
> runtime compares a hypothesis against the input, so only the relative ordering
> carries information — and that ordering reflects agent agreement, not accuracy.
> Replacing this with a measured fitness signal is Phase 1 of [ROADMAP.md](ROADMAP.md).

---

# 🧳 Travel Planning Demo

Travel planning is a domain workflow built on the same generic BioAgents runtime. Specialized travel agents produce ranked planning insights across destination, itinerary, budget, transportation, food, and feasibility perspectives; the `bee` policy explores options early and refines them later.

An LLM composer normally synthesizes those ranked insights into a schema-validated itinerary. BioAgents then normalizes budget arithmetic, required budget categories, and verification fields before returning the final `TravelPlan` JSON.

## Copy-paste demo

```bash
bioagents travel-plan \
  --destination "Paris, France" \
  --origin "Toronto, Canada" \
  --days 5 \
  --budget 5000 \
  --currency USD \
  --travelers 2 \
  --interests "art,wine,architecture" \
  --local-transport public_transit \
  --airport-transfer taxi \
  --policy bee \
  --top-k 8 \
  --composer-repair-attempts 1 \
  --composer-debug-output .bioagents/debug/paris-composer.json
```

The workflow:

1. Runs specialized travel agents.
2. Coordinates their hypotheses using the selected swarm policy.
3. Selects the highest-ranked insights.
4. Composes a structured travel plan.
5. Normalizes budget arithmetic and required verification fields.
6. Validates the final output before returning it.

## Workflow architecture

```text
Travel request
    ↓
Specialized agents
    ↓
Blackboard hypotheses
    ↓
Policy-based coordination
    ↓
Clustering and ranking
    ↓
Structured LLM composer
    ↓
Deterministic normalization
    ↓
Validated TravelPlan JSON
```

## Travel demo limitations

This workflow is an architectural demonstration, not a booking product.

- No live hotel, flight, transit, or attraction APIs
- Prices are model-generated estimates
- Routes, travel times, accessibility, and availability must be verified
- No real booking or reservation execution
- Different runs and policies may produce different recommendations

Fallback mode:

```bash
bioagents travel-plan \
  --destination "Paris, France" \
  --days 5 \
  --budget 5000 \
  --allow-fallback
```

You can also run the generic hypothesis workflow:

```bash
bioagents run demos/travel_paris.json
```

---

# 🤔 Why not just use a single LLM or agent?

### ❌ Traditional approach
- One agent → one answer
- No internal disagreement
- No refinement loop
- Limited exploration

### ✅ BioAgents approach
- Multiple agents → multiple hypotheses
- Explicit **support vs contradiction**
- Iterative refinement
- Structured ranking

👉 This turns reasoning into a **search problem over ideas**

---

# 🧬 Policies

BioAgents supports pluggable reasoning strategies:

| Policy  | Behavior |
|--------|--------|
| default | Balanced reasoning |
| ant     | Converges via reinforcement |
| bee     | Explore → refine |
| immune  | Focus on anomalies |

Example:

```bash
bioagents run demos/sample_task.json --policy ant
```

> **Current limitation.** The `bee` and `immune` policies select and weight agents
> by hardcoded agent *names* (`bug_agent`, `performance_agent`, ...), so they only
> take effect on `pr_review`-style tasks. On other task types — including
> `travel_planning` — no agent name matches, `novelty_score` and `anomaly_score`
> stay at zero, and `bee` produces the same ranking as `default`. Only `ant`
> behaves differently everywhere, because it does not match on names. Moving
> policies to role-based dispatch is Phase 4 of [ROADMAP.md](ROADMAP.md).

---

# 📚 Roadmap and examples

The current demos are `demos/sample_task.json` (PR review),
`demos/document_task.json`, and `demos/travel_paris.json`.

For where this is going — a real fitness signal, model-driven variation
operators, embedding-based clustering, policies rebuilt as actual ACO/ABC/CLONALG
algorithms, and a benchmark to justify the policy comparison table — see
[ROADMAP.md](ROADMAP.md). It also covers the application domains the engine is
suited to, and the ones it is not.

---

# 🚀 Quickstart

## Installation

```bash
python -m pip install -e .
```

```bash
bioagents run demos/sample_task.json
bioagents run demos/sample_task.json --policy bee
```

## Development

```bash
python -m pip install -e '.[dev]'
pytest
```

---

# 🧱 Core Concepts

- **Agents** → reasoning roles (bug, strategy, solution, etc.)
- **Hypotheses** → competing ideas
- **Blackboard** → shared reasoning space
- **Rules** → reinforce / contradict / decay / prune
- **Clustering** → merge similar ideas

---

# 🔭 Roadmap

- Actionable agents (code edits, document updates)
- Better clustering (embedding-based)
- Additional policies (genetic, evolutionary)
- Visualization of hypothesis evolution

---

# ⚠️ Status and known limitations

BioAgents is at `0.1.x` and is best understood as a working skeleton with an
honest roadmap, not a finished framework.

- **`score` is not confidence.** See the note under the PR review example.
- **Reinforcement rarely fires under a live LLM.** The blackboard keys hypotheses
  on exact normalized text, so two agents must produce near-identical sentences to
  reinforce each other. It fires reliably in fallback mode, where agent output is
  a constant.
- **Clustering is near-duplicate detection**, not semantic. It uses
  `difflib.SequenceMatcher`, so the same idea phrased two ways will not merge.
- **Policies are name-gated**, so `bee` and `immune` are inert outside
  `pr_review`. See the note in the Policies section.
- **Each agent emits one sentence per step**, which keeps the hypothesis
  population small.
- **Agents reason; they do not act.** No file edits, no API calls.
- **LLM fallback is enabled**, so every command runs without a provider
  configured — with correspondingly weaker output.

Each of these has a corresponding phase in [ROADMAP.md](ROADMAP.md).

---

# 📄 License

MIT — see [LICENSE](LICENSE).

---
