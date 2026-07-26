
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
    "confidence": 0.61
  },
  {
    "text": "Accessing user.profile.email without null check may cause runtime errors.",
    "source": "bug_agent",
    "confidence": 0.55
  },
  {
    "text": "Refactor loop to prefetch related data and add null-safe access.",
    "source": "solution_agent",
    "confidence": 0.52
  }
]
```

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

---

# 📚 More Examples

We are adding more domain-specific examples in:

👉 `EXAMPLES.md`

Planned domains:
- Code review
- Incident analysis
- Product reasoning
- Strategy exploration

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

# ⚠️ Notes

- LLM fallback is enabled  
- Clustering is heuristic (for now)  
- Agents reason, not act (yet)  

---
