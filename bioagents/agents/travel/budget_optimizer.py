from bioagents.agents.base import Agent
from bioagents.llm.provider import Provider
from bioagents.llm.travel_prompts import build_budget_prompt


class BudgetOptimizerAgent(Agent):
    def __init__(self, provider: Provider | None = None):
        super().__init__(
            name="budget_optimizer_agent",
            skills=["allocate_budget", "check_constraints"],
            fallback_text="Treat all costs as estimates and reserve part of the budget for lodging, meals, transport, and tickets.",
            provider=provider,
            prompt_builder=build_budget_prompt,
        )
