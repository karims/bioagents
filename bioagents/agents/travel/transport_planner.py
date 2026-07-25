from bioagents.agents.base import Agent
from bioagents.llm.provider import Provider
from bioagents.llm.travel_prompts import build_transport_prompt


class TransportPlannerAgent(Agent):
    def __init__(self, provider: Provider | None = None):
        super().__init__(
            name="transport_planner_agent",
            skills=["plan_transport", "check_feasibility"],
            fallback_text="Use the requested local transport style but verify routes, transfer times, and accessibility before travel.",
            provider=provider,
            prompt_builder=build_transport_prompt,
        )
