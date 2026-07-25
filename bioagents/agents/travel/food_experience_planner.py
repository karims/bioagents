from bioagents.agents.base import Agent
from bioagents.llm.provider import Provider
from bioagents.llm.travel_prompts import build_food_prompt


class FoodExperiencePlannerAgent(Agent):
    def __init__(self, provider: Provider | None = None):
        super().__init__(
            name="food_experience_agent",
            skills=["recommend_food", "check_constraints"],
            fallback_text="Choose food experiences near planned activities and verify dietary fit before booking.",
            provider=provider,
            prompt_builder=build_food_prompt,
        )
