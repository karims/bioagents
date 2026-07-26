from bioagents.agents.base import Agent
from bioagents.llm.provider import Provider
from bioagents.llm.travel_prompts import build_itinerary_prompt


class ItineraryPlannerAgent(Agent):
    def __init__(self, provider: Provider | None = None):
        super().__init__(
            name="itinerary_planner_agent",
            skills=["build_itinerary", "identify_booking_priorities"],
            fallback_text="Group activities by general neighborhood or commonly understood proximity, subject to route verification, and leave room for breaks.",
            provider=provider,
            prompt_builder=build_itinerary_prompt,
        )
