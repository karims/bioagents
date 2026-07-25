from bioagents.agents.base import Agent
from bioagents.llm.provider import Provider
from bioagents.llm.travel_prompts import build_destination_research_prompt


class DestinationResearcherAgent(Agent):
    def __init__(self, provider: Provider | None = None):
        super().__init__(
            name="destination_researcher_agent",
            skills=["discover_experiences", "check_constraints"],
            fallback_text="Prioritize one destination-specific experience that matches the stated interests and constraints.",
            provider=provider,
            prompt_builder=build_destination_research_prompt,
        )
