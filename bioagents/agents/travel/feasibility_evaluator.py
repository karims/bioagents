from typing import Any

from bioagents.agents.base import Agent
from bioagents.core.models import CritiqueSubmission, Hypothesis, HypothesisSubmission, Submission
from bioagents.core.skills import get_skill_descriptions
from bioagents.core.task import Task
from bioagents.llm.provider import Provider
from bioagents.llm.travel_prompts import build_feasibility_prompt


class FeasibilityEvaluatorAgent(Agent):
    def __init__(self, provider: Provider | None = None):
        super().__init__(
            name="feasibility_evaluator_agent",
            role="evaluator",
            skills=["check_feasibility", "check_constraints", "identify_tradeoffs"],
            fallback_text="Challenge one overcrowded, expensive, mixed-currency, unsupported-routing, or constraint-breaking idea.",
            provider=provider,
            prompt_builder=build_feasibility_prompt,
        )

    def act(self, task: Task, board: Any) -> list[Submission]:
        self.last_provider_warning = None

        if self.provider is not None and self.prompt_builder is not None:
            try:
                text = self._clean_generated_text(
                    self.provider.generate(
                        self.prompt_builder(
                            task,
                            board,
                            self.skills,
                            get_skill_descriptions(self.skills),
                        )
                    ).strip()
                )
            except Exception:
                provider_name = getattr(self.provider, "mode_name", "provider")
                self.last_provider_warning = (
                    f"provider_warning={provider_name} generation failed; using fallback"
                )
                text = ""
            if text:
                return [HypothesisSubmission(hypothesis=Hypothesis(text=text, source=self.name))]

        hypotheses = board.get_all()
        if hypotheses:
            return [CritiqueSubmission(target_text=hypotheses[0].text, source=self.name)]

        return [
            HypothesisSubmission(
                hypothesis=Hypothesis(text=self.fallback_text or "", source=self.name)
            )
        ]
