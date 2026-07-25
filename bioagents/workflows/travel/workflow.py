from dataclasses import dataclass
from typing import Callable

from bioagents.core.config import RuntimeConfig
from bioagents.core.runtime import SwarmRuntime
from bioagents.core.task import Task
from bioagents.llm.provider import Provider
from bioagents.workflows.travel.composer import TravelPlanComposer
from bioagents.workflows.travel.formatting import format_travel_request
from bioagents.workflows.travel.models import TravelPlan, TravelRequest


TRAVEL_OBJECTIVE = (
    "produce a feasible, enjoyable, budget-aware travel plan aligned with the supplied interests and constraints"
)


@dataclass
class TravelPlannerWorkflow:
    request: TravelRequest
    provider: Provider | None = None
    policy: str = "bee"
    max_steps: int = 3
    top_k: int | None = 8
    similarity_threshold: float = 0.85

    def run(self, mode: str = "fallback", emit: Callable[[str], None] | None = None) -> TravelPlan:
        task = self.to_task()
        runtime = SwarmRuntime.from_config(
            RuntimeConfig(
                policy=self.policy,
                max_steps=self.max_steps,
                top_k=self.top_k,
                similarity_threshold=self.similarity_threshold,
            ),
            task_type=task.task_type,
            provider=self.provider,
        )
        hypotheses = (
            runtime.run_with_telemetry(task, mode=mode, emit=emit)
            if emit is not None
            else runtime.run(task)
        )
        return TravelPlanComposer(provider=self.provider).compose(self.request, hypotheses)

    def to_task(self) -> Task:
        return Task(
            task_type="travel_planning",
            title=f"{self.request.days}-day trip to {self.request.destination}",
            data=format_travel_request(self.request),
            objective=TRAVEL_OBJECTIVE,
        )
