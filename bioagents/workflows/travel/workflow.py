from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from bioagents.core.config import RuntimeConfig
from bioagents.core.runtime import SwarmRuntime
from bioagents.core.task import Task
from bioagents.llm.provider import Provider
from bioagents.workflows.travel.composer import CompositionError, TravelPlanComposer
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
    composer_repair_attempts: int = 1
    composer_debug_output: Path | None = None
    composer_mode: str | None = None
    composer_error: str | None = None
    composer_validation_errors: list[str] = field(default_factory=list)
    composer_repair_attempted: bool = False
    composer_repair_succeeded: bool = False
    composer_structured_output_used: bool = False
    composer_provider_mode: str | None = None
    composer_budget_categories_normalized: bool = False
    composer_budget_normalized: bool = False
    composer_verification_normalized: bool = False

    def run(
        self,
        mode: str = "fallback",
        emit: Callable[[str], None] | None = None,
        allow_fallback: bool = False,
    ) -> TravelPlan:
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
        try:
            result = TravelPlanComposer(
                provider=self.provider,
                repair_attempts=self.composer_repair_attempts,
                debug_output=self.composer_debug_output,
            ).compose_result(
                self.request,
                hypotheses,
                allow_fallback=allow_fallback,
            )
        except CompositionError as exc:
            self.composer_mode = "failed"
            self.composer_error = exc.category
            self.composer_validation_errors = exc.validation_errors
            self.composer_repair_attempted = exc.repair_attempted
            self.composer_repair_succeeded = exc.repair_succeeded
            self.composer_structured_output_used = exc.structured_output_used
            self.composer_provider_mode = exc.provider_mode
            self.composer_budget_categories_normalized = exc.budget_categories_normalized
            self.composer_budget_normalized = exc.budget_normalized
            self.composer_verification_normalized = exc.verification_normalized
            if emit is not None:
                emit("composer_mode=failed")
                emit(f"composer_error={exc.category}")
                emit(f"composer_provider_mode={exc.provider_mode or 'unknown'}")
                emit(f"composer_budget_categories_normalized={str(exc.budget_categories_normalized).lower()}")
                emit(f"composer_budget_normalized={str(exc.budget_normalized).lower()}")
                emit(f"composer_verification_normalized={str(exc.verification_normalized).lower()}")
                emit(
                    "composer_initial_validation="
                    f"{'failed' if exc.initial_validation_errors else 'not_applicable'}"
                )
                emit(f"composer_initial_validation_error_count={len(exc.initial_validation_errors)}")
                emit(f"composer_repair_attempted={str(exc.repair_attempted).lower()}")
                emit("composer_repair_result=failed")
                emit(f"composer_repair_validation_error_count={len(exc.repair_validation_errors)}")
                emit(
                    f"composer_structured_output_used={str(exc.structured_output_used).lower()}"
                )
                for error in exc.initial_validation_errors[:5]:
                    emit(f"composer_initial_validation_error={error}")
                for error in exc.repair_validation_errors[:5]:
                    emit(f"composer_repair_validation_error={error}")
            raise

        self.composer_mode = result.mode
        self.composer_error = result.error_category
        self.composer_validation_errors = result.validation_errors
        self.composer_repair_attempted = result.repair_attempted
        self.composer_repair_succeeded = result.repair_succeeded
        self.composer_structured_output_used = result.structured_output_used
        self.composer_provider_mode = result.provider_mode
        self.composer_budget_categories_normalized = result.budget_categories_normalized
        self.composer_budget_normalized = result.budget_normalized
        self.composer_verification_normalized = result.verification_normalized
        if emit is not None:
            emit(f"composer_mode={result.mode}")
            emit(f"composer_error={result.error_category or 'none'}")
            emit(f"composer_provider_mode={result.provider_mode or 'unknown'}")
            emit(f"composer_budget_categories_normalized={str(result.budget_categories_normalized).lower()}")
            emit(f"composer_budget_normalized={str(result.budget_normalized).lower()}")
            emit(f"composer_verification_normalized={str(result.verification_normalized).lower()}")
            emit(
                "composer_initial_validation="
                f"{'passed' if not result.initial_validation_errors and result.mode in {'llm_structured', 'deterministic_fallback'} else 'failed' if result.initial_validation_errors else 'not_applicable'}"
            )
            emit(f"composer_initial_validation_error_count={len(result.initial_validation_errors)}")
            emit(f"composer_repair_attempted={str(result.repair_attempted).lower()}")
            emit(
                "composer_repair_result="
                f"{'succeeded' if result.repair_succeeded else 'not_attempted' if not result.repair_attempted else 'failed'}"
            )
            emit(f"composer_repair_validation_error_count={len(result.repair_validation_errors)}")
            emit(f"composer_structured_output_used={str(result.structured_output_used).lower()}")
            for error in result.initial_validation_errors[:5]:
                emit(f"composer_initial_validation_error={error}")
            for error in result.repair_validation_errors[:5]:
                emit(f"composer_repair_validation_error={error}")
        return result.plan

    def to_task(self) -> Task:
        return Task(
            task_type="travel_planning",
            title=f"{self.request.days}-day trip to {self.request.destination}",
            data=format_travel_request(self.request),
            objective=TRAVEL_OBJECTIVE,
        )
