import json
import re
from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

from bioagents.core.models import Hypothesis
from bioagents.llm.provider import (
    Provider,
    ProviderStructuredOutputError,
    StructuredGenerationResult,
)
from bioagents.workflows.travel.classification import (
    ClassifiedHypothesis,
    classify_hypotheses,
    grouped_hypotheses,
    sanitize_hypothesis_text,
)
from bioagents.workflows.travel.formatting import format_travel_request
from bioagents.workflows.travel.models import (
    BudgetItem,
    TravelActivity,
    TravelDay,
    TravelPlan,
    TravelRequest,
    build_travel_plan_json_schema,
    preflight_json_schema,
    travel_plan_from_dict,
    travel_plan_to_dict,
)
from bioagents.workflows.travel.validator import (
    ValidationIssue,
    dominant_category,
    validate_travel_plan,
)


DEFAULT_FALLBACK_WEIGHTS = {
    "lodging": Decimal("0.35"),
    "food": Decimal("0.20"),
    "local_transport": Decimal("0.10"),
    "activities": Decimal("0.20"),
    "contingency": Decimal("0.10"),
    "unallocated": Decimal("0.05"),
}
BOTH_LODGING_AND_FLIGHTS_WEIGHTS = {
    "flights": Decimal("0.25"),
    "lodging": Decimal("0.30"),
    "food": Decimal("0.15"),
    "local_transport": Decimal("0.08"),
    "activities": Decimal("0.12"),
    "contingency": Decimal("0.05"),
    "unallocated": Decimal("0.05"),
}
FLIGHT_WEIGHT_WHEN_ADDED = Decimal("0.30")
CENT = Decimal("0.01")
VERIFICATION_STANDARD_ENTRIES = {
    "route": "Verify routes and transit options.",
    "distance": "Verify distances between planned activities.",
    "accessibility": "Confirm accessibility requirements and venue access.",
    "travel_time": "Verify expected travel times.",
}
LODGING_PENDING_NOTE = (
    "Lodging cost requires estimation after arrival, departure, and hotel details are confirmed."
)
FLIGHTS_PENDING_NOTE = (
    "Flight cost requires estimation after dates and itinerary details are confirmed."
)
LODGING_PENDING_NOTICE = (
    "Lodging is included as a pending estimate and is not reflected in the current estimated total."
)
FLIGHTS_PENDING_NOTICE = (
    "Flights are included as a pending estimate and are not reflected in the current estimated total."
)


@dataclass
class BudgetNormalizationResult:
    issues: list[ValidationIssue]
    debug: dict[str, Any]

    @property
    def changed(self) -> bool:
        return bool(self.debug["changed"])


@dataclass
class BudgetCategoryNormalizationResult:
    debug: dict[str, Any]

    @property
    def changed(self) -> bool:
        return bool(self.debug["changed"])


@dataclass
class VerificationNormalizationResult:
    debug: dict[str, Any]

    @property
    def changed(self) -> bool:
        return bool(self.debug["changed"])


@dataclass
class TravelCompositionResult:
    plan: TravelPlan | None
    mode: str
    error_category: str | None = None
    validation_errors: list[str] = None
    repair_attempted: bool = False
    repair_succeeded: bool = False
    structured_output_used: bool = False
    provider_mode: str | None = None
    budget_categories_normalized: bool = False
    budget_normalized: bool = False
    verification_normalized: bool = False
    initial_validation_errors: list[str] = None
    repair_validation_errors: list[str] = None

    def __post_init__(self) -> None:
        if self.validation_errors is None:
            self.validation_errors = []
        if self.initial_validation_errors is None:
            self.initial_validation_errors = []
        if self.repair_validation_errors is None:
            self.repair_validation_errors = []


class CompositionError(Exception):
    def __init__(
        self,
        category: str,
        validation_errors: list[str] | None = None,
        repair_attempted: bool = False,
        repair_succeeded: bool = False,
        structured_output_used: bool = False,
        provider_mode: str | None = None,
        budget_categories_normalized: bool = False,
        budget_normalized: bool = False,
        verification_normalized: bool = False,
        initial_validation_errors: list[str] | None = None,
        repair_validation_errors: list[str] | None = None,
    ):
        super().__init__(category)
        self.category = category
        self.validation_errors = validation_errors or []
        self.repair_attempted = repair_attempted
        self.repair_succeeded = repair_succeeded
        self.structured_output_used = structured_output_used
        self.provider_mode = provider_mode
        self.budget_categories_normalized = budget_categories_normalized
        self.budget_normalized = budget_normalized
        self.verification_normalized = verification_normalized
        self.initial_validation_errors = initial_validation_errors or []
        self.repair_validation_errors = repair_validation_errors or []


class TravelPlanComposer:
    def __init__(
        self,
        provider: Provider | None = None,
        repair_attempts: int = 1,
        debug_output: Path | None = None,
    ):
        if repair_attempts not in {0, 1}:
            raise ValueError("repair_attempts must be 0 or 1")
        self.provider = provider
        self.repair_attempts = repair_attempts
        self.debug_output = debug_output
        self.debug_data: dict[str, Any] = {}

    def compose(self, request: TravelRequest, hypotheses: list[Hypothesis]) -> TravelPlan:
        return self.compose_result(request, hypotheses, allow_fallback=True).plan

    def compose_result(
        self,
        request: TravelRequest,
        hypotheses: list[Hypothesis],
        allow_fallback: bool = False,
    ) -> TravelCompositionResult:
        classified = classify_hypotheses(hypotheses, request.currency)
        schema = build_travel_plan_json_schema(request)
        self.debug_data = {
            "request": asdict(request),
            "classified_hypotheses": [asdict(item) for item in classified],
            "schema": schema,
        }

        schema_issues = preflight_json_schema(schema)
        if schema_issues:
            self.debug_data["schema_preflight_errors"] = schema_issues
            return self._handle_failure(
                request,
                classified,
                "invalid_schema",
                schema_issues,
                allow_fallback,
                False,
            )

        if self.provider is None:
            result = TravelCompositionResult(
                plan=self._fallback_plan(request, classified),
                mode="deterministic_fallback",
                error_category="provider_unavailable",
                structured_output_used=False,
                provider_mode="none",
            )
            self._write_debug(result)
            return result

        try:
            first = self._generate(request, classified, schema, repair=False)
        except ProviderStructuredOutputError as exc:
            self.debug_data["provider_debug"] = exc.debug
            result = self._failure_or_fallback(
                request,
                classified,
                category=exc.category,
                allow_fallback=allow_fallback,
                structured_output_used=False,
                provider_mode=exc.debug.get("generation_mode"),
            )
            self._write_debug(result)
            if result.mode == "failed":
                raise CompositionError(exc.category, provider_mode=exc.debug.get("generation_mode")) from exc
            return result
        except Exception as exc:
            self.debug_data["provider_debug"] = {
                "provider": getattr(self.provider, "mode_name", None),
                "model": getattr(self.provider, "model", None),
                "api_mode": None,
                "generation_mode": None,
                "structured_request_attempted": True,
                "structured_output_used": False,
                "http_status": None,
                "error_code": None,
                "exception_type": type(exc).__name__,
                "sanitized_message": str(exc).replace("\n", " ")[:500],
            }
            result = self._failure_or_fallback(
                request,
                classified,
                category="provider_error",
                allow_fallback=allow_fallback,
                structured_output_used=False,
                provider_mode=None,
            )
            self._write_debug(result)
            if result.mode == "failed":
                raise CompositionError("provider_error") from exc
            return result

        self.debug_data["raw_provider_text"] = first.raw_text
        self.debug_data["parsed_provider_object"] = first.parsed
        self.debug_data["provider_debug"] = first.provider_debug or self._result_debug(first)

        if first.mode == "refusal":
            return self._handle_failure(
                request,
                classified,
                "provider_refusal",
                [],
                allow_fallback,
                first.structured_output_used,
                provider_mode=first.generation_mode,
            )
        if first.mode == "incomplete":
            return self._handle_failure(
                request,
                classified,
                "incomplete_response",
                [],
                allow_fallback,
                first.structured_output_used,
                provider_mode=first.generation_mode,
            )
        if first.raw_text is not None and not first.raw_text.strip() and first.parsed is None:
            return self._handle_failure(
                request,
                classified,
                "empty_response",
                [],
                allow_fallback,
                first.structured_output_used,
                provider_mode=first.generation_mode,
            )
        plan, issues, category, budget_categories_changed, budget_changed, verification_changed = self._plan_and_issues(
            first.parsed,
            request,
            classified,
            "initial",
        )
        initial_validation_errors = [issue.format() for issue in issues]
        if plan is not None and not issues:
            result = TravelCompositionResult(
                plan=plan,
                mode="llm_structured",
                structured_output_used=first.structured_output_used,
                provider_mode=first.generation_mode,
                budget_categories_normalized=budget_categories_changed,
                budget_normalized=budget_changed,
                verification_normalized=verification_changed,
                initial_validation_errors=[],
            )
            self._write_debug(result)
            return result

        validation_errors = initial_validation_errors
        repair_allowed = category in {"semantic_validation_failed", "currency_validation_failed"}
        if self.repair_attempts == 1 and first.parsed is not None and repair_allowed:
            repair = self._repair(request, classified, schema, first.parsed, validation_errors)
            self.debug_data["repair_response"] = {
                "raw_text": repair.raw_text,
                "parsed": repair.parsed,
                "mode": repair.mode,
                "structured_output_used": repair.structured_output_used,
                "provider_debug": repair.provider_debug or self._result_debug(repair),
            }
            repaired_plan, repaired_issues, repaired_category, repair_budget_categories_changed, repair_budget_changed, repair_verification_changed = self._plan_and_issues(
                repair.parsed,
                request,
                classified,
                "repair",
            )
            repair_validation_errors = [issue.format() for issue in repaired_issues]
            if repaired_plan is not None and not repaired_issues:
                result = TravelCompositionResult(
                    plan=repaired_plan,
                    mode="llm_repaired",
                    validation_errors=validation_errors,
                    repair_attempted=True,
                    repair_succeeded=True,
                    structured_output_used=repair.structured_output_used,
                    provider_mode=repair.generation_mode,
                    budget_categories_normalized=budget_categories_changed or repair_budget_categories_changed,
                    budget_normalized=budget_changed or repair_budget_changed,
                    verification_normalized=verification_changed or repair_verification_changed,
                    initial_validation_errors=initial_validation_errors,
                    repair_validation_errors=[],
                )
                self._write_debug(result)
                return result
            validation_errors = repair_validation_errors or validation_errors
            category = "repair_failed"

        return self._handle_failure(
            request,
            classified,
            category or "schema_validation_failed",
            validation_errors,
            allow_fallback,
            first.structured_output_used,
            repair_attempted=self.repair_attempts == 1 and first.parsed is not None and repair_allowed,
            provider_mode=first.generation_mode,
            budget_categories_normalized=budget_categories_changed,
            budget_normalized=budget_changed,
            verification_normalized=verification_changed,
            initial_validation_errors=initial_validation_errors,
            repair_validation_errors=validation_errors if category == "repair_failed" else [],
        )

    def _generate(
        self,
        request: TravelRequest,
        classified: list[ClassifiedHypothesis],
        schema: dict,
        repair: bool,
    ) -> StructuredGenerationResult:
        prompt = self._repair_prompt(request, classified, schema) if repair else self._prompt(request, classified, schema)
        return self.provider.generate_structured(prompt, schema, "travel_plan")

    def _result_debug(self, result: StructuredGenerationResult) -> dict:
        return {
            "provider": result.provider_name,
            "model": result.model,
            "api_mode": None,
            "generation_mode": result.generation_mode or result.mode,
            "structured_request_attempted": result.structured_output_used,
            "structured_output_used": result.structured_output_used,
            "http_status": None,
            "error_code": None,
            "exception_type": None,
            "sanitized_message": result.sanitized_failure_detail,
        }

    def _repair(
        self,
        request: TravelRequest,
        classified: list[ClassifiedHypothesis],
        schema: dict,
        invalid_payload: dict,
        validation_errors: list[str],
    ) -> StructuredGenerationResult:
        self.debug_data["invalid_provider_object"] = invalid_payload
        self.debug_data["validation_errors"] = validation_errors
        self.debug_data["repair_prompt_context"] = {
            "validation_errors": validation_errors,
        }
        prompt = self._repair_prompt(
            request,
            classified,
            schema,
            invalid_payload=invalid_payload,
            validation_errors=validation_errors,
        )
        return self.provider.generate_structured(prompt, schema, "travel_plan")

    def _plan_and_issues(
        self,
        payload: dict | None,
        request: TravelRequest,
        classified: list[ClassifiedHypothesis],
        phase: str,
    ) -> tuple[TravelPlan | None, list[ValidationIssue], str | None, bool, bool, bool]:
        if payload is None:
            return None, [ValidationIssue("response", "could not parse JSON object", "invalid_json")], "invalid_json", False, False, False
        try:
            plan = travel_plan_from_dict(payload)
        except ValueError as exc:
            return None, [ValidationIssue("response", str(exc), "structural_validation_failed")], "structural_validation_failed", False, False, False
        category_normalization = self._normalize_required_budget_categories(plan, request)
        self.debug_data[f"{phase}_budget_category_normalization"] = category_normalization.debug
        if phase == "initial":
            self.debug_data["budget_category_normalization"] = category_normalization.debug
        normalization = self._normalize_budget(plan, request)
        self.debug_data[f"{phase}_budget_normalization"] = normalization.debug
        if phase == "initial":
            self.debug_data["budget_normalization"] = normalization.debug
        if normalization.issues:
            return plan, normalization.issues, dominant_category(normalization.issues), category_normalization.changed, normalization.changed, False
        self._soften_transport_notes(plan)
        self._soften_lodging_notes(plan)
        verification_normalization = self._normalize_verification_required(plan)
        self.debug_data[f"{phase}_verification_normalization"] = verification_normalization.debug
        if phase == "initial":
            self.debug_data["verification_normalization"] = verification_normalization.debug
        issues = validate_travel_plan(plan, request, classified, strict_llm=True)
        if not issues:
            return plan, [], None, category_normalization.changed, normalization.changed, verification_normalization.changed
        return plan, issues, dominant_category(issues), category_normalization.changed, normalization.changed, verification_normalization.changed

    def _normalize_budget(self, plan: TravelPlan, request: TravelRequest) -> BudgetNormalizationResult:
        provider_estimated_total = plan.estimated_total
        provider_unallocated_budget = plan.unallocated_budget
        issues: list[ValidationIssue] = []
        categories: set[str] = set()
        total = Decimal("0.00")
        for index, item in enumerate(plan.budget_breakdown):
            category = self._normalized_budget_category(item.category)
            if not category:
                issues.append(ValidationIssue(f"budget_breakdown[{index}].category", "category is required", "budget_validation_failed"))
            elif category in categories:
                issues.append(ValidationIssue("budget_breakdown", f"duplicate category {item.category}", "budget_validation_failed"))
            categories.add(category)
            amount = Decimal(str(item.estimated_cost)).quantize(CENT, rounding=ROUND_HALF_UP)
            if amount < 0:
                issues.append(ValidationIssue(f"budget_breakdown[{index}].estimated_cost", "budget item cost must not be negative", "budget_validation_failed"))
            item.estimated_cost = float(amount)
            total += amount
        computed_unallocated = (Decimal(str(request.budget)).quantize(CENT) - total).quantize(CENT, rounding=ROUND_HALF_UP)
        if total > Decimal(str(request.budget)).quantize(CENT):
            issues.append(ValidationIssue("estimated_total", "must not exceed requested budget", "budget_validation_failed"))
        if computed_unallocated < 0:
            issues.append(ValidationIssue("unallocated_budget", "must not be negative", "budget_validation_failed"))
        plan.estimated_total = float(total)
        plan.unallocated_budget = float(computed_unallocated)
        debug = {
            "provider_estimated_total": provider_estimated_total,
            "provider_unallocated_budget": provider_unallocated_budget,
            "computed_estimated_total": plan.estimated_total,
            "computed_unallocated_budget": plan.unallocated_budget,
            "changed": (
                Decimal(str(provider_estimated_total)).quantize(CENT, rounding=ROUND_HALF_UP) != total
                or Decimal(str(provider_unallocated_budget)).quantize(CENT, rounding=ROUND_HALF_UP) != computed_unallocated
            ),
        }
        return BudgetNormalizationResult(issues=issues, debug=debug)

    def _normalize_required_budget_categories(
        self,
        plan: TravelPlan,
        request: TravelRequest,
    ) -> BudgetCategoryNormalizationResult:
        categories = {
            self._normalized_budget_category(item.category)
            for item in plan.budget_breakdown
            if self._normalized_budget_category(item.category)
        }
        missing: list[str] = []
        appended: list[dict[str, Any]] = []
        if request.include_lodging_in_budget and "lodging" not in categories:
            item = BudgetItem("Lodging", 0, LODGING_PENDING_NOTE)
            plan.budget_breakdown.append(item)
            self._append_once(plan.assumptions, LODGING_PENDING_NOTICE)
            missing.append("lodging")
            appended.append(asdict(item))
        if request.include_flights_in_budget and "flights" not in categories:
            item = BudgetItem("Flights", 0, FLIGHTS_PENDING_NOTE)
            plan.budget_breakdown.append(item)
            self._append_once(plan.assumptions, FLIGHTS_PENDING_NOTICE)
            missing.append("flights")
            appended.append(asdict(item))
        return BudgetCategoryNormalizationResult(
            {
                "missing_required_categories": missing,
                "appended_categories": appended,
                "changed": bool(appended),
            }
        )

    def _append_once(self, items: list[str], value: str) -> None:
        if value not in items:
            items.append(value)

    def _normalized_budget_category(self, category: str) -> str:
        key = " ".join(category.lower().replace("_", " ").split())
        synonyms = {
            "hotel": "lodging",
            "accommodation": "lodging",
            "accommodations": "lodging",
            "flight": "flights",
            "airfare": "flights",
            "air travel": "flights",
            "transport": "local transport",
            "transportation": "local transport",
            "dining": "food",
            "meals": "food",
            "meal": "food",
            "activity": "activities",
            "attractions": "activities",
            "attraction": "activities",
        }
        return synonyms.get(key, key)

    def _normalize_verification_required(self, plan: TravelPlan) -> VerificationNormalizationResult:
        original_entries = list(plan.verification_required)
        coverage = self._verification_coverage(original_entries)
        order = ["route", "distance", "accessibility", "travel_time"]
        missing = [concept for concept in order if not coverage[concept]]
        existing = {entry.strip().lower() for entry in plan.verification_required}
        appended: list[str] = []
        for concept in missing:
            entry = VERIFICATION_STANDARD_ENTRIES[concept]
            if entry.lower() not in existing:
                plan.verification_required.append(entry)
                existing.add(entry.lower())
                appended.append(entry)
        return VerificationNormalizationResult(
            {
                "original_entries": original_entries,
                "missing_concepts": missing,
                "appended_entries": appended,
                "changed": bool(appended),
            }
        )

    def _verification_coverage(self, entries: list[str]) -> dict[str, bool]:
        text = " ".join(entries).lower()
        return {
            "route": "route" in text or "routing" in text,
            "distance": "distance" in text,
            "accessibility": "accessibility" in text or "accessible" in text,
            "travel_time": any(
                phrase in text
                for phrase in (
                    "travel time",
                    "travel times",
                    "journey time",
                    "journey times",
                    "transit time",
                    "transit times",
                    "transit duration",
                    "transit durations",
                )
            ),
        }

    def _soften_transport_notes(self, plan: TravelPlan) -> None:
        for day in plan.itinerary:
            for activity in day.activities:
                if activity.transport_note:
                    activity.transport_note = self._softened_transport_note(activity.transport_note)

    def _softened_transport_note(self, text: str) -> str:
        replacements = [
            (r"\bShort walk from\b", "Verify walking distance from"),
            (r"\bWalking distance from\b", "Verify walking distance from"),
            (r"\bAccessible routes available\.?", "Verify accessible routes."),
            (r"\bEasily accessible via metro\.?", "Verify the most suitable metro route."),
        ]
        cleaned = text
        for pattern, replacement in replacements:
            cleaned = re.sub(pattern, replacement, cleaned, flags=re.IGNORECASE)
        return cleaned

    def _soften_lodging_notes(self, plan: TravelPlan) -> None:
        unsupported = "Assumed hotel stay for 5 nights."
        softened = "Estimated hotel stay; confirm the required number of nights from arrival and departure dates."
        for item in plan.budget_breakdown:
            if item.notes:
                item.notes = item.notes.replace(unsupported, softened)

    def _handle_failure(
        self,
        request: TravelRequest,
        classified: list[ClassifiedHypothesis],
        category: str,
        validation_errors: list[str],
        allow_fallback: bool,
        structured_output_used: bool,
        repair_attempted: bool = False,
        provider_mode: str | None = None,
        budget_categories_normalized: bool = False,
        budget_normalized: bool = False,
        verification_normalized: bool = False,
        initial_validation_errors: list[str] | None = None,
        repair_validation_errors: list[str] | None = None,
    ) -> TravelCompositionResult:
        result = self._failure_or_fallback(
            request,
            classified,
            category,
            allow_fallback,
            structured_output_used,
            validation_errors,
            repair_attempted,
            provider_mode,
            budget_categories_normalized,
            budget_normalized,
            verification_normalized,
            initial_validation_errors,
            repair_validation_errors,
        )
        self._write_debug(result)
        if result.mode == "failed":
            raise CompositionError(
                category,
                validation_errors=validation_errors,
                repair_attempted=repair_attempted,
                structured_output_used=structured_output_used,
                provider_mode=provider_mode,
                budget_categories_normalized=budget_categories_normalized,
                budget_normalized=budget_normalized,
                verification_normalized=verification_normalized,
                initial_validation_errors=initial_validation_errors or [],
                repair_validation_errors=repair_validation_errors or [],
            )
        return result

    def _failure_or_fallback(
        self,
        request: TravelRequest,
        classified: list[ClassifiedHypothesis],
        category: str,
        allow_fallback: bool,
        structured_output_used: bool,
        validation_errors: list[str] | None = None,
        repair_attempted: bool = False,
        provider_mode: str | None = None,
        budget_categories_normalized: bool = False,
        budget_normalized: bool = False,
        verification_normalized: bool = False,
        initial_validation_errors: list[str] | None = None,
        repair_validation_errors: list[str] | None = None,
    ) -> TravelCompositionResult:
        if allow_fallback:
            return TravelCompositionResult(
                plan=self._fallback_plan(request, classified),
                mode="deterministic_fallback",
                error_category=category,
                validation_errors=validation_errors or [],
                repair_attempted=repair_attempted,
                repair_succeeded=False,
                structured_output_used=structured_output_used,
                provider_mode=provider_mode,
                budget_categories_normalized=budget_categories_normalized,
                budget_normalized=budget_normalized,
                verification_normalized=verification_normalized,
                initial_validation_errors=initial_validation_errors or [],
                repair_validation_errors=repair_validation_errors or [],
            )
        return TravelCompositionResult(
            plan=None,
            mode="failed",
            error_category=category,
            validation_errors=validation_errors or [],
            repair_attempted=repair_attempted,
            repair_succeeded=False,
            structured_output_used=structured_output_used,
            provider_mode=provider_mode,
            budget_categories_normalized=budget_categories_normalized,
            budget_normalized=budget_normalized,
            verification_normalized=verification_normalized,
            initial_validation_errors=initial_validation_errors or [],
            repair_validation_errors=repair_validation_errors or [],
        )

    def _prompt(
        self,
        request: TravelRequest,
        classified: list[ClassifiedHypothesis],
        schema: dict,
    ) -> str:
        return (
            "Return a complete JSON object that strictly conforms to the supplied JSON Schema. "
            "Use the schema as the contract, not as an example. Do not include markdown or prose outside JSON.\n"
            "Transform categorized swarm insights into a coherent travel plan. Do not copy whole hypotheses unless wording naturally fits. "
            "Destination and itinerary insights may influence activities. Food insights may influence food activities and food_recommendations. "
            "Transport insights belong in transport fields or actual day 1/final-day transfer activities. Budget insights belong in budget_breakdown. "
            "Feasibility insights belong in assumptions, cautions, corrections, or rejected-plan guidance.\n"
            "Use numeric fields for authoritative monetary amounts. "
            f"The global currency is {request.currency}; requested-currency prose is allowed only when consistent with numeric fields. "
            "Do not convert or mention alternative currencies. "
            "The application normalizes estimated_total and unallocated_budget from budget_breakdown.\n"
            "Do not make route-optimization, precise timing, verified-proximity, booking, live-price, or live-availability claims. "
            "Use approximate area grouping language and include route verification.\n"
            f"Request:\n{format_travel_request(request)}\n"
            f"Categorized swarm evidence:\n{json.dumps(grouped_hypotheses(classified), indent=2)}\n"
            f"JSON Schema:\n{json.dumps(schema, indent=2)}"
        )

    def _repair_prompt(
        self,
        request: TravelRequest,
        classified: list[ClassifiedHypothesis],
        schema: dict,
        invalid_payload: dict | None = None,
        validation_errors: list[str] | None = None,
    ) -> str:
        return (
            "Repair the invalid travel plan by returning a complete corrected JSON object. "
            "Do not explain the repair. Do not omit required fields. Use the same schema exactly. "
            "Do not change destination, days, travelers, currency, requested_budget, or other request constants. "
            "Do not invent a new estimated_total; budget totals are normalized by the application from budget_breakdown. "
            "Preserve the existing budget_breakdown unless a listed semantic error requires changing categories. "
            "Fix only the listed semantic errors. Do not reintroduce foreign currencies. "
            "Ensure route, distance, accessibility, and travel-time verification concepts are covered. "
            "Preserve valid itinerary content where possible.\n"
            f"Request:\n{format_travel_request(request)}\n"
            f"Validation errors:\n{json.dumps(validation_errors or [], indent=2)}\n"
            f"Invalid object:\n{json.dumps(invalid_payload or {}, indent=2)}\n"
            f"Categorized swarm evidence:\n{json.dumps(grouped_hypotheses(classified), indent=2)}\n"
            f"JSON Schema:\n{json.dumps(schema, indent=2)}"
        )

    def _fallback_plan(
        self,
        request: TravelRequest,
        classified: list[ClassifiedHypothesis],
    ) -> TravelPlan:
        by_category = {name: [] for name in ("destination", "itinerary", "budget", "transport", "food", "feasibility", "other")}
        for insight in classified:
            by_category[insight.category].append(insight)
        activity_insights = by_category["destination"] + by_category["itinerary"]
        food_insights = by_category["food"]
        itinerary = [
            TravelDay(
                day=day,
                theme=self._fallback_theme(day, request, activity_insights),
                activities=self._fallback_activities(day, request, activity_insights, food_insights),
            )
            for day in range(1, request.days + 1)
        ]
        budget, unallocated = self._fallback_budget(request, by_category["budget"])
        estimated_total = round(sum(item.estimated_cost for item in budget), 2)
        plan = TravelPlan(
            schema_version="1.0",
            destination=request.destination,
            days=request.days,
            travelers=request.travelers,
            currency=request.currency,
            requested_budget=request.budget,
            estimated_total=estimated_total,
            unallocated_budget=unallocated,
            summary="Deterministic fallback travel plan; use as a structured draft requiring verification.",
            assumptions=[
                "This is deterministic fallback output because LLM composition was unavailable or not allowed.",
                "All costs are rough estimates represented only in numeric fields.",
                "Excluded budget categories are not counted in estimated_total.",
            ],
            itinerary=itinerary,
            budget_breakdown=budget,
            local_transport_plan=[
                "Use the requested local transport preference after verification.",
                "Group activities using broad neighborhood knowledge, subject to route verification.",
                *[insight.text for insight in by_category["transport"]],
            ],
            food_recommendations=[
                *[f"Prioritize {preference}; verify dietary fit." for preference in request.food_preferences],
                *[insight.text for insight in food_insights],
            ]
            or ["Choose dining areas near planned activities and verify dietary fit."],
            booking_priorities=[
                "Verify lodging, high-demand attractions, restaurants, and transport before committing.",
            ],
            cautions=[
                "This workflow does not make bookings or verify real-time availability.",
                "Do not rely on approximate area grouping until routes and timing are checked.",
                *[insight.text for insight in by_category["feasibility"]],
            ],
            verification_required=[
                "Prices",
                "Opening hours",
                "Ticket availability",
                "Restaurant availability",
                "Transit schedules",
                "Routes, distances, accessibility, and travel times",
            ],
            swarm_insights=[insight.text for insight in classified],
        )
        return plan

    def _fallback_theme(
        self,
        day: int,
        request: TravelRequest,
        insights: list[ClassifiedHypothesis],
    ) -> str:
        if day == 1 and request.arrival_time:
            return "Arrival and orientation"
        if day == request.days and request.departure_time:
            return "Departure-friendly planning"
        if day <= len(insights):
            return "Approximate area exploration"
        return "Flexible independent exploration"

    def _fallback_activities(
        self,
        day: int,
        request: TravelRequest,
        activity_insights: list[ClassifiedHypothesis],
        food_insights: list[ClassifiedHypothesis],
    ) -> list[TravelActivity]:
        if day <= len(activity_insights):
            insight = activity_insights[day - 1]
            return [
                TravelActivity(
                    time_of_day="flexible",
                    activity_type="other",
                    title=self._safe_activity_title(insight.text),
                    description=insight.text,
                    estimated_cost=None,
                    location_or_area=request.destination,
                    transport_note="Verify routes, distances, accessibility, and travel times before relying on this sequence.",
                    reservation_note="Verify availability before relying on this recommendation.",
                    source_insight_ids=[insight.id],
                )
            ]
        if food_insights:
            insight = food_insights[(day - len(activity_insights) - 1) % len(food_insights)]
            return [
                TravelActivity(
                    time_of_day="flexible",
                    activity_type="food",
                    title="Food experience exploration",
                    description=insight.text,
                    estimated_cost=None,
                    location_or_area=request.destination,
                    transport_note="Verify routes, distances, accessibility, and travel times.",
                    reservation_note="Verify dietary fit and availability.",
                    source_insight_ids=[insight.id],
                )
            ]
        return [
            TravelActivity(
                time_of_day="flexible",
                activity_type="rest",
                title=f"Flexible independent exploration day {day}",
                description=(
                    f"Use day {day} for rest, independent exploration, or a verified activity added later."
                ),
                estimated_cost=None,
                location_or_area=request.destination,
                transport_note="Verify routes, distances, accessibility, and travel times.",
                reservation_note="Verify availability before relying on this block.",
                source_insight_ids=[],
            )
        ]

    def _safe_activity_title(self, text: str) -> str:
        cleaned = text.split(".")[0].strip()
        if len(cleaned) > 55:
            cleaned = cleaned[:55].rsplit(" ", 1)[0]
        return cleaned or "Flexible independent exploration"

    def _fallback_budget(
        self,
        request: TravelRequest,
        budget_insights: list[ClassifiedHypothesis],
    ) -> tuple[list[BudgetItem], float]:
        weights = self._fallback_weights(request)
        budget = Decimal(str(request.budget)).quantize(Decimal("0.01"))
        unallocated = (budget * weights.pop("unallocated", Decimal("0"))).quantize(
            Decimal("0.01"),
            rounding=ROUND_HALF_UP,
        )
        remaining = budget - unallocated
        items: list[BudgetItem] = []
        allocated = Decimal("0.00")
        categories = list(weights.items())
        for index, (category, weight) in enumerate(categories):
            amount = remaining - allocated if index == len(categories) - 1 else (budget * weight).quantize(
                Decimal("0.01"),
                rounding=ROUND_HALF_UP,
            )
            allocated += amount
            notes = "Fallback estimate; verify before booking."
            if category == "activities" and budget_insights:
                notes = sanitize_hypothesis_text("; ".join(insight.text for insight in budget_insights), request.currency)
            items.append(BudgetItem(category=category, estimated_cost=float(amount), notes=notes))
        return items, float(unallocated)

    def _fallback_weights(self, request: TravelRequest) -> dict[str, Decimal]:
        if request.include_lodging_in_budget and request.include_flights_in_budget:
            return dict(BOTH_LODGING_AND_FLIGHTS_WEIGHTS)
        weights = dict(DEFAULT_FALLBACK_WEIGHTS)
        if not request.include_lodging_in_budget:
            lodging = weights.pop("lodging")
            keys = list(weights.keys())
            total = sum(weights[key] for key in keys)
            for key in keys:
                weights[key] += lodging * (weights[key] / total)
        if request.include_flights_in_budget:
            reduction_pool = sum(weights.values())
            weights = {
                key: value * (Decimal("1.00") - FLIGHT_WEIGHT_WHEN_ADDED) / reduction_pool
                for key, value in weights.items()
            }
            weights["flights"] = FLIGHT_WEIGHT_WHEN_ADDED
        return weights

    def _write_debug(self, result: TravelCompositionResult) -> None:
        if self.debug_output is None:
            return
        payload = {
            **self.debug_data,
            "final_mode": result.mode,
            "error_category": result.error_category,
            "validation_errors": result.validation_errors,
            "initial_validation": {"errors": result.initial_validation_errors},
            "repair_validation": {"errors": result.repair_validation_errors},
            "repair_attempted": result.repair_attempted,
            "repair_succeeded": result.repair_succeeded,
            "structured_output_used": result.structured_output_used,
            "provider_mode": result.provider_mode,
            "budget_categories_normalized": result.budget_categories_normalized,
            "budget_normalized": result.budget_normalized,
            "verification_normalized": result.verification_normalized,
            "final_plan": travel_plan_to_dict(result.plan) if result.plan is not None else None,
        }
        self.debug_output.parent.mkdir(parents=True, exist_ok=True)
        self.debug_output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
