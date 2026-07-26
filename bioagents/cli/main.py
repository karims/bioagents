import json
from dataclasses import asdict
from pathlib import Path

import typer

from bioagents.core.config import RuntimeConfig
from bioagents.core.runtime import SwarmRuntime
from bioagents.core.task import load_task
from bioagents.llm.provider import get_provider_from_env
from bioagents.workflows.travel.composer import CompositionError
from bioagents.workflows.travel.models import TravelRequest, normalize_csv, travel_plan_to_dict
from bioagents.workflows.travel.workflow import TravelPlannerWorkflow

app = typer.Typer()


@app.command("run")
def run(
    input_file: Path,
    top_k: int | None = typer.Option(default=None, help="Return only the top ranked results."),
    policy: str | None = typer.Option(default=None, help="Select the swarm policy."),
    similarity_threshold: float | None = typer.Option(
        default=None,
        help="Merge near-duplicate final hypotheses at or above this similarity threshold.",
    ),
) -> None:
    task = load_task(input_file)
    mode, provider = get_provider_from_env()
    config = task.config or RuntimeConfig()
    if policy is not None:
        config = RuntimeConfig(
            policy=policy,
            agents=config.agents,
            rules=config.rules,
            max_steps=config.max_steps,
            top_k=config.top_k,
            similarity_threshold=config.similarity_threshold,
        )
    if top_k is not None:
        config = RuntimeConfig(
            policy=config.policy,
            agents=config.agents,
            rules=config.rules,
            max_steps=config.max_steps,
            top_k=top_k,
            similarity_threshold=config.similarity_threshold,
        )
    if similarity_threshold is not None:
        config = RuntimeConfig(
            policy=config.policy,
            agents=config.agents,
            rules=config.rules,
            max_steps=config.max_steps,
            top_k=config.top_k,
            similarity_threshold=similarity_threshold,
        )
    runtime = SwarmRuntime.from_config(config=config, task_type=task.task_type, provider=provider)
    hypotheses = runtime.run_with_telemetry(task, mode=mode, emit=typer.echo)
    typer.echo(json.dumps([asdict(hypothesis) for hypothesis in hypotheses], indent=2))


@app.command("travel-plan")
def travel_plan(
    destination: str = typer.Option(..., help="Trip destination."),
    days: int = typer.Option(..., help="Number of travel days."),
    budget: float = typer.Option(..., help="Total trip budget."),
    currency: str = typer.Option(default="USD", help="Budget currency."),
    origin: str | None = typer.Option(default=None, help="Trip origin."),
    start_date: str | None = typer.Option(default=None, help="Trip start date."),
    travelers: int = typer.Option(default=1, help="Total number of travelers."),
    adults: int | None = typer.Option(default=None, help="Number of adults."),
    children: int = typer.Option(default=0, help="Number of children."),
    interests: str | None = typer.Option(default=None, help="Comma-separated interests."),
    trip_style: str = typer.Option(default="leisure", help="Trip style."),
    pace: str = typer.Option(default="balanced", help="Trip pace."),
    lodging_preference: str = typer.Option(default="hotel", help="Lodging preference."),
    local_transport: str = typer.Option(default="mixed", help="Local transport preference."),
    airport_transfer: str = typer.Option(default="unspecified", help="Airport transfer preference."),
    food_preferences: str | None = typer.Option(default=None, help="Comma-separated food preferences."),
    dietary_restrictions: str | None = typer.Option(default=None, help="Comma-separated dietary restrictions."),
    must_see: str | None = typer.Option(default=None, help="Comma-separated must-see items."),
    avoid: str | None = typer.Option(default=None, help="Comma-separated avoided items."),
    accessibility_needs: str | None = typer.Option(default=None, help="Comma-separated accessibility needs."),
    nightlife: bool = typer.Option(default=False, help="Include nightlife."),
    car_rental: bool = typer.Option(default=False, help="Include car rental."),
    include_flights_in_budget: bool = typer.Option(
        False,
        "--include-flights-in-budget/--exclude-flights-from-budget",
        help="Include flights in budget.",
    ),
    include_lodging_in_budget: bool = typer.Option(
        True,
        "--include-lodging-in-budget/--exclude-lodging-from-budget",
        help="Include lodging in budget.",
    ),
    arrival_time: str | None = typer.Option(default=None, help="Arrival time constraint."),
    departure_time: str | None = typer.Option(default=None, help="Departure time constraint."),
    notes: str | None = typer.Option(default=None, help="Additional notes."),
    policy: str = typer.Option(default="bee", help="Select the swarm policy."),
    max_steps: int = typer.Option(default=3, help="Number of swarm steps."),
    top_k: int = typer.Option(default=8, help="Number of ranked swarm insights to compose from."),
    similarity_threshold: float = typer.Option(default=0.85, help="Similarity threshold for clustering."),
    allow_fallback: bool = typer.Option(
        default=False,
        help="Allow deterministic fallback if provider-backed composition fails.",
    ),
    composer_repair_attempts: int = typer.Option(
        default=1,
        min=0,
        max=1,
        help="Number of composer repair attempts. Supported values: 0 or 1.",
    ),
    composer_debug_output: Path | None = typer.Option(
        default=None,
        help="Write sanitized composer diagnostics to a JSON file.",
    ),
    output: Path | None = typer.Option(default=None, help="Write final TravelPlan JSON to a file."),
) -> None:
    mode, provider = get_provider_from_env()
    request = TravelRequest(
        destination=destination,
        days=days,
        budget=budget,
        currency=currency,
        travelers=travelers,
        adults=adults if adults is not None else travelers - children,
        children=children,
        interests=normalize_csv(interests),
        origin=origin,
        start_date=start_date,
        trip_style=trip_style,
        pace=pace,
        lodging_preference=lodging_preference,
        local_transport=local_transport,
        airport_transfer=airport_transfer,
        food_preferences=normalize_csv(food_preferences),
        dietary_restrictions=normalize_csv(dietary_restrictions),
        must_see=normalize_csv(must_see),
        avoid=normalize_csv(avoid),
        accessibility_needs=normalize_csv(accessibility_needs),
        nightlife=nightlife,
        car_rental=car_rental,
        include_flights_in_budget=include_flights_in_budget,
        include_lodging_in_budget=include_lodging_in_budget,
        arrival_time=arrival_time,
        departure_time=departure_time,
        notes=notes,
    )
    workflow = TravelPlannerWorkflow(
        request=request,
        provider=provider,
        policy=policy,
        max_steps=max_steps,
        top_k=top_k,
        similarity_threshold=similarity_threshold,
        composer_repair_attempts=composer_repair_attempts,
        composer_debug_output=composer_debug_output,
    )
    try:
        plan = workflow.run(mode=mode, emit=typer.echo, allow_fallback=allow_fallback)
    except CompositionError:
        raise typer.Exit(code=1)
    payload = json.dumps(travel_plan_to_dict(plan), indent=2)
    typer.echo(payload)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload + "\n", encoding="utf-8")
        typer.echo(f"wrote={output}")


@app.command(hidden=True)
def _unused() -> None:
    pass


def main() -> None:
    app()


if __name__ == "__main__":
    main()
