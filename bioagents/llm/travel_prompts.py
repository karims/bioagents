from typing import Any

from bioagents.core.task import Task


def _board_summary(board: Any) -> str:
    hypotheses = board.get_all()
    if not hypotheses:
        return "none"
    return "; ".join(hypothesis.text for hypothesis in hypotheses[:5])


def _skills_line(skills: list[str], descriptions: list[str]) -> str:
    if not skills:
        return "Skills: none\n"
    return "Skills: " + ", ".join(
        f"{skill} ({description})" for skill, description in zip(skills, descriptions)
    ) + "\n"


def _travel_prompt(
    task: Task,
    board: Any,
    skills: list[str],
    descriptions: list[str],
    focus: str,
) -> str:
    return (
        f"Task type: {task.task_type}\n"
        f"Objective: {task.objective or ''}\n"
        f"Travel request:\n{task.data}\n"
        f"Current board: {_board_summary(board)}\n"
        f"{_skills_line(skills, descriptions)}"
        f"{focus} Treat costs as estimates. Do not claim live availability, current opening hours, "
        "or completed reservations unless supplied in the input. Focus on the user's constraints. "
        "Return exactly one concise plain-text recommendation or concern. No markdown, bullets, code, explanation, or quotes."
    )


def build_destination_research_prompt(
    task: Task,
    board: Any,
    skills: list[str],
    descriptions: list[str],
) -> str:
    return _travel_prompt(
        task,
        board,
        skills,
        descriptions,
        "Propose one destination-specific experience, neighborhood, or attraction aligned with the interests, travelers, pace, must-see items, and avoid constraints.",
    )


def build_itinerary_prompt(
    task: Task,
    board: Any,
    skills: list[str],
    descriptions: list[str],
) -> str:
    return _travel_prompt(
        task,
        board,
        skills,
        descriptions,
        "Propose one sequencing or day-planning insight that reduces backtracking and avoids overcrowding.",
    )


def build_budget_prompt(
    task: Task,
    board: Any,
    skills: list[str],
    descriptions: list[str],
) -> str:
    return _travel_prompt(
        task,
        board,
        skills,
        descriptions,
        "Propose one practical budget allocation or cost-control insight that respects whether flights and lodging are included.",
    )


def build_transport_prompt(
    task: Task,
    board: Any,
    skills: list[str],
    descriptions: list[str],
) -> str:
    return _travel_prompt(
        task,
        board,
        skills,
        descriptions,
        "Propose one local transportation or airport-transfer recommendation based on mobility preferences, accessibility, car rental, and traveler count.",
    )


def build_food_prompt(
    task: Task,
    board: Any,
    skills: list[str],
    descriptions: list[str],
) -> str:
    return _travel_prompt(
        task,
        board,
        skills,
        descriptions,
        "Propose one dining area, food experience, meal strategy, or restaurant category that fits preferences and restrictions.",
    )


def build_feasibility_prompt(
    task: Task,
    board: Any,
    skills: list[str],
    descriptions: list[str],
) -> str:
    return _travel_prompt(
        task,
        board,
        skills,
        descriptions,
        "Identify one unrealistic, expensive, geographically inefficient, inaccessible, or constraint-breaking idea and suggest a correction.",
    )
