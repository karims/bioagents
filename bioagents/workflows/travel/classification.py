import re
from dataclasses import asdict, dataclass

from bioagents.core.models import Hypothesis


CATEGORY_BY_SOURCE = {
    "destination_researcher_agent": "destination",
    "itinerary_planner_agent": "itinerary",
    "budget_optimizer_agent": "budget",
    "transport_planner_agent": "transport",
    "food_experience_agent": "food",
    "feasibility_evaluator_agent": "feasibility",
}

MONETARY_PATTERN = re.compile(
    r"([$€£¥]\s*\d+(?:[.,]\d+)?(?:\s*[–-]\s*[$€£¥]?\s*\d+(?:[.,]\d+)?)?)|"
    r"(\b\d+(?:[.,]\d+)?\s*(?:USD|EUR|GBP|CAD|JPY)\b)|"
    r"(\b(?:USD|EUR|GBP|CAD|JPY)\s*\d+(?:[.,]\d+)?)",
    re.IGNORECASE,
)
ROUTE_REPLACEMENTS = {
    "minimize travel": "use approximate area grouping",
    "minimizes travel": "uses approximate area grouping",
    "minimizing travel time": "grouping by broad area subject to route verification",
    "optimal route": "approximate sequence subject to route verification",
    "shortest route": "approximate sequence subject to route verification",
    "most efficient route": "approximate sequence subject to route verification",
    "all locations are within walking distance": "walking feasibility requires verification",
    "exact journey duration": "journey duration requires verification",
    "verified proximity": "proximity requires verification",
    "avoids backtracking": "reduces obvious backtracking where route checks support it",
    "closest option": "nearby option requiring verification",
}


@dataclass
class ClassifiedHypothesis:
    id: str
    original_text: str
    composition_text: str
    source_agent: str
    category: str
    rank: int
    confidence: float
    support: int
    opposition: int

    @property
    def text(self) -> str:
        return self.composition_text


def classify_hypotheses(hypotheses: list[Hypothesis], currency: str) -> list[ClassifiedHypothesis]:
    classified: list[ClassifiedHypothesis] = []
    seen: set[str] = set()
    for index, hypothesis in enumerate(hypotheses, start=1):
        composition_text = sanitize_hypothesis_text(hypothesis.text, currency)
        key = re.sub(r"\W+", " ", composition_text).strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        classified.append(
            ClassifiedHypothesis(
                id=f"insight-{len(classified) + 1:03d}",
                original_text=hypothesis.text,
                composition_text=composition_text,
                source_agent=hypothesis.source,
                category=CATEGORY_BY_SOURCE.get(hypothesis.source, "other"),
                rank=index,
                confidence=hypothesis.confidence,
                support=hypothesis.support,
                opposition=hypothesis.opposition,
            )
        )
    return classified


def grouped_hypotheses(classified: list[ClassifiedHypothesis]) -> dict[str, list[dict]]:
    groups = {
        "destination": [],
        "itinerary": [],
        "budget": [],
        "transport": [],
        "food": [],
        "feasibility": [],
        "other": [],
    }
    for hypothesis in classified:
        groups[hypothesis.category].append(asdict(hypothesis))
    return groups


def sanitize_hypothesis_text(text: str, currency: str) -> str:
    sanitized = _replace_price_clauses(text, currency)
    for phrase, replacement in ROUTE_REPLACEMENTS.items():
        sanitized = re.sub(re.escape(phrase), replacement, sanitized, flags=re.IGNORECASE)
    sanitized = re.sub(r"\s+", " ", sanitized).strip()
    return sanitized


def _replace_price_clauses(text: str, currency: str) -> str:
    parts = re.split(r"(?<=[.;])\s+", text)
    cleaned = [_clean_price_part(part, currency) for part in parts]
    return " ".join(part for part in cleaned if part).strip()


def _clean_price_part(part: str, currency: str) -> str:
    if not MONETARY_PATTERN.search(part):
        return part.strip()
    lowered = part.lower()
    replacement = _price_replacement(lowered)
    price_clause = re.compile(
        r"[^.;,]*(?:"
        r"costs?|price|fee|fees|admission|entry|ticket|fare|meal|meals|budget"
        r")[^.;,]*(?:[$€£¥]|\b(?:USD|EUR|GBP|CAD|JPY)\b|\b"
        + re.escape(currency)
        + r"\b)[^.;]*[.;]?",
        re.IGNORECASE,
    )
    stripped = price_clause.sub(replacement, part).strip()
    stripped = MONETARY_PATTERN.sub("pricing estimate", stripped).strip()
    stripped = re.sub(r"\s+", " ", stripped)
    return stripped or replacement


def _price_replacement(lowered: str) -> str:
    if any(term in lowered for term in ("meal", "restaurant", "dining", "food")):
        return "Meal pricing should be estimated separately in the requested currency."
    if any(term in lowered for term in ("admission", "entry", "ticket", "museum")):
        return "Admission price should be estimated separately in the requested currency."
    if any(term in lowered for term in ("fare", "taxi", "transport", "transfer", "transit")):
        return "Transport pricing should be estimated separately in the requested currency."
    return "Pricing should be estimated separately in the requested currency."
