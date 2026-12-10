"""Map RouterBench task names to the router's real domain classifier labels."""

from __future__ import annotations

# The 14 labels the router's domain signal accepts (checked by `-validate-config`).
DOMAINS = (
    "math",
    "computer science",
    "law",
    "health",
    "biology",
    "chemistry",
    "physics",
    "engineering",
    "economics",
    "business",
    "psychology",
    "philosophy",
    "history",
    "other",
)

_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("computer science", ("mbpp", "computer", "machine-learning")),
    ("law", ("law", "jurisprudence")),
    ("health", ("medic", "nutrition", "clinical", "aging")),
    ("biology", ("biology", "anatomy", "virology")),
    ("chemistry", ("chemistry",)),
    ("physics", ("physics", "astronomy")),
    ("engineering", ("engineering",)),
    ("economics", ("econom",)),
    (
        "business",
        (
            "accounting",
            "marketing",
            "management",
            "business",
            "audit",
            "public-relations",
        ),
    ),
    ("math", ("math", "grade-school", "algebra", "statistics")),
    ("psychology", ("psychology", "sociology", "sexuality")),
    ("philosophy", ("philosophy", "moral", "logic", "religion", "fallac")),
    (
        "history",
        (
            "history",
            "prehistory",
            "geography",
            "government",
            "politics",
            "foreign",
            "security",
        ),
    ),
)


def domain_of(eval_name: str) -> str:
    n = eval_name.lower()
    for label, keys in _RULES:
        if any(k in n for k in keys):
            return label
    return "other"
