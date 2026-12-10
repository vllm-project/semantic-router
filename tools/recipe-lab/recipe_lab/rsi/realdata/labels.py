"""Map RouterBench task names to router-style domain labels."""

from __future__ import annotations

DOMAINS = (
    "math",
    "code",
    "law",
    "health",
    "humanities",
    "business",
    "science",
    "chinese",
    "commonsense",
    "writing",
)

_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("chinese", ("chinese", "chu_ci", "shi_jing", "tang_poet", "song_ci")),
    ("code", ("mbpp", "computer", "machine-learning")),
    ("math", ("math", "grade-school", "algebra", "statistics", "econometrics")),
    ("law", ("law", "jurisprudence")),
    (
        "health",
        (
            "medic",
            "biology",
            "nutrition",
            "anatomy",
            "virology",
            "clinical",
            "genetics",
            "aging",
            "sexuality",
        ),
    ),
    (
        "business",
        (
            "econom",
            "accounting",
            "marketing",
            "management",
            "business",
            "audit",
            "public-relations",
        ),
    ),
    ("science", ("physics", "chemistry", "astronomy", "engineering")),
    (
        "humanities",
        (
            "psychology",
            "sociology",
            "philosophy",
            "moral",
            "history",
            "religion",
            "geography",
            "government",
            "politics",
            "prehistory",
            "logic",
            "foreign",
            "security",
            "global-facts",
            "fallac",
        ),
    ),
    ("commonsense", ("hellaswag", "arc-", "winogrande", "miscellaneous")),
)


def domain_of(eval_name: str) -> str:
    n = eval_name.lower()
    for label, keys in _RULES:
        if any(k in n for k in keys):
            return label
    return "writing"
