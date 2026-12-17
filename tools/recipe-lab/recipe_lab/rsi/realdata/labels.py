"""Map RouterBench task names to the router's real domain classifier labels."""

from __future__ import annotations

import re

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


# Extra keys for response-matrix datasets other than RouterBench (SPROUT,
# LLMRouterBench). Checked only after the RouterBench rules.
_EXTRA_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("computer science", ("humaneval", "livecode", "swe", "code")),
    ("health", ("medqa", "pubmed", "covid", "clinical")),
    ("law", ("cuad",)),
    ("economics", ("finqa", "tatqa")),
    ("math", ("aime", "math")),
)

_KEYWORDS: dict[str, tuple[str, ...]] = {
    "math": (
        "equation",
        "integral",
        "derivative",
        "theorem",
        "polynomial",
        "probability",
        "matrix",
        "calculate the",
        "prime",
        "triangle",
    ),
    "computer science": (
        "algorithm",
        "python",
        "function",
        "database",
        "software",
        "programming",
        "code",
        "network protocol",
        "compiler",
        "data structure",
    ),
    "law": (
        "court",
        "plaintiff",
        "defendant",
        "statute",
        "constitution",
        "legal",
        "contract",
        "liability",
        "jurisdiction",
    ),
    "health": (
        "patient",
        "disease",
        "symptom",
        "treatment",
        "clinical",
        "diagnosis",
        "medication",
        "therapy",
        "nutrition",
    ),
    "biology": (
        "cell",
        "gene",
        "protein",
        "species",
        "organism",
        "dna",
        "evolution",
        "enzyme",
    ),
    "chemistry": (
        "molecule",
        "reaction",
        "compound",
        "chemical",
        "acid",
        "electron",
        "solvent",
        "bond",
    ),
    "physics": (
        "velocity",
        "momentum",
        "quantum",
        "energy",
        "gravity",
        "wavelength",
        "force",
        "magnetic",
    ),
    "engineering": (
        "circuit",
        "voltage",
        "engine",
        "turbine",
        "stress",
        "thermodynamic",
        "signal processing",
        "beam",
    ),
    "economics": (
        "inflation",
        "demand",
        "supply",
        "gdp",
        "monetary",
        "market equilibrium",
        "elasticity",
        "fiscal",
    ),
    "business": (
        "marketing",
        "management",
        "accounting",
        "revenue",
        "company",
        "investment",
        "customer",
        "stakeholder",
    ),
    "psychology": (
        "cognitive",
        "behavior",
        "therapy session",
        "personality",
        "emotion",
        "child development",
        "psychological",
    ),
    "philosophy": (
        "ethics",
        "moral",
        "kant",
        "metaphysics",
        "epistemology",
        "utilitarian",
        "philosophical",
    ),
    "history": (
        "empire",
        "century",
        "war of",
        "revolution",
        "ancient",
        "dynasty",
        "colonial",
        "treaty",
    ),
}


def keyword_domain(text: str) -> str:
    """Cheap bag-of-keywords domain guess for free-text prompts (>=2 hits)."""
    t = text[:1500].lower()
    best, hits = "other", 1
    for label, keys in _KEYWORDS.items():
        n = sum(t.count(k) for k in keys)
        if n > hits:
            best, hits = label, n
    return best


_MMLUPRO_Q = re.compile(r"answer the following ([a-z ]+?) question", re.I)


def domain_of_item(group: str, prompt: str = "") -> str:
    """Domain for one prompt of a response-matrix dataset.

    ``group`` is the dataset/task name. MMLU-Pro prompts carry their category
    ("Answer the following economics question."), which we parse.
    """
    g = group.lower()
    if "mmlu" in g and prompt:
        m = _MMLUPRO_Q.search(prompt[:200])
        if m:
            return domain_of(m.group(1))
    d = domain_of(group)
    if d != "other":
        return d
    for label, keys in _EXTRA_RULES:
        if any(k in g for k in keys):
            return label
    if any(k in g for k in ("openhermes", "mmlu", "gpqa", "hle", "simpleqa")):
        return keyword_domain(prompt)
    return "other"
