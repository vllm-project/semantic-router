"""Pydantic models for vLLM Semantic Router configuration."""

import json
import math
import os
import re
from datetime import date, datetime
from enum import Enum
from typing import Annotated, Any, Dict, List, Literal, Optional

from .api_registry import (
    API_NAMES,
    DEFAULT_LISTENER_APIS,
    LISTENER_SCHEMAS,
    SCHEMAS,
    canonical_api,
    upstream_schema,
)
from .api_registry import SETTINGS as API_SETTINGS
from .models_systemone import SystemOneRule
from .models_native import CalibrationArtifact
from .models_predicates import NumericPredicate
from .models_application import (
    ComplexityRule,
    Domain,
    FactCheck,
    HallucinationRule,
    JailbreakRule,
    ModalityRule,
    PIIRule,
    RefusalRule,
    SafetyRule,
    TurnRelationRule,
    UserFeedback,
)

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictBool,
    StrictStr,
    field_validator,
    model_serializer,
    model_validator,
)

from .algorithms import AlgorithmConfig, ModelRef
from .config_contract import UnknownPolicy
from .config_schema import definition_enum, routing_surface_catalog, surface_types
from .context_bands import (
    normalize_token_count,
    references_environment,
    validate_context_band,
)
from .durations import parse_duration
from .runtime_env_names import valid_entrypoint_key_env_name

RoutingStrategy = Literal["priority", "confidence"]
DEFAULT_RECIPE_NAME = "default"
MAX_DECISION_ANNOTATIONS = 32
MAX_DECISION_ANNOTATION_BYTES = 4096
# Condition types whose conditions may name one of the rule's options.
LABELED_CONDITION_TYPES = frozenset(
    surface["type"]
    for surface in routing_surface_catalog()["signals"]
    if surface.get("reference_qualifier") == "label"
)


class ListenerTLS(BaseModel):
    """A listener's server certificate for one-way TLS."""

    model_config = ConfigDict(extra="forbid")

    cert_file: str = Field(
        description="PEM certificate chain; a relative path is relative to "
        "the config file's directory."
    )
    key_file: str = Field(description="PEM private key of the certificate.")


class ListenerIdentity(BaseModel):
    """The identity sources a listener trusts."""

    model_config = ConfigDict(extra="forbid")

    trust_headers: bool = Field(
        default=False,
        description="Keep the client identity headers (x-authz-* and the "
        "global.services.authz.identity names) that an authenticating proxy "
        "in front of this listener sets. Off, the listener drops them: the "
        "Router in standalone mode, the generated Envoy listener with "
        "--gateway extproc.",
    )
    trusted_peers: Optional[List[str]] = Field(
        default=None,
        description="CIDRs whose connections may carry trusted identity "
        "headers; the TCP peer is checked, never X-Forwarded-For. Standalone "
        "mode checks it; --gateway extproc rejects it.",
    )


class VSRRule(BaseModel):
    """One rule of the bound recipe an app enforces: a keyword or systemone rule, required or advisory."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["keyword", "systemone"] = Field(
        description="The signal type of the rule."
    )
    name: str = Field(min_length=1, description="The rule's name in the recipe.")
    enforce: Optional[Literal["required", "advisory"]] = Field(
        default=None,
        description="required: a command waits for the person and an output is withheld when the rule "
        "cannot be checked. advisory (the default): the rule then goes unchecked.",
    )


class VSRRules(BaseModel):
    """Rules of one recipe that guard and redact enforce besides their own checks. The plugins learn
    each rule's name and description; the Router evaluates it."""

    model_config = ConfigDict(extra="forbid")

    recipe: str = Field(
        min_length=1,
        description="The recipe whose rules these are; an entrypoint must reach it.",
    )
    guard: Optional[List[VSRRule]] = Field(
        default=None,
        description="Rules that say whether a shell command is held.",
    )
    redact: Optional[List[VSRRule]] = Field(
        default=None,
        description="Rules whose matches are hidden in a tool's output.",
    )


class VSRProfile(BaseModel):
    """What the vSR agent plugins pointed at a listener do: each application on or off and the router's goal.
    A field left out keeps the plugin's own option."""

    model_config = ConfigDict(extra="forbid")

    router: Optional[bool] = Field(
        default=None, description="Pick the model and effort of subagents."
    )
    router_turns: Optional[bool] = Field(
        default=None,
        description="Also pick the model and effort of the person's own turns.",
    )
    router_goal: Optional[Literal["quality", "balanced", "save"]] = Field(
        default=None,
        description="How far the router may go down: quality never below the session's model, balanced "
        "when the decision is sure, save whenever it answers clearly enough.",
    )
    escalate: Optional[bool] = Field(
        default=None,
        description="Raise the next turn's model or effort after a pushback.",
    )
    redact: Optional[bool] = Field(
        default=None,
        description="Hide personal data in what a tool returns before the agent reads it.",
    )
    shield: Optional[bool] = Field(
        default=None,
        description="Mark text in a tool's output that gives the agent orders.",
    )
    guard: Optional[bool] = Field(
        default=None,
        description="Hold a destructive command for the person to approve.",
    )
    check: Optional[bool] = Field(
        default=None, description="Compare the agent's answer with what it read."
    )
    rules: Optional[VSRRules] = Field(
        default=None,
        description="Recipe rules guard and redact enforce besides their own checks.",
    )


class UnservedModels(BaseModel):
    """What an LLM API does with a request whose model it does not accept or the Router does not serve:
    refuse it (reject, the default) or route it as if it named route_to."""

    model_config = ConfigDict(extra="forbid")

    policy: Optional[Literal["reject", "route"]] = Field(
        default=None,
        description="reject (the default) answers 403 model_not_allowed or 404 "
        "model_not_found; route sends the request to route_to and keeps the "
        "name the client gave in the Replay record and the trace.",
    )
    route_to: Optional[str] = Field(
        default=None,
        description="With policy route: one of the API's models, an "
        "entrypoint of the API, that such a request is routed as.",
    )

    @model_validator(mode="after")
    def route_names_its_target(self):
        if self.policy == "route" and not self.route_to:
            raise ValueError("unserved_models.route_to is required with policy route")
        if self.policy != "route" and self.route_to:
            raise ValueError("unserved_models.route_to goes with policy route only")
        return self


class ListenerAPI(BaseModel):
    """One API a listener serves: its schema (only for a versioned API, systemone), the models it accepts
    (omitted: every model of its kind) and the API's own settings."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    schema_: Optional[str] = Field(
        default=None,
        alias="schema",
        description="The version of a versioned API the listener speaks: for "
        "systemone, vllm-sr/5.0 (the default) or vllm-sr/4.0, which also "
        "accepts the earlier contract's request forms.",
    )
    prefix: Optional[str] = Field(
        default=None,
        pattern=r"^((/[A-Za-z0-9._~-]+)+)?$",
        description="A path root this API is also served under, as a gateway "
        "registers a provider's endpoints (/anthropic serves "
        "/anthropic/v1/messages as /v1/messages). The upstream request never "
        "carries it. Omitted or empty, as the Router reads it, the API is "
        "served at its own paths only.",
    )
    models: Optional[List[str]] = Field(
        default=None,
        description="The only request models this API accepts, by exact "
        "'model' value; others are rejected with HTTP 403 model_not_allowed, "
        "or 404 model_not_found when the Router serves them on no listener. "
        "Omitted, every model of the API's kind.",
    )
    max_deadline_ms: Optional[int] = Field(
        default=None,
        gt=0,
        description="systemone: the longest this listener waits for a model it "
        "calls directly, however long a request's options.deadline_ms asks "
        "for. Omitted, 600000 (10 minutes).",
    )
    vsr: Optional[VSRProfile] = Field(
        default=None,
        description="systemone: what the vSR agent plugins pointed at this "
        "listener turn on. The listing (GET /v1/systemone/models) hands it to "
        "them, and each field set here wins over the plugin's own option.",
    )
    unserved_models: Optional[UnservedModels] = Field(
        default=None,
        description="chat_completions, responses, messages: route a request "
        "whose model this API does not accept, or the Router does not serve, "
        "to one of its models instead of refusing it.",
    )

    @model_validator(mode="after")
    def route_to_is_accepted(self):
        unserved = self.unserved_models
        if (
            unserved is not None
            and unserved.route_to
            and self.models is not None
            and unserved.route_to not in self.models
        ):
            raise ValueError(
                f"unserved_models.route_to {unserved.route_to!r} is not one of the API's models"
            )
        return self

    @field_validator("models")
    @classmethod
    def exact_model_names(cls, names):
        if names is None:
            return names
        if not names:
            raise ValueError(
                "models lists no model; omit it to accept every model of the API"
            )
        if any(not name or name != name.strip() for name in names):
            raise ValueError("models requires exact non-empty model names")
        if len(set(names)) != len(names):
            raise ValueError("models must not contain duplicate names")
        return names


# Listener fields apis replaced, and what replaces them.
REMOVED_LISTENER_FIELDS = {
    "models": "apis: {chat_completions: {models: [...]}, responses: {models: [...]}, messages: {models: [...]}, images: {models: [...]}}",
    "systemone": "apis: {systemone: {schema: vllm-sr/4.0, models: [...], max_deadline_ms: ...}} next to the LLM APIs it serves",
}


class Listener(BaseModel):
    """Network listener configuration."""

    name: str
    address: str = "0.0.0.0"
    port: int
    timeout: Optional[str] = "300s"
    api_keys: Optional[List[str]] = Field(
        default=None,
        description="Client keys required to call this listener. "
        "If set, requests must send one of these values as "
        "'Authorization: Bearer <key>' or, for Azure OpenAI clients, "
        "'api-key: <key>'; other requests are rejected with HTTP 401. "
        "A '${NAME}' entry reads the key from that environment variable.",
    )
    api_key_files: Optional[List[str]] = Field(
        default=None,
        description="Absolute paths of owner-only files that each hold one more "
        "client key; the Router reads them at every load. Standalone mode reads "
        "them; --gateway extproc rejects them.",
    )
    apis: Optional[Dict[str, ListenerAPI]] = Field(
        default=None,
        description="The APIs this listener serves, by API name: "
        "chat_completions, responses, messages, images, image_edits, speech and "
        "systemone (openai and anthropic are aliases of chat_completions and "
        "messages). Other API paths answer 404. Omitted, the listener serves "
        "chat_completions, responses, messages, images, image_edits and speech, and "
        "not systemone. A model "
        "allow-list is enforced in standalone mode; --gateway extproc rejects it. "
        "Standalone mode serves systemone; --gateway extproc rejects it.",
    )
    tls: Optional[ListenerTLS] = Field(
        default=None,
        description="Serve this listener over TLS. Standalone mode serves it; "
        "--gateway extproc does not.",
    )
    identity: Optional[ListenerIdentity] = Field(
        default=None,
        description="The identity sources this listener trusts; by default none.",
    )

    @model_validator(mode="before")
    @classmethod
    def reject_removed_fields(cls, data):
        if isinstance(data, dict):
            for field, becomes in REMOVED_LISTENER_FIELDS.items():
                if field in data:
                    raise ValueError(
                        f"{field} is removed; run `vllm-sr config migrate` ({becomes})"
                    )
        return data

    @field_validator("api_key_files")
    @classmethod
    def absolute_key_files(cls, paths: Optional[List[str]]) -> Optional[List[str]]:
        if any(not os.path.isabs(path) for path in paths or []):
            raise ValueError("api_key_files must name absolute paths")
        return paths

    @field_validator("apis")
    @classmethod
    def resolve_apis(cls, apis):
        """Each API by its name, an alias read as its API; one API named twice, or an entry the API does not
        take, is refused."""
        if apis is None:
            return apis
        if not apis:
            raise ValueError(
                "apis names no API; name the APIs the listener serves, or omit apis to serve "
                "chat_completions, responses, messages, images, image_edits and speech"
            )
        resolved: dict[str, ListenerAPI] = {}
        named: dict[str, str] = {}
        for key in sorted(apis):
            name = canonical_api(key)
            if name in named:
                first, second = named[name], key
                if first == name:
                    first, second = second, first
                raise ValueError(
                    f"{first} and {second} name the same API, {name}; keep one ({first} is an alias of {name})"
                )
            entry = apis[key]
            if entry.schema_ is not None:
                schemas = LISTENER_SCHEMAS.get(name)
                if schemas is None:
                    raise ValueError(
                        f"apis.{key}.schema: api {name} has one schema, {SCHEMAS[name][0]}, so a listener names none"
                    )
                if entry.schema_ not in schemas:
                    raise ValueError(
                        f"apis.{key}.schema: a listener serves api {name} in {' or '.join(schemas)}, not {entry.schema_!r}"
                    )
            for setting in ("max_deadline_ms", "vsr", "unserved_models"):
                if getattr(
                    entry, setting
                ) is not None and setting not in API_SETTINGS.get(name, ()):
                    raise ValueError(
                        f"apis.{key}.{setting}: the {name} API takes no {setting} setting"
                    )
            named[name] = key
            resolved[name] = entry
        return resolved

    def served_apis(self) -> tuple[str, ...]:
        """The APIs the listener serves, by name."""
        if self.apis is None:
            return DEFAULT_LISTENER_APIS
        return tuple(name for name in API_NAMES if name in self.apis)

    def systemone_models(self) -> Optional[List[str]]:
        """The models the listener's systemone API names; None when it serves systemone for every model, or
        serves no systemone."""
        entry = (self.apis or {}).get("systemone")
        return None if entry is None else entry.models


class KeywordInput(BaseModel):
    """What a keyword rule reads besides the current user turn."""

    model_config = ConfigDict(extra="forbid")

    # Also match each textual tool result in the request on its own.
    tool_results: bool = False
    # False leaves the current user turn out, as a pii rule's input does.
    request: bool | None = None


class KeywordSignal(BaseModel):
    """Keyword-based signal configuration."""

    name: str
    description: Optional[str] = None
    operator: str
    keywords: List[str]
    case_sensitive: bool = False
    # Also match prior user messages; False keeps current-turn-only matching.
    include_history: bool = False
    input: Optional[KeywordInput] = None
    # What a rule that reads the tool results reports when one of them is
    # not text: best_effort (the default) decides on the text read.
    on_unscanned: Optional[Literal["best_effort", "match", "no_match"]] = None
    # At most one: an OR rule matches on how often its keywords occur, as a
    # count or as occurrences per 1,000 characters.
    count: Optional[NumericPredicate] = None
    density: Optional[NumericPredicate] = None

    @model_validator(mode="after")
    def validate_measure(self):
        if self.count is not None and self.density is not None:
            raise ValueError("set count or density, not both")
        measure = "count" if self.count is not None else "density"
        if (self.count or self.density) and self.operator != "OR":
            raise ValueError(
                f"{measure} counts the keywords an OR rule finds; "
                f"operator {self.operator!r} matches on which keywords occur"
            )
        return self

    @model_validator(mode="after")
    def validate_input(self):
        reads_request = self.input is None or self.input.request is not False
        tool_results = self.input is not None and self.input.tool_results
        if not reads_request and not tool_results and not self.include_history:
            raise ValueError(
                "input.request: false leaves the current user turn out, so the "
                "rule reads input.tool_results or include_history"
            )
        if self.on_unscanned is not None and not tool_results:
            raise ValueError(
                "on_unscanned decides a tool result the Router cannot read as "
                "text, so the rule reads input.tool_results"
            )
        if tool_results and (self.count is not None or self.density is not None):
            raise ValueError(
                "input.tool_results matches on which keywords occur in a tool "
                "result; count and density count one text"
            )
        return self


class ProjectionPartition(BaseModel):
    """Partition metadata coordinating mutually exclusive routing signals."""

    name: str
    semantics: str
    members: List[str]
    temperature: Optional[float] = Field(default=None, gt=0)
    default: str


class ProjectionScoreInput(BaseModel):
    """One weighted signal contribution to a derived projection score.

    Supported value_source modes:
      - "binary" (default): contributes match/miss fixed values.
      - "confidence": contributes the signal confidence when matched.
      - "raw": contributes the raw numeric value from SignalValues.
      - "score": contributes the score of the projection score it names.
    """

    type: str
    name: Optional[str] = None
    weight: float
    value_source: Optional[Literal["binary", "confidence", "raw", "score"]] = None
    match: Optional[float] = None
    miss: Optional[float] = None


class ProjectionScore(BaseModel):
    """Weighted derived score over existing routing signals."""

    name: str
    method: str
    inputs: List[ProjectionScoreInput]


class ProjectionMappingCalibration(BaseModel):
    """Confidence calibration for a projection mapping output band."""

    method: str
    slope: Optional[float] = None


class ProjectionMappingOutput(BaseModel):
    """One named threshold band emitted by a projection mapping."""

    name: str
    lt: Optional[float] = None
    lte: Optional[float] = None
    gt: Optional[float] = None
    gte: Optional[float] = None


class ProjectionMapping(BaseModel):
    """Maps a derived score into named routing outputs."""

    name: str
    source: str
    method: str
    calibration: Optional[ProjectionMappingCalibration] = None
    outputs: List[ProjectionMappingOutput]


class Projections(BaseModel):
    """Derived routing surfaces that sit alongside base signals."""

    partitions: Optional[List[ProjectionPartition]] = []
    scores: Optional[List[ProjectionScore]] = []
    mappings: Optional[List[ProjectionMapping]] = []


class Language(BaseModel):
    """Language detection signal configuration."""

    name: str
    description: str


class ContextRule(BaseModel):
    """Context-based (token count) signal configuration.

    A rule is an inclusive band: min_tokens <= token_count <= max_tokens.
    Both limits accept "1K" and "1.5M" suffixes. At least one limit must be
    set. Omitting min_tokens means 0; omitting max_tokens makes the band
    open-ended so every count at or above min_tokens matches. Equal limits
    are an exact-match band.
    """

    name: str
    min_tokens: Optional[str] = None
    max_tokens: Optional[str] = None
    description: Optional[str] = None

    @field_validator("min_tokens", "max_tokens", mode="before")
    @classmethod
    def coerce_token_count(cls, value, info):
        return normalize_token_count(value, info.field_name)

    @model_validator(mode="after")
    def validate_band(self):
        validate_context_band(self.min_tokens, self.max_tokens)
        return self


class ConversationSource(BaseModel):
    """Source selector for conversation-shape signals."""

    model_config = ConfigDict(extra="forbid")

    type: str
    role: Optional[str] = None


class ConversationFeature(BaseModel):
    """Typed conversation-shape feature extractor."""

    model_config = ConfigDict(extra="forbid")

    type: str
    source: ConversationSource


class ConversationRule(BaseModel):
    """Conversation-shape routing signal configuration."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: Optional[str] = None
    feature: ConversationFeature
    predicate: Optional[NumericPredicate] = None


class Subject(BaseModel):
    """RBAC subject (user or group) for role binding."""

    kind: str  # "User" or "Group"
    name: str


class RoleBindingRule(BaseModel):
    """RBAC role binding signal configuration.

    Maps subjects (users/groups) to a named role following the Kubernetes RBAC pattern.
    The role name is emitted as a signal of type "authz" in the decision engine.
    User identity is read from x-authz-user-id and x-authz-user-groups headers.
    """

    name: str
    role: str
    subjects: List[Subject]
    description: Optional[str] = None


class MetadataPredicate(BaseModel):
    """Comparator for untrusted request metadata."""

    model_config = ConfigDict(extra="forbid")

    equals: Optional[str] = None
    in_: Optional[List[str]] = Field(default=None, alias="in")
    exists: Optional[bool] = None

    @model_validator(mode="after")
    def validate_comparator(self):
        configured = sum(
            (
                self.equals is not None,
                bool(self.in_),
                self.exists is not None,
            )
        )
        if configured != 1:
            raise ValueError("exactly one of equals, in, or exists is required")
        return self


class MetadataRule(BaseModel):
    """Matches caller-provided request metadata without granting authorization."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: Optional[str] = None
    key: str
    predicate: MetadataPredicate

    @model_validator(mode="after")
    def validate_canonical_names(self):
        if not self.name.strip() or self.name != self.name.strip():
            raise ValueError("metadata signal name must be nonempty and trimmed")
        if not self.key.strip() or self.key != self.key.strip():
            raise ValueError("metadata key must be nonempty and trimmed")
        return self


class InputModalityRule(BaseModel):
    """Deterministic structural input-modality presence signal."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: Optional[str] = None
    modality: Literal["text", "image", "audio", "video", "file"]

    @model_validator(mode="after")
    def validate_canonical_names(self):
        if not self.name.strip() or self.name != self.name.strip():
            raise ValueError("input_modality signal name must be nonempty and trimmed")
        return self


AGENT_HARNESSES = definition_enum("AgentRule", "harness")


class AgentRule(BaseModel):
    """Matches the agent a request belongs to, from its harness's headers."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: Optional[str] = None
    role: Optional[Literal["main", "subagent"]] = None
    harness: Optional[str] = None
    types: Optional[List[str]] = None
    request_classes: Optional[
        List[Literal["main", "subagent", "workflow", "compaction", "auxiliary"]]
    ] = None

    @model_validator(mode="after")
    def validate_contract(self):
        if not self.name.strip() or self.name != self.name.strip():
            raise ValueError("agent signal name must be nonempty and trimmed")
        if not (self.role or self.harness or self.types or self.request_classes):
            raise ValueError(
                "set at least one of role, harness, types or request_classes"
            )
        if self.harness is not None and self.harness not in AGENT_HARNESSES:
            raise ValueError(
                f"harness must be one of {', '.join(AGENT_HARNESSES)},"
                f" got {self.harness!r}"
            )
        if self.request_classes and self.harness == "cursor":
            raise ValueError(
                f"{self.harness} calls carry no request class, so"
                f" request_classes cannot go with harness {self.harness}"
            )
        if self.role == "main" and self.types:
            raise ValueError(
                "types name a subagent's type, so role must be subagent or unset"
            )
        if any(not item or item != item.strip() for item in self.types or []):
            raise ValueError("agent types must be nonempty and trimmed")
        return self


class Signals(BaseModel):
    """All signal configurations."""

    keywords: Optional[List[KeywordSignal]] = []
    domains: Optional[List[Domain]] = []
    fact_check: Optional[List[FactCheck]] = []
    user_feedbacks: Optional[List[UserFeedback]] = []
    language: Optional[List[Language]] = []
    context: Optional[List[ContextRule]] = []
    complexity: Optional[List[ComplexityRule]] = []
    modality: Optional[List[ModalityRule]] = []
    role_bindings: Optional[List[RoleBindingRule]] = []
    jailbreak: Optional[List[JailbreakRule]] = []
    safety: list[SafetyRule] = Field(default_factory=list)
    hallucination: Optional[List[HallucinationRule]] = []
    refusal: Optional[List[RefusalRule]] = []
    turn_relation: Optional[List[TurnRelationRule]] = []
    pii: Optional[List[PIIRule]] = []
    conversation: Optional[List[ConversationRule]] = []
    metadata: Optional[List[MetadataRule]] = []
    input_modality: Optional[List[InputModalityRule]] = []
    agent: Optional[List[AgentRule]] = []
    systemone: Optional[List[SystemOneRule]] = []

    @model_validator(mode="after")
    def validate_rule_names(self):
        for family in type(self).model_fields:
            seen: set[str] = set()
            for signal in getattr(self, family) or []:
                name = (
                    signal.name.lower()
                    if family in {"metadata", "input_modality", "agent"}
                    else signal.name
                )
                if name in seen:
                    raise ValueError(
                        f"{family} signal names must be unique within a recipe"
                    )
                seen.add(name)
        return self


class Condition(BaseModel):
    """Routing condition node (leaf or composite boolean expression)."""

    model_config = ConfigDict(extra="forbid")

    type: Optional[str] = None
    name: Optional[str] = None
    label: Optional[str] = None
    predicate: Optional[NumericPredicate] = None
    on_error: Optional[Literal["no_match", "match"]] = None
    on_unknown: Optional[UnknownPolicy] = None
    operator: Optional[str] = None
    conditions: Optional[List["Condition"]] = None

    @model_validator(mode="after")
    def validate_node_shape(self):
        has_leaf_fields = any(
            (
                self.type is not None,
                self.name is not None,
                self.label is not None,
                self.predicate is not None,
                self.on_error is not None,
            )
        )
        has_operator = self.operator is not None

        if has_leaf_fields and has_operator:
            raise ValueError(
                "condition node must be either leaf (type/name) or composite (operator/conditions), not both"
            )

        if has_operator:
            return self._validate_composite_node()
        return self._validate_leaf_node()

    def _validate_composite_node(self):
        if not self.conditions:
            raise ValueError("composite condition node requires non-empty conditions")
        op = self.operator.strip().upper()
        if op not in {"AND", "OR", "NOT"}:
            raise ValueError("operator must be one of: AND, OR, NOT")
        if op == "NOT" and len(self.conditions) != 1:
            raise ValueError("NOT operator must have exactly one child condition")
        if self.on_unknown is not None:
            raise ValueError("on_unknown is only valid on the root rules node")
        return self

    def _validate_leaf_node(self):
        if self.type is None or self.name is None:
            raise ValueError("leaf condition node requires both type and name")
        if self.conditions:
            raise ValueError("leaf condition node cannot define child conditions")
        if self.label is not None and self.type not in LABELED_CONDITION_TYPES:
            raise ValueError(
                "label is only valid for systemone and application signal conditions"
            )
        if self.on_error is not None and self.type != "systemone":
            raise ValueError("on_error is only valid for systemone conditions")
        if self.on_unknown is not None:
            raise ValueError("on_unknown is only valid on the root rules node")
        return self


class Rules(BaseModel):
    """Routing rules.

    Accepts three formats:
    1. Composite: {operator: "AND", conditions: [...]}
    2. Match-all: {operator: "AND"} or {} (no WHEN clause)
    3. Leaf node: {type: "keyword", name: "x"} (single signal ref)

    Formats 2 and 3 are auto-normalised to composite form.
    """

    model_config = ConfigDict(extra="forbid")

    operator: str = "AND"
    conditions: List[Condition] = Field(default_factory=list)
    on_unknown: Optional[UnknownPolicy] = None
    on_error: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def normalise_leaf_or_empty(cls, data):
        """Wrap a bare leaf node into AND([leaf]) and fill missing fields."""
        if not isinstance(data, dict):
            return data
        # Leaf node: has type/name but no operator → wrap in AND
        if "type" in data and "operator" not in data:
            leaf = {key: value for key, value in data.items() if key != "on_unknown"}
            leaf.setdefault("name", "")
            rules = {"operator": "AND", "conditions": [leaf]}
            if "on_unknown" in data:
                rules["on_unknown"] = data["on_unknown"]
            return rules
        return data

    @model_validator(mode="after")
    def validate_on_unknown_conflict(self):
        if self.on_unknown is not None and (
            self.on_error or _any_condition_sets_on_error(self.conditions)
        ):
            raise ValueError(
                "condition on_error has no effect when rules.on_unknown is set; "
                "remove one of them"
            )
        if self.on_error:
            raise ValueError("on_error only applies to leaf conditions")
        return self


def _any_condition_sets_on_error(conditions: Optional[List["Condition"]]) -> bool:
    for condition in conditions or []:
        if condition.on_error is not None:
            return True
        if _any_condition_sets_on_error(condition.conditions):
            return True
    return False


PluginType = Enum(
    "PluginType",
    {plugin_type.upper(): plugin_type for plugin_type in surface_types("plugins")},
    type=str,
)


class ResponseCacheSemanticConfig(BaseModel):
    """The semantic tier: its match block finds the cached requests a request
    may reuse.

    Mirrors the Go-side `config.ResponseCacheSemanticConfig`; the Go side is
    authoritative for the match block.
    """

    model_config = ConfigDict(extra="forbid")

    match: Optional[Dict[str, Any]] = None


class ResponseCacheRequestControlsConfig(BaseModel):
    enabled: bool = False
    header: Optional[str] = None
    allowed: List[Literal["no-cache", "no-store", "bypass", "max-age", "ttl"]] = Field(
        default_factory=list
    )
    max_ttl_seconds: Optional[int] = Field(default=None, ge=0)


class ResponseCachePersonalizedConfig(BaseModel):
    mode: Literal["disabled", "exact"] = "disabled"


class ResponseCacheRevisionConfig(BaseModel):
    cache_epoch: Optional[str] = None
    model_revision: Optional[str] = None
    prompt_revision: Optional[str] = None
    policy_revision: Optional[str] = None


class ResponseCachePluginConfig(BaseModel):
    """Configuration for response_cache plugin."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool
    mode: Literal["semantic", "exact", "exact_then_semantic"] = "semantic"
    scope: Literal["user", "team", "tenant", "global"] = "user"
    ttl_seconds: Optional[int] = Field(
        default=None, ge=0, description="TTL in seconds (must be >= 0, default: None)"
    )
    semantic: Optional[ResponseCacheSemanticConfig] = None
    request_controls: Optional[ResponseCacheRequestControlsConfig] = None
    personalized: Optional[ResponseCachePersonalizedConfig] = None
    revision: Optional[ResponseCacheRevisionConfig] = None


def _environment_reference(value: str) -> str:
    if not references_environment(value):
        raise ValueError("must reference the environment")
    return value


# The Router expands a reference before it decodes a number-or-auto field, so a
# reference can stand for "auto" or a count there.
EnvironmentReference = Annotated[str, AfterValidator(_environment_reference)]
CompressionTokenLimit = Literal["auto"] | int | EnvironmentReference


class ContextBudgetConfig(BaseModel):
    """The request the context plugin's compress block produces: max_tokens
    starts compression and is its target; auto is the model's window less
    the reserved output."""

    model_config = ConfigDict(extra="forbid")

    max_tokens: Optional[CompressionTokenLimit] = None
    reserve_output_tokens: Optional[CompressionTokenLimit] = None

    @model_validator(mode="after")
    def validate_budget(self):
        if isinstance(self.max_tokens, int) and self.max_tokens < 1:
            raise ValueError("budget.max_tokens must be at least 1, or auto")
        if (
            isinstance(self.reserve_output_tokens, int)
            and self.reserve_output_tokens < 0
        ):
            raise ValueError("budget.reserve_output_tokens cannot be negative")
        return self


class ContextCompressionTargetConfig(BaseModel):
    mode: Literal["preserve", "extractive", "recoverable"] = "preserve"
    min_tokens: Optional[int] = Field(default=None, ge=0)
    target_tokens: Optional[int] = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_target_budget(self):
        if (
            self.min_tokens
            and self.target_tokens
            and self.target_tokens >= self.min_tokens
        ):
            raise ValueError("target_tokens must be less than min_tokens")
        return self


class ContextCompressionCurrentUserConfig(BaseModel):
    mode: Literal["preserve", "truncate"] = "preserve"


class ContextCompressionTargetsConfig(BaseModel):
    current_user: ContextCompressionCurrentUserConfig = Field(
        default_factory=ContextCompressionCurrentUserConfig
    )
    tool_outputs: ContextCompressionTargetConfig = Field(
        default_factory=lambda: ContextCompressionTargetConfig(
            mode="extractive", min_tokens=2000, target_tokens=1000
        )
    )
    history: ContextCompressionTargetConfig = Field(
        default_factory=ContextCompressionTargetConfig
    )
    rag: ContextCompressionTargetConfig = Field(
        default_factory=ContextCompressionTargetConfig
    )
    memory: ContextCompressionTargetConfig = Field(
        default_factory=ContextCompressionTargetConfig
    )


class ContextCompressionRecoveryConfig(BaseModel):
    enabled: bool = False
    store: Optional[Literal["redis", "valkey", "response_cache"]] = None
    ttl_seconds: int = Field(default=900, ge=0)
    max_bytes_per_request: int = Field(default=10 * 1024 * 1024, ge=0)
    max_total_bytes: int = Field(default=256 * 1024 * 1024, ge=0)
    max_retrievals: int = Field(default=8, ge=0)

    @model_validator(mode="after")
    def validate_store(self):
        if self.enabled and self.store is None:
            raise ValueError("recovery.store is required when recovery is enabled")
        return self


class ContextCompressionRequestControlsConfig(BaseModel):
    enabled: bool = False
    header: Optional[str] = None
    allowed: List[Literal["bypass", "target"]] = Field(default_factory=list)
    max_target_tokens: int = Field(default=16000, ge=0)


class ContextSignalsCompressConfig(BaseModel):
    """compress.signals: the text the routing signals read, compressed before
    they run to the sentences its profile scores highest."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    profile: Optional[str] = None
    max_tokens: int = 0
    min_length: Optional[int] = Field(default=None, ge=0)
    skip_signals: Optional[List[str]] = None
    textrank_weight: Optional[float] = None
    position_weight: Optional[float] = None
    tfidf_weight: Optional[float] = None
    novelty_weight: Optional[float] = None
    position_depth: Optional[float] = None
    preserve_first_n: Optional[int] = None
    preserve_last_n: Optional[int] = None


class ContextCompressConfig(BaseModel):
    """The context plugin's compress block: the request's own segments,
    judged by its match block (relevance by default), shrink within the
    budget; signals compresses the text the routing signals read."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["auto", "always"] = "auto"
    targets: Optional[ContextCompressionTargetsConfig] = None
    match: Optional[Dict[str, Any]] = None
    recovery: Optional[ContextCompressionRecoveryConfig] = None
    request_controls: Optional[ContextCompressionRequestControlsConfig] = None
    failure_mode: Literal["fail_open", "fail_closed"] = "fail_open"
    signals: Optional[ContextSignalsCompressConfig] = None


class ContextMemoryStoreConfig(BaseModel):
    """Whether a memory source writes the turn after the response; unset
    follows global.stores.memory.auto_store."""

    model_config = ConfigDict(extra="forbid")

    auto: Optional[bool] = None


class ContextSource(BaseModel):
    """A source of retrieved context: a RAG backend or the user's memory,
    each kept by its match block."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["rag", "memory"]
    match: Optional[Dict[str, Any]] = None
    backend: Optional[
        Literal[
            "vectorstore", "milvus", "qdrant", "external_api", "mcp", "openai", "hybrid"
        ]
    ] = None
    backend_config: Optional[Dict[str, Any]] = None
    max_context_length: Optional[int] = Field(default=None, ge=0)
    on_failure: Optional[Literal["skip", "block", "warn"]] = None
    cache_results: Optional[bool] = None
    cache_ttl_seconds: Optional[int] = Field(default=None, ge=1)
    store: Optional[ContextMemoryStoreConfig] = None
    hybrid_search: Optional[bool] = None
    hybrid_mode: Optional[Literal["weighted", "rrf"]] = None
    reflection: Optional[Dict[str, Any]] = None

    @model_validator(mode="after")
    def validate_type_fields(self):
        rag_fields = (
            "backend",
            "backend_config",
            "max_context_length",
            "on_failure",
            "cache_results",
            "cache_ttl_seconds",
        )
        memory_fields = ("store", "hybrid_search", "hybrid_mode", "reflection")
        other = memory_fields if self.type == "rag" else rag_fields
        for field in other:
            if getattr(self, field) is not None:
                raise ValueError(f"a {self.type} source takes no {field}")
        if self.type == "rag" and not self.backend:
            raise ValueError("a rag source needs a backend")
        return self


class ContextTurnSelectionScoringConfig(BaseModel):
    """Bounded ranking weights and work limits for history turn selection."""

    model_config = ConfigDict(extra="forbid")

    relevance_weight: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)
    recency_weight: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)
    continuity_weight: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)
    scorer_fallback: Literal["lexical", "fail"] = "lexical"
    max_history_turns: Optional[int] = Field(default=None, ge=0)
    max_candidate_turns: Optional[int] = Field(default=None, ge=0)
    max_turn_text_bytes: Optional[int] = Field(default=None, ge=0)
    max_query_bytes: Optional[int] = Field(default=None, ge=0)
    max_scored_turns: Optional[int] = Field(default=None, ge=0)
    max_scoring_bytes: Optional[int] = Field(default=None, ge=0)
    max_continuity_anchors: Optional[int] = Field(default=None, ge=0)
    scoring_timeout_ms: Optional[int] = Field(default=None, ge=0)
    timeout_ms: Optional[int] = Field(default=None, ge=0)


class ContextTurnSelectionConfig(BaseModel):
    """Complete-turn history selection under a context budget (#3344)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    strategy: Literal["relevance", "recency", "full"] = "relevance"
    max_history_tokens: int = Field(default=0, ge=0)
    max_prior_turns: int = Field(default=0, ge=0)
    min_recent_turns: Optional[int] = Field(default=None, ge=0)
    conflict_policy: Literal["strict", "relax_min_recency", "drop_eligible"] = "strict"
    continuity: Literal["enabled", "disabled"] = "enabled"
    failure_mode: Literal["fail_open", "fail_closed"] = "fail_open"
    scoring: Optional[ContextTurnSelectionScoringConfig] = None

    @model_validator(mode="after")
    def validate_turn_bounds(self):
        effective_min_recent = (
            1 if self.min_recent_turns is None else self.min_recent_turns
        )
        if self.max_prior_turns > 0 and effective_min_recent > self.max_prior_turns:
            raise ValueError(
                f"min_recent_turns ({effective_min_recent}) exceeds max_prior_turns ({self.max_prior_turns})"
            )
        return self


class ContextHistoryConfig(BaseModel):
    """Ordered history transformations before compression (reserved reset #3343,
    complete-turn selection #3344)."""

    model_config = ConfigDict(extra="forbid")

    select_turns: Optional[ContextTurnSelectionConfig] = None


class ContextInjectionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["tool_role", "system_prompt"] = "tool_role"


class ContextPluginConfig(BaseModel):
    """Configuration for a decision's context plugin: sources (RAG, memory)
    kept by their match blocks, history selection, compress within the budget,
    and injection."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool
    sources: Optional[List[ContextSource]] = None
    history: Optional[ContextHistoryConfig] = None
    compress: Optional[ContextCompressConfig] = None
    budget: Optional[ContextBudgetConfig] = None
    injection: Optional[ContextInjectionConfig] = None

    @model_validator(mode="after")
    def validate_context(self):
        if self.compress is not None and self.compress.signals is not None:
            raise ValueError(
                "compress.signals: the routing signals read the request before a "
                "decision is chosen; set compress.signals in global.plugins or the "
                "recipe's plugins"
            )
        if not self.enabled:
            return self
        selects_turns = (
            self.history is not None
            and self.history.select_turns is not None
            and self.history.select_turns.enabled
        )
        if not self.sources and self.compress is None and not selects_turns:
            raise ValueError(
                "an enabled context plugin retrieves sources, compresses the request or both"
            )
        types = [source.type for source in self.sources or []]
        for source_type in set(types):
            if types.count(source_type) > 1:
                raise ValueError(
                    f"a context plugin has at most one {source_type} source"
                )
        if self.budget is not None and self.compress is None and not selects_turns:
            raise ValueError(
                "budget bounds the request compress produces; add compress or enable history.select_turns"
            )
        if self.injection is not None and not self.sources:
            raise ValueError("injection places what the sources retrieve; add a source")
        return self


class PromptCachePluginConfig(BaseModel):
    """Route-local prompt-cache marker injection."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    ttl: Literal["5m", "1h"] = "5m"
    targets: List[Literal["instructions", "tools"]] = Field(
        default_factory=lambda: ["instructions", "tools"]
    )
    on_unsupported: Literal["skip", "reject"] = "skip"

    @model_validator(mode="after")
    def validate_targets(self) -> "PromptCachePluginConfig":
        if not self.targets:
            raise ValueError("targets must not be empty")
        if len(set(self.targets)) != len(self.targets):
            raise ValueError("targets must not contain duplicates")
        return self


class FastResponsePluginConfig(BaseModel):
    """Configuration for fast_response plugin.

    enabled: false turns off the fast_response a decision inherits.
    """

    enabled: bool = True
    message: Optional[str] = None
    # block refuses the request with HTTP 400 and the message as the error.
    block: bool = False

    @model_validator(mode="after")
    def message_when_enabled(self):
        if self.enabled and self.message is None:
            raise ValueError("message is required")
        return self


class RequestParamsPluginConfig(BaseModel):
    """Configuration for request_params plugin."""

    blocked_params: Optional[List[str]] = None
    default_max_tokens: Optional[
        Annotated[int, Field(ge=1, strict=True)]
        | Literal["auto"]
        | EnvironmentReference
    ] = None
    max_tokens_limit: Optional[int] = Field(default=None, ge=1)
    max_n: Optional[int] = Field(default=None, ge=1)

    @field_validator("blocked_params")
    @classmethod
    def keep_stream(cls, names: Optional[List[str]]) -> Optional[List[str]]:
        # Mirrors the Router's ValidateRequestParamsPluginConfig.
        if any(name.strip() == "stream" for name in names or []):
            raise ValueError(
                "blocked_params cannot include stream: the Router streams "
                "the answer when the client asks for a stream"
            )
        return names


ResponseGuardAction = Literal["block", "annotate", "none"]


class ResponseGuardRule(BaseModel):
    """One response_guard rule: what it does when its condition tree holds."""

    model_config = ConfigDict(extra="forbid")

    when: Condition
    action: ResponseGuardAction
    details: Optional[bool] = None

    @model_validator(mode="after")
    def details_annotate(self):
        if self.details and self.action != "annotate":
            raise ValueError("details applies only to action annotate")
        return self


class ResponseGuardPluginConfig(BaseModel):
    """Configuration for the response_guard plugin.

    Each rule reads named signals over the answer (and the request); a rule
    whose response-stage signal could not be read takes on_unknown.
    enabled: false turns off the guard a decision inherits.
    hold_stream holds a streamed answer until the guard has read all of it so
    annotate-only rules' codes reach x-vsr-warnings, at the cost of time to
    first token; mirrors the Go-side ResponseGuardPluginConfig.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    rules: List[ResponseGuardRule] = Field(default_factory=list)
    on_unknown: Optional[ResponseGuardAction] = None
    hold_stream: bool = False

    @model_validator(mode="after")
    def rules_when_enabled(self):
        if self.enabled and not self.rules:
            raise ValueError("rules: at least one rule is required")
        return self


class ToolsPolicyConfig(BaseModel):
    """The tools plugin's deterministic policy.

    Mirrors the Go-side `config.ToolsPolicyConfig`; the Go side is
    authoritative for trusted_facts.
    """

    mode: Literal["passthrough", "filtered", "none"] = "passthrough"
    allow_tools: Optional[List[str]] = None
    block_tools: Optional[List[str]] = None
    strip_tool_history: Optional[bool] = None
    trusted_facts: Optional[Dict[str, Any]] = None

    @model_validator(mode="after")
    def validate_mode_contract(self):
        has_filters = bool(self.allow_tools or self.block_tools)
        if self.mode == "filtered" and not has_filters:
            raise ValueError("mode=filtered requires allow_tools or block_tools")
        if self.mode != "filtered" and has_filters:
            raise ValueError("allow_tools and block_tools require mode=filtered")
        if self.strip_tool_history and self.mode != "none":
            raise ValueError("strip_tool_history requires mode=none")
        return self


class StickyToolSelectionConfig(BaseModel):
    """Session-scoped sticky tool-set selection (issue #3347).

    Mirrors the Go-side `config.StickyToolSelectionConfig`. Opt-in and
    disabled by default. This layer only mirrors the schema surface so
    Pydantic stops dropping the subtree; the Go side is authoritative for
    bounds (max_tools 1..128, max_new_tools_per_turn 0..max_tools) and for
    refusing sticky.enabled in this release.
    """

    enabled: bool = False
    max_tools: Optional[int] = Field(default=None, ge=1, le=128)
    max_new_tools_per_turn: Optional[int] = Field(default=None, ge=0)
    pin_called_tools: Optional[bool] = None


class ToolsSelectInput(BaseModel):
    """What the decision model reads to choose the tools."""

    model_config = ConfigDict(extra="forbid")

    history: Optional[bool] = None


class ToolsSelectConfig(BaseModel):
    """The tools the decision model chooses, among the request's own tools
    (filter) or a catalog's (add).

    Mirrors the Go-side `config.ToolsSelectConfig`; the Go side is
    authoritative for the match block and the catalog.
    """

    mode: Literal["filter", "add"]
    tools_db_path: Optional[str] = None
    match: Optional[Dict[str, Any]] = None
    need_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    preserve_count: Optional[int] = Field(default=None, ge=0, le=255)
    on_error: Optional[Literal["keep", "strip", "skip", "fail"]] = None
    input: Optional[ToolsSelectInput] = None
    timeout_ms: Optional[int] = Field(default=None, ge=0, le=60000)
    sticky: Optional[StickyToolSelectionConfig] = None

    @model_validator(mode="after")
    def validate_mode_fields(self):
        if self.mode == "add":
            if not self.tools_db_path:
                raise ValueError("mode=add requires tools_db_path")
            if self.preserve_count is not None:
                raise ValueError("preserve_count applies to mode=filter")
            if self.on_error not in (None, "skip", "fail"):
                raise ValueError("mode=add takes on_error skip or fail")
        else:
            if self.tools_db_path:
                raise ValueError("tools_db_path applies to mode=add")
            if self.on_error not in (None, "keep", "strip", "fail"):
                raise ValueError("mode=filter takes on_error keep, strip or fail")
        return self


class ToolsPluginConfig(BaseModel):
    """Configuration for the tools plugin."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool
    policy: Optional[ToolsPolicyConfig] = None
    select: Optional[ToolsSelectConfig] = None

    @model_validator(mode="after")
    def validate_select_has_tools(self):
        if (
            self.select is not None
            and self.policy is not None
            and self.policy.mode == "none"
        ):
            raise ValueError(
                "select requires a policy that keeps tools; mode=none removes every tool"
            )
        return self


class SystemPromptPluginConfig(BaseModel):
    """Configuration for system_prompt plugin."""

    enabled: Optional[bool] = None
    system_prompt: Optional[str] = None
    mode: Optional[Literal["replace", "insert"]] = None


class HeaderPair(BaseModel):
    """Header name-value pair."""

    name: str
    value: str


class HeaderMutationPluginConfig(BaseModel):
    """Configuration for header_mutation plugin."""

    add: Optional[List[HeaderPair]] = None
    update: Optional[List[HeaderPair]] = None
    delete: Optional[List[str]] = None


class RouterReplayPluginConfig(BaseModel):
    """Decision overrides for global.services.router_replay capture defaults.

    Omitted fields inherit the shared service policy. Explicit false and zero
    remain present so a decision can disable capture or remove a trace limit.
    prompt_capture is what a record keeps besides routing data: none (the
    default), raw or verified. capture_personal_data is its deprecated form,
    which the Router loads as prompt_capture with a warning: false as verified
    and true as raw. max_prompt_bytes bounds the prompt a record keeps under
    raw and verified, and 0 keeps the whole prompt; where no layer sets it, the
    prompt keeps max_tool_trace_bytes's bound when that is above 0, else 65536.
    Where no layer sets max_tool_trace_bytes, each tool text field keeps 65536
    bytes, raw copies included, and max_tool_trace_total_bytes, the steps' text
    in all, defaults to 262144; 0 removes either limit. cost_baseline_model is
    the configured, priced model a record's savings compare with; unset, the
    baseline is the most expensive model of the recipe's pool.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: Optional[StrictBool] = None
    prompt_capture: Optional[Literal["none", "raw", "verified"]] = None
    capture_request_body: Optional[StrictBool] = None
    capture_response_body: Optional[StrictBool] = None
    capture_personal_data: Optional[StrictBool] = None
    capture_tool_results: Optional[StrictBool] = None
    capture_session_name: Optional[StrictBool] = None
    capture_tool_names: Optional[StrictBool] = None
    max_records: Optional[int] = Field(default=None, ge=0)
    max_body_bytes: Optional[int] = Field(default=None, ge=0)
    max_prompt_bytes: Optional[int] = Field(default=None, ge=0)
    max_tool_trace_bytes: Optional[int] = Field(default=None, ge=0)
    max_tool_trace_total_bytes: Optional[int] = Field(default=None, ge=0)
    max_tool_trace_steps: Optional[int] = Field(default=None, ge=0)
    cost_baseline_model: Optional[str] = Field(default=None, min_length=1)
    shadow: Optional["RouterReplayShadowConfig"] = None


def _normalize_shadow_integer(value: Any) -> Any:
    # Structured Go payloads and JSON Schema accept integral numbers such as
    # 1.0. Keep strict validation for booleans, strings and fractional numbers.
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


_ShadowPositiveInt = Annotated[
    int, Field(strict=True, gt=0), BeforeValidator(_normalize_shadow_integer)
]


class RouterReplayShadowExecutionConfig(BaseModel):
    """Bounded execution; omitted numeric values use the Router defaults."""

    model_config = ConfigDict(extra="forbid")

    max_concurrency: Optional[_ShadowPositiveInt] = Field(
        default=None, description="Default: 2"
    )
    max_queue_size: Optional[_ShadowPositiveInt] = Field(
        default=None, description="Default: 8"
    )
    timeout: StrictStr = Field(
        default="30s",
        max_length=128,
        description="Go duration using ms, s, m combinations; 1ns to 5m, default 30s",
    )

    @field_validator("timeout")
    @classmethod
    def validate_timeout(cls, value: str) -> str:
        # Go truncates each duration component to nanoseconds. Support its
        # decimal syntax for ms/s/m, with a bounded authoring string length.
        number = r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)"
        if not re.fullmatch(rf"\+?(?:{number}(?:ms|s|m))+", value):
            raise ValueError("timeout must be a Go duration using ms, s, m")
        scales = {"ms": 1000000, "s": 1000000000, "m": 60000000000}
        max_duration_ns = 300_000_000_000
        nanoseconds = 0
        for amount, unit in re.findall(rf"({number})(ms|s|m)", value):
            whole, _, fraction = amount.partition(".")
            scale = scales[unit]
            component = int(whole or "0") * scale
            component += int(fraction or "0") * scale // (10 ** len(fraction))
            if component > max_duration_ns:
                raise ValueError("timeout must be positive and at most 5m")
            nanoseconds += component
        if not 0 < nanoseconds <= max_duration_ns:
            raise ValueError("timeout must be positive and at most 5m")
        return value


class RouterReplayShadowBudgetConfig(BaseModel):
    """Total fanout budgets, defaulted by the Router from the model count."""

    model_config = ConfigDict(extra="forbid")

    max_response_bytes: Optional[_ShadowPositiveInt] = Field(
        default=None,
        description="Default: max(1, len(models)) * 1048576 total response bytes",
    )

    max_estimated_tokens: Optional[_ShadowPositiveInt] = Field(
        default=None,
        le=9_007_199_254_740_991,
        description="Maximum total estimated input and reserved output tokens per sampled Shadow group",
    )

    max_estimated_cost: Optional[float] = Field(
        default=None,
        strict=True,
        gt=0,
        allow_inf_nan=False,
        description="Maximum estimated spend per sampled Shadow group, in the configured budget currency",
    )


class RouterReplayShadowCaptureConfig(BaseModel):
    """Optional bounded response capture."""

    model_config = ConfigDict(extra="forbid")

    enabled: StrictBool = False
    max_bytes: Optional[_ShadowPositiveInt] = Field(
        default=None,
        description="Default: 4096 * max(1, len(models))",
    )


SHADOW_CREDENTIAL_HEADERS = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "cookie",
        "x-api-key",
        "api-key",
        "x-goog-api-key",
        "x-user-openai-key",
        "x-user-anthropic-key",
        "x-user-azure-openai-key",
        "x-user-bedrock-key",
        "x-user-gemini-key",
        "x-user-vertex-ai-key",
        "x-user-minimax-key",
    }
)


class RouterReplayShadowConfig(BaseModel):
    """Sampled, bounded fanout to configured models after primary dispatch."""

    model_config = ConfigDict(extra="forbid")

    models: list[StrictStr] = Field(min_length=1, max_length=8)
    sample_rate: Optional[float] = Field(
        default=None,
        ge=0.0,
        strict=True,
        le=1.0,
        allow_inf_nan=False,
        description="Default: 1 (sample every approved request)",
    )
    execution: RouterReplayShadowExecutionConfig = Field(
        default_factory=RouterReplayShadowExecutionConfig
    )
    budget: RouterReplayShadowBudgetConfig = Field(
        default_factory=RouterReplayShadowBudgetConfig
    )
    capture: RouterReplayShadowCaptureConfig = Field(
        default_factory=RouterReplayShadowCaptureConfig
    )

    forward_headers: Optional[list[StrictStr]] = None

    @field_validator("forward_headers")
    @classmethod
    def validate_forward_headers(
        cls, names: Optional[list[str]]
    ) -> Optional[list[str]]:
        for name in names or []:
            header = name.strip()
            if (
                not header
                or header.startswith(":")
                or header.lower() in FORWARD_CREDENTIAL_HEADERS
            ):
                raise ValueError(f"forward_headers cannot include {name!r}")
        return names

    @field_validator("models")
    @classmethod
    def normalize_models(cls, names: list[str]) -> list[str]:
        names = [name.strip() for name in names]
        if any(not name for name in names):
            raise ValueError("shadow models cannot contain empty names")
        if len(set(names)) != len(names):
            raise ValueError("shadow models cannot contain duplicates")
        return names

    @model_validator(mode="after")
    def validate_fanout(self):
        count = len(self.models)
        if (
            self.budget.max_response_bytes is not None
            and self.budget.max_response_bytes < 2 * count
        ):
            raise ValueError(
                "budget.max_response_bytes must allocate at least two bytes to each model"
            )
        return self


RouterReplayPluginConfig.model_rebuild()


class PluginConfig(BaseModel):
    """Plugin configuration with type validation.

    Configuration schema validation is performed in the validator module
    to ensure proper plugin-specific validation.
    """

    type: PluginType
    configuration: Dict[str, Any]

    def model_dump(self, **kwargs):
        """Override model_dump to serialize PluginType enum as string value."""
        # Use mode='python' to get Python native types, then convert enum
        # Pop mode from kwargs to avoid duplicate argument if caller passes it
        mode = kwargs.pop("mode", "python")
        data = super().model_dump(mode=mode, **kwargs)
        # Convert PluginType enum to its string value for YAML serialization
        if isinstance(data.get("type"), PluginType):
            data["type"] = data["type"].value
        elif hasattr(data.get("type"), "value"):
            data["type"] = data["type"].value
        return data


class DecisionLearningAdaptationConfig(BaseModel):
    """Decision-local control for Router Learning adaptation."""

    model_config = ConfigDict(extra="forbid")

    mode: Optional[Literal["apply", "observe", "bypass"]] = None
    candidate_set: Optional[Literal["decision", "tier", "global"]] = None


class DecisionLearningProtectionConfig(BaseModel):
    """Decision-local control for Router Learning protection."""

    model_config = ConfigDict(extra="forbid")

    mode: Optional[Literal["apply", "observe", "bypass"]] = None
    stability_weight: Optional[float] = Field(default=None, ge=0.0)
    switch_margin: Optional[float] = Field(default=None, ge=0.0)


class DecisionAdaptationsConfig(BaseModel):
    """Decision-local Router Learning controls."""

    model_config = ConfigDict(extra="forbid")

    mode: Optional[Literal["apply", "observe", "bypass"]] = None
    adaptation: Optional[DecisionLearningAdaptationConfig] = None
    protection: Optional[DecisionLearningProtectionConfig] = None

    @model_validator(mode="after")
    def validate_mode_boundaries(self):
        component_modes = [
            ("adaptation", self.adaptation.mode if self.adaptation else None),
            ("protection", self.protection.mode if self.protection else None),
        ]
        for component, component_mode in component_modes:
            if component_mode is None:
                continue
            if self.mode == "bypass" and component_mode != "bypass":
                raise ValueError(
                    f"{component}.mode cannot be {component_mode!r} when mode is 'bypass'"
                )
            if self.mode == "observe" and component_mode == "apply":
                raise ValueError(
                    f"{component}.mode cannot be 'apply' when mode is 'observe'"
                )
        return self


class RouterLearningAdaptationConfig(BaseModel):
    """Global Router Learning adaptation controls."""

    model_config = ConfigDict(extra="forbid")

    enabled: Optional[StrictBool] = None
    strategy: Optional[Literal["routing_sampling", "success_constrained"]] = None
    candidate_set: Optional[Literal["decision", "tier", "global"]] = None


class RouterLearningIdentityHeadersConfig(BaseModel):
    """Header names used by Router Learning protection identity."""

    model_config = ConfigDict(extra="forbid")

    session: Optional[StrictStr] = None
    conversation: Optional[StrictStr] = None
    agent: Optional[StrictStr] = None


class RouterLearningIdentityConfig(BaseModel):
    """Identity configuration used by Router Learning protection."""

    model_config = ConfigDict(extra="forbid")

    headers: Optional[RouterLearningIdentityHeadersConfig] = None
    # trust (default) or ignore the session, thread and turn ids a request
    # carries in its body and in Codex's turn metadata header.
    body: Optional[Literal["trust", "ignore"]] = None
    # Key a request that names no session on its conversation, marked
    # synthesized.
    synthesize: Optional[Literal["none", "conversation_start"]] = None


class RouterLearningProtectionTuningConfig(BaseModel):
    """Global Router Learning protection tuning."""

    model_config = ConfigDict(extra="forbid")

    idle_timeout_seconds: Optional[int] = Field(default=None, ge=0)
    min_turns_before_switch: Optional[int] = Field(default=None, ge=0)
    switch_margin: Optional[float] = Field(default=None, ge=0.0)
    stability_weight: Optional[float] = Field(default=None, ge=0.0)


class RouterLearningProtectionReleaseConfig(BaseModel):
    """Client-requested release of a protection hold."""

    model_config = ConfigDict(extra="forbid")

    enabled: Optional[StrictBool] = None
    header: Optional[StrictStr] = Field(default=None, min_length=1)
    min_user_turns_between: Optional[int] = Field(default=None, ge=0)


class RouterLearningSessionMemoryConfig(BaseModel):
    """Bounds of a session's routing memory."""

    model_config = ConfigDict(extra="forbid")

    ttl_seconds: Optional[int] = Field(default=None, ge=60, le=86400)
    max_bytes: Optional[int] = Field(default=None, ge=1024, le=16384)
    opener_excerpt_bytes: Optional[int] = Field(default=None, ge=16, le=400)
    max_instructions: Optional[int] = Field(default=None, ge=4, le=64)
    max_segments: Optional[int] = Field(default=None, ge=2, le=32)
    max_warm_models: Optional[int] = Field(default=None, ge=1, le=16)


class RouterLearningSessionPolicyQuestions(BaseModel):
    """The systemone rules whose answers the routing memory records."""

    model_config = ConfigDict(extra="forbid")

    continuity: Optional[StrictStr] = None
    feedback: Optional[StrictStr] = None
    role: Optional[StrictStr] = None
    pace: Optional[StrictStr] = None
    complexity: Optional[StrictStr] = None
    task_type: Optional[StrictStr] = None


class RouterLearningSessionPolicyCues(BaseModel):
    """The keyword rules the session policy reads: an explicit ask for another
    approach, and the cues that stand in for a missing continuity or feedback
    answer."""

    model_config = ConfigDict(extra="forbid")

    another_approach: Optional[StrictStr] = None
    satisfied: Optional[StrictStr] = None
    side: Optional[StrictStr] = None
    back: Optional[StrictStr] = None
    wrong: Optional[StrictStr] = None
    reask: Optional[StrictStr] = None
    faster: Optional[StrictStr] = None
    deeper: Optional[StrictStr] = None


class RouterLearningSessionPriorRates(BaseModel):
    """One ladder place's first-time success rates by complexity."""

    model_config = ConfigDict(extra="forbid")

    easy: float = Field(gt=0, lt=1)
    medium: float = Field(gt=0, lt=1)
    hard: float = Field(gt=0, lt=1)


class RouterLearningSessionPriors(BaseModel):
    """The session policy's base success rates inline, by ladder place."""

    model_config = ConfigDict(extra="forbid")

    bottom: RouterLearningSessionPriorRates
    middle: RouterLearningSessionPriorRates
    top: RouterLearningSessionPriorRates


class RouterLearningSessionFailover(BaseModel):
    """A session's failover after a vendor's server error."""

    model_config = ConfigDict(extra="forbid")

    enabled: Optional[StrictBool] = None
    cooldown_seconds: Optional[int] = Field(default=None, ge=0, le=86400)


class RouterLearningSessionFreshGate(BaseModel):
    """The calibration of the gate on the step an agent session's new task
    starts on, which decisions turn on."""

    model_config = ConfigDict(extra="forbid")

    calibration_id: Optional[StrictStr] = None
    score_threshold: Optional[float] = Field(default=None, ge=-1, le=2)
    type_threshold: Optional[float] = Field(default=None, ge=0, le=1)
    code_harnesses: Optional[List[StrictStr]] = None


class RouterLearningSessionPolicyConfig(BaseModel):
    """Protection's session policy: a routing memory of each agent session."""

    model_config = ConfigDict(extra="forbid")

    enabled: Optional[StrictBool] = None
    mode: Optional[Literal["observe", "apply"]] = None
    memory: Optional[RouterLearningSessionMemoryConfig] = None
    questions: Optional[RouterLearningSessionPolicyQuestions] = None
    cues: Optional[RouterLearningSessionPolicyCues] = None
    # The base success rates the policy scores each step with.
    calibration_id: Optional[StrictStr] = None
    priors_file: Optional[StrictStr] = None
    priors: Optional[RouterLearningSessionPriors] = None
    value_usd: Optional[float] = Field(default=None, ge=0)
    margin_usd: Optional[float] = Field(default=None, ge=0)
    failover: Optional[RouterLearningSessionFailover] = None
    fresh_gate: Optional[RouterLearningSessionFreshGate] = None


class RouterLearningProtectionConfig(BaseModel):
    """Global Router Learning protection controls."""

    model_config = ConfigDict(extra="forbid")

    enabled: Optional[StrictBool] = None
    scope: Optional[Literal["conversation", "session"]] = None
    identity: Optional[RouterLearningIdentityConfig] = None
    tuning: Optional[RouterLearningProtectionTuningConfig] = None
    release: Optional[RouterLearningProtectionReleaseConfig] = None
    # A tool-loop continuation reuses its instruction's decision and model
    # without evaluating routing signals; tool-result guards still run.
    hold_decision_on_tool_turns: Optional[StrictBool] = None
    # A routing memory of each agent session, under its protection key.
    session_policy: Optional[RouterLearningSessionPolicyConfig] = None


class RouterLearningRedisStateStoreConfig(BaseModel):
    """Redis connectivity for shared Router Learning protection state."""

    model_config = ConfigDict(extra="forbid")

    address: str
    password: Optional[str] = None
    database: int = Field(default=0, ge=0)
    key_prefix: Optional[str] = None


class RouterLearningStateStoreConfig(BaseModel):
    """Optional shared Router Learning protection state."""

    model_config = ConfigDict(extra="forbid")

    backend: Literal["local", "redis"] = "local"
    ttl_seconds: int = Field(default=86400, ge=0)
    timeout_ms: int = Field(default=50, ge=0)
    redis: Optional[RouterLearningRedisStateStoreConfig] = None

    @model_validator(mode="after")
    def validate_redis(self):
        if self.backend == "redis" and self.redis is None:
            raise ValueError(
                "redis config is required when state_store.backend is redis"
            )
        return self


class RouterLearningConfig(BaseModel):
    """Global Router Learning controls."""

    model_config = ConfigDict(extra="forbid")

    enabled: Optional[StrictBool] = None
    adaptation: Optional[RouterLearningAdaptationConfig] = None
    protection: Optional[RouterLearningProtectionConfig] = None
    state_store: Optional[RouterLearningStateStoreConfig] = None


class OutputContractChoiceSetSpec(BaseModel):
    """Allowed values for choice-style output contracts."""

    model_config = ConfigDict(extra="forbid")

    values: List[str]


class OutputContractJSONSchemaSpec(BaseModel):
    """Structured JSON schema selector for router-enforced output contracts."""

    model_config = ConfigDict(extra="forbid")

    schema_ref: Literal["terminal_action_v1"]


class OutputContractReferenceSpec(BaseModel):
    """Reference selection source metadata."""

    model_config = ConfigDict(extra="forbid")

    source: Optional[Literal["candidate_responses"]] = None
    id_format: Optional[Literal["index", "reference_number"]] = None


class OutputContractRenderSpec(BaseModel):
    """How the router renders a normalized output value."""

    model_config = ConfigDict(extra="forbid")

    mode: Optional[Literal["value", "template"]] = None
    template: Optional[str] = None


class OutputContractExtractSpec(BaseModel):
    """Preferred response fields for extraction."""

    model_config = ConfigDict(extra="forbid")

    mode: Optional[Literal["exact", "json_object"]] = None
    sources: Optional[
        List[Literal["content", "reasoning_content", "candidate_responses"]]
    ] = None


class OutputContractNormalizeSpec(BaseModel):
    """Normalization policy for structured output contracts."""

    model_config = ConfigDict(extra="forbid")

    defaults: Optional[Dict[str, str]] = None


class OutputContractPostprocess(BaseModel):
    """Post-processing operation for output contract enforcement."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["dereference_selected_reference"]


class OutputContractSpec(BaseModel):
    """Router-executable typed output contract."""

    model_config = ConfigDict(extra="forbid")

    type: Optional[Literal["choice", "structured_json", "reference_selection"]] = None
    choice_set: Optional[OutputContractChoiceSetSpec] = None
    json_schema: Optional[OutputContractJSONSchemaSpec] = None
    reference: Optional[OutputContractReferenceSpec] = None
    render: Optional[OutputContractRenderSpec] = None
    extract: Optional[OutputContractExtractSpec] = None
    normalize: Optional[OutputContractNormalizeSpec] = None
    postprocess: Optional[List[OutputContractPostprocess]] = None


def _conditions_reference_signal(conditions, signal_type):
    for condition in conditions or []:
        if (condition.type or "").lower() == signal_type:
            return True
        if _conditions_reference_signal(condition.conditions, signal_type):
            return True
    return False


class DecisionRetention(BaseModel):
    """What the Router keeps of a decision's answers.

    Mirrors the Go-side `config.DecisionRetention`: drop suppresses response
    cache, memory and Responses-object writes; ttl_turns bounds cache entries;
    keep_current_model and move route from the model protection holds;
    prefer_prefix_retention is a retention hint.
    """

    model_config = ConfigDict(extra="forbid")

    drop: Optional[StrictBool] = None
    ttl_turns: Optional[int] = Field(default=None, ge=0)
    keep_current_model: Optional[StrictBool] = None
    prefer_prefix_retention: Optional[StrictBool] = None
    # Routes from the step protection holds along the decision's modelRefs
    # rungs: a step up or down, the held step, or the next model.
    move: Optional[Literal["up", "down", "keep", "next_model"]] = None

    @model_validator(mode="after")
    def reject_drop_with_ttl(self):
        if self.drop and self.ttl_turns:
            raise ValueError(
                f"retention: drop=true conflicts with ttl_turns={self.ttl_turns}"
            )
        if self.move and self.keep_current_model:
            raise ValueError(
                "retention: keep_current_model and move both route from the model "
                "protection holds; use move: keep"
            )
        return self


OUTPUT_KINDS = ("text", "image", "audio", "video")


class DecisionFreshGate(BaseModel):
    """A decision's fresh gate: the model a new task the gate passes starts
    on, and the one every other new task starts on."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["observe", "apply"]
    model: StrictStr
    otherwise: StrictStr


class DecisionSessionPolicy(BaseModel):
    """A decision's override of protection's session policy."""

    model_config = ConfigDict(extra="forbid")

    value_usd: Optional[float] = Field(default=None, ge=0)
    fresh_gate: Optional[DecisionFreshGate] = None
    mode: Optional[Literal["observe", "apply"]] = None


class DecisionOutput(BaseModel):
    """The media a decision's answers carry.

    Mirrors the Go-side `config.DecisionOutput`: kind is one of text, image,
    audio and video, or a list of them; action generates them or edits the
    image or video the request provides. Whether this release executes a
    contract, and whether its models declare what it needs, is the Router's
    check at load.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Optional[Literal["text", "image", "audio", "video"] | List[str]] = None
    action: Optional[Literal["generate", "edit"]] = None

    @model_validator(mode="after")
    def validate_kinds(self):
        if isinstance(self.kind, list):
            if not self.kind:
                raise ValueError("output: kind lists no output")
            for kind in self.kind:
                if kind not in OUTPUT_KINDS:
                    raise ValueError(
                        f"output: kind {kind!r} is not one of {', '.join(OUTPUT_KINDS)}"
                    )
            if len(set(self.kind)) != len(self.kind):
                raise ValueError("output: kind lists a kind twice")
        kinds = self.kind if isinstance(self.kind, list) else [self.kind or "text"]
        if self.action == "edit" and not {"image", "video"} & set(kinds):
            raise ValueError(
                "output: action edit edits an image or a video the request provides"
            )
        return self


class DecisionAction(BaseModel):
    """Explicit action a matched decision applies instead of candidate ranking."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["route"]
    destination: str

    @model_validator(mode="after")
    def validate_destination(self):
        if not self.destination.strip():
            raise ValueError("action.destination is required")
        return self


# The retry_on names Envoy documents, HTTP then gRPC, as the Router's
# config.RetryOnConditions lists them. Envoy and the standalone gateway both
# ignore a name they do not know, so a typo would turn its retries off.
RETRY_ON_CONDITIONS = (
    "5xx",
    "gateway-error",
    "reset",
    "reset-before-request",
    "connect-failure",
    "envoy-ratelimited",
    "retriable-4xx",
    "refused-stream",
    "retriable-status-codes",
    "retriable-headers",
    "http3-post-connect-failure",
    "cancelled",
    "deadline-exceeded",
    "internal",
    "resource-exhausted",
    "unavailable",
)


def _known_retry_on(value: str) -> str:
    """value, trimmed as the Router reads it, when it names only known
    conditions; a blank one is unset."""
    for raw in value.split(","):
        token = raw.strip()
        if token and token not in RETRY_ON_CONDITIONS:
            raise ValueError(
                f"has unknown condition {token!r}; expected any of "
                + ", ".join(RETRY_ON_CONDITIONS)
            )
    return value.strip()


RetryOn = Annotated[str, AfterValidator(_known_retry_on)]

# The Router's config.DefaultProviderRetryCount: a provider model whose block
# names no retries retries twice, on the template's default retry_on, which
# retries only an attempt the backend never received.
DEFAULT_RETRY_COUNT = 2

# Decision reliability fields Envoy cannot apply to one request.
DECISION_RELIABILITY_NATIVE_ONLY = (
    "idle_timeout",
    "first_byte_timeout",
    "retry_back_off_base",
    "retry_back_off_max",
    "retry_after_max",
)


class DecisionReliability(BaseModel):
    """A decision's override of its provider model's timeouts and retries.

    The fields mean what they mean in the provider reliability block. Timeouts
    and retry_count replace the provider model's, and 0s disables a timeout;
    retry_on and retriable_status_codes add to the provider model's, as Envoy's
    per-request headers do. Unset fields keep the provider model's.
    """

    model_config = ConfigDict(extra="forbid")

    total_timeout: Optional[str] = None
    per_try_timeout: Optional[str] = None
    idle_timeout: Optional[str] = None
    first_byte_timeout: Optional[str] = None
    retry_count: Optional[int] = Field(default=None, ge=0, le=5)
    retry_on: Optional[RetryOn] = None
    retriable_status_codes: Optional[List[Annotated[int, Field(ge=100, le=599)]]] = None
    retry_back_off_base: Optional[str] = None
    retry_back_off_max: Optional[str] = None
    retry_after_max: Optional[str] = None

    @field_validator(
        "total_timeout", "per_try_timeout", "idle_timeout", "first_byte_timeout"
    )
    @classmethod
    def _duration_or_zero(cls, value: Optional[str]) -> Optional[str]:
        if value is not None:
            parse_duration(value)
        return value

    @field_validator("retry_back_off_base", "retry_back_off_max", "retry_after_max")
    @classmethod
    def _positive_duration(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and parse_duration(value) <= 0:
            raise ValueError("must be a positive duration such as 30s")
        return value

    @model_validator(mode="after")
    def _back_off_bounds(self) -> "DecisionReliability":
        if self.retry_back_off_max is None:
            return self
        base = parse_duration(self.retry_back_off_base or "25ms")
        if parse_duration(self.retry_back_off_max) < base:
            raise ValueError("retry_back_off_max must not be below retry_back_off_base")
        return self

    def native_only_fields(self) -> List[str]:
        """The fields set that only standalone mode honors."""
        return [
            field
            for field in DECISION_RELIABILITY_NATIVE_ONLY
            if getattr(self, field) is not None
        ]


def _fallback_duration_seconds(value: str | int):
    """A fallback duration as the Router reads it: a Go duration string such
    as 30s, or integer nanoseconds."""
    if isinstance(value, bool):
        raise ValueError("must be a duration such as 30s")
    if isinstance(value, int):
        return value / 1_000_000_000
    return parse_duration(value)


class FallbackOverride(BaseModel):
    """A decision's override of its recipe's cross-model fallback policy.

    Each field it sets replaces the recipe's (routing.fallback, then
    global.router.fallback); unset fields keep it. The candidates stay the
    decision's ranked models. circuit_breaker is per backend, so it stays on
    the recipe's or the global policy.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: Optional[StrictBool] = None
    max_attempts: Optional[int] = Field(default=None, ge=0)
    total_timeout: Optional[str | int] = None
    per_attempt_timeout: Optional[str | int] = None
    retryable_status_codes: Optional[List[Annotated[int, Field(ge=100, le=599)]]] = None

    @field_validator("total_timeout", "per_attempt_timeout")
    @classmethod
    def _non_negative_duration(cls, value: Optional[str | int]) -> Optional[str | int]:
        if value is not None and _fallback_duration_seconds(value) < 0:
            raise ValueError("must not be negative")
        return value

    @model_validator(mode="after")
    def _per_attempt_within_total(self) -> "FallbackOverride":
        if self.total_timeout is None or self.per_attempt_timeout is None:
            return self
        total = _fallback_duration_seconds(self.total_timeout)
        per_attempt = _fallback_duration_seconds(self.per_attempt_timeout)
        if total > 0 and per_attempt > total:
            raise ValueError("per_attempt_timeout cannot exceed total_timeout")
        return self


class FallbackCircuitBreaker(BaseModel):
    """Per-backend back-off of a recipe's or the global fallback policy."""

    model_config = ConfigDict(extra="forbid")

    consecutive_failures: Optional[int] = Field(default=None, ge=0)
    cooldown_period: Optional[str | int] = None
    half_open_probes: Optional[int] = Field(default=None, ge=0)


# Names forward_request_headers may not list, beside the credential carriers
# above, a backend's own auth header and the identity names
# global.services.authz.identity sets, which the Router checks. Keep in step
# with validateForwardRequestHeaders in the Router's pkg/config.
FORWARD_CREDENTIAL_HEADERS = SHADOW_CREDENTIAL_HEADERS | {
    "ocp-apim-subscription-key",
    "api-subscription-key",
    "x-user-cloudflare-workers-ai-key",
}
FORWARD_FRAMING_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
        "content-type",
        "content-encoding",
        "accept",
        "accept-encoding",
        "expect",
    }
)
_HEADER_NAME = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")


def _forwardable_request_headers(names: list[str]) -> list[str]:
    seen: set[str] = set()
    for name in names:
        stripped = name.strip()
        lower = stripped.lower()
        if not stripped:
            raise ValueError("forward_request_headers entries cannot be empty")
        if stripped.startswith(":"):
            raise ValueError(
                f"forward_request_headers cannot include pseudo-header {stripped!r}"
            )
        if not _HEADER_NAME.fullmatch(stripped):
            raise ValueError(
                f"forward_request_headers lists {stripped!r}, which is not an "
                "HTTP header name"
            )
        if lower in FORWARD_CREDENTIAL_HEADERS:
            raise ValueError(
                "forward_request_headers cannot include credential header "
                f"{stripped!r}"
            )
        if lower in FORWARD_FRAMING_HEADERS or lower.startswith("proxy-"):
            raise ValueError(
                f"forward_request_headers cannot include {stripped!r}: the Router "
                "sets the framing and body headers of its own request"
            )
        if lower.startswith(("x-vsr-", "x-envoy-")):
            raise ValueError(
                f"forward_request_headers cannot include {stripped!r}: x-vsr- and "
                "x-envoy- headers belong to the Router and Envoy"
            )
        if lower.startswith("x-authz-"):
            raise ValueError(
                f"forward_request_headers cannot include identity header "
                f"{stripped!r}, which the Router keeps from upstreams"
            )
        if lower in seen:
            raise ValueError(f"forward_request_headers lists {stripped!r} twice")
        seen.add(lower)
    return names


class FallbackPolicy(FallbackOverride):
    """A recipe's cross-model fallback policy (routing.fallback): the
    decision fields plus the version, the per-backend circuit breaker and
    the client request headers a fallback attempt the Router sends itself
    copies."""

    version: Optional[Literal[0, 1]] = None
    circuit_breaker: Optional[FallbackCircuitBreaker] = None
    forward_request_headers: Optional[List[str]] = None

    @field_validator("forward_request_headers")
    @classmethod
    def _forwardable(cls, names: Optional[List[str]]) -> Optional[List[str]]:
        return None if names is None else _forwardable_request_headers(names)


class CandidateIteration(BaseModel):
    """A decision's candidate iteration; the CLI checks only its models."""

    models: List[ModelRef] = Field(default_factory=list)


class Decision(BaseModel):
    """Routing decision configuration."""

    model_config = ConfigDict(populate_by_name=True)

    name: str
    description: Optional[str] = None
    priority: int = 0
    tier: int = Field(default=0, ge=0)
    # A decision without an explicit rule is the canonical match-all fallback.
    # This mirrors the Go runtime and the DSL `ROUTE` form without `WHEN`.
    rules: Rules = Field(default_factory=Rules)
    action: Optional[DecisionAction] = None
    output_contract: Optional[str] = None
    output_contract_spec: Optional[OutputContractSpec] = None
    modelRefs: List[ModelRef] = Field(default_factory=list, alias="modelRefs")
    candidateIterations: List[CandidateIteration] = Field(default_factory=list)
    algorithm: Optional[AlgorithmConfig] = None  # Multi-model orchestration algorithm
    adaptations: Optional[DecisionAdaptationsConfig] = None
    reliability: Optional[DecisionReliability] = None
    fallback: Optional[FallbackOverride] = None
    plugins: Optional[List[PluginConfig]] = []
    retention: Optional[DecisionRetention] = None
    session_policy: Optional[DecisionSessionPolicy] = None
    output: Optional[DecisionOutput] = None
    annotations: Optional[Dict[str, Any]] = None

    @model_validator(mode="before")
    @classmethod
    def reject_native_chat_directives(cls, data):
        if not isinstance(data, dict):
            return data
        algorithm = data.get("algorithm")
        # These Chat directives have no native owner; reject before Pydantic
        # can discard fields outside its typed view.
        escalate = algorithm.get("escalate") if isinstance(algorithm, dict) else None
        if (
            isinstance(escalate, dict)
            and algorithm.get("type") == "escalate"
            and escalate.get("stages")
            and (data.get("candidateIterations") or data.get("retention"))
        ):
            raise ValueError(
                "candidateIterations and retention are unsupported for native execution"
            )
        return data

    @model_validator(mode="after")
    def validate_action(self):
        if self.action is None:
            return self
        if not _conditions_reference_signal(self.rules.conditions, "jailbreak"):
            raise ValueError(
                "a route action requires an explicit jailbreak condition in rules"
            )
        return self

    @model_validator(mode="after")
    def validate_minimum_candidates(self):
        if self.algorithm and self.algorithm.minimum_candidates and self.modelRefs:
            effective_names = {
                (model_ref.model.strip(), (model_ref.lora_name or "").strip())
                for model_ref in self.modelRefs
                if model_ref.model.strip()
            }
            if len(effective_names) < self.algorithm.minimum_candidates:
                raise ValueError(
                    "algorithm.minimum_candidates="
                    f"{self.algorithm.minimum_candidates} requires at least that many "
                    f"unique modelRefs, got {len(effective_names)}"
                )
        return self

    @model_validator(mode="after")
    def validate_annotation_bounds(self):
        if self.annotations is None:
            return self
        if len(self.annotations) > MAX_DECISION_ANNOTATIONS:
            raise ValueError(
                f"annotations cannot contain more than {MAX_DECISION_ANNOTATIONS} entries"
            )
        encoded = json.dumps(
            self.annotations,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        if len(encoded) > MAX_DECISION_ANNOTATION_BYTES:
            raise ValueError(
                f"annotations cannot exceed {MAX_DECISION_ANNOTATION_BYTES} encoded bytes"
            )
        return self


class ModelPricing(BaseModel):
    """Model pricing configuration."""

    model_config = ConfigDict(extra="forbid")

    currency: Optional[str] = Field(default="USD", pattern=r"^[A-Z]{3}$")
    prompt_per_1m: Optional[float] = Field(default=0.0, ge=0, allow_inf_nan=False)
    cached_input_per_1m: Optional[float] = Field(
        default=None, ge=0, allow_inf_nan=False
    )
    cache_write_per_1m: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)
    cache_write_1h_per_1m: Optional[float] = Field(
        default=None, ge=0, allow_inf_nan=False
    )
    completion_per_1m: Optional[float] = Field(default=0.0, ge=0, allow_inf_nan=False)


class ProviderReliability(BaseModel):
    """Load balancing, timeouts, retries and endpoint health for one provider
    model, honored the same way by every data plane."""

    model_config = ConfigDict(extra="forbid")

    lb_policy: Literal["round_robin", "least_request"] = "round_robin"
    retry_count: Optional[int] = Field(default=None, ge=0, le=5)
    retry_on: Optional[RetryOn] = None
    consecutive_5xx: int = Field(default=0, ge=0)
    base_ejection_time: str = "30s"
    max_ejection_percent: int = Field(default=50, ge=0, le=100)
    health_check_path: Optional[str] = None
    health_check_interval: str = "10s"
    health_check_timeout: str = "2s"
    connect_timeout: Optional[str] = None
    total_timeout: Optional[str] = None
    idle_timeout: Optional[str] = None
    per_try_timeout: Optional[str] = None
    first_byte_timeout: Optional[str] = Field(
        default=None,
        description="Wait for the first response body byte, so a stalled stream "
        "can still be retried. Only standalone mode honors it.",
    )
    retriable_status_codes: List[Annotated[int, Field(ge=100, le=599)]] = Field(
        default_factory=list
    )
    retry_back_off_base: Optional[str] = None
    retry_back_off_max: Optional[str] = None
    retry_after_max: Optional[str] = None
    retry_budget_percent: Optional[float] = Field(default=None, gt=0, le=100)
    retry_budget_min_concurrency: Optional[int] = Field(default=None, ge=0)

    @field_validator(
        "base_ejection_time",
        "health_check_interval",
        "health_check_timeout",
        "connect_timeout",
        "per_try_timeout",
        "first_byte_timeout",
        "retry_back_off_base",
        "retry_back_off_max",
        "retry_after_max",
    )
    @classmethod
    def _positive_duration(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and parse_duration(value) <= 0:
            raise ValueError("must be a positive duration such as 30s")
        return value

    @field_validator("total_timeout", "idle_timeout")
    @classmethod
    def _duration_or_zero(cls, value: Optional[str]) -> Optional[str]:
        if value is not None:
            parse_duration(value)
        return value

    @model_validator(mode="after")
    def _back_off_bounds(self) -> "ProviderReliability":
        if self.retry_back_off_max is None:
            return self
        base = parse_duration(self.retry_back_off_base or "25ms")
        if parse_duration(self.retry_back_off_max) < base:
            raise ValueError("retry_back_off_max must not be below retry_back_off_base")
        return self

    def retries(self) -> int:
        """retry_count, else the default retries when retry_on is unset too, as
        the Router's ProviderReliability.Retries reads it."""
        if self.retry_count is not None:
            return self.retry_count
        return 0 if self.retry_on else DEFAULT_RETRY_COUNT


class PromptCacheKeepWarm(BaseModel):
    """How the Router keeps a prompt cached while the client runs tools."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(
        default=False,
        description="Read a prompt sent over Anthropic Messages again shortly "
        "before the provider drops it, for as long as the client runs the "
        "tools its answer asked for.",
    )
    max_reads: Optional[int] = Field(
        default=None,
        ge=0,
        le=12,
        description="How many times a prompt is read again after one answer; "
        "omitted or 0, 4.",
    )
    min_prompt_tokens: Optional[int] = Field(
        default=None,
        ge=0,
        description="The smallest cached prompt worth reading again; omitted "
        "or 0, 20000 tokens.",
    )


class ModelPromptCache(BaseModel):
    """How the Router marks prompt-cache breakpoints in the requests it sends
    one provider model, and whether it keeps those prompts cached."""

    model_config = ConfigDict(extra="forbid")

    automatic: bool = Field(
        default=False,
        description="Add breakpoints to a request sent over Anthropic Messages "
        "whose client sent no cache_control: the end of the tools and system "
        "prompt, the end of the conversation, and the end of the previous "
        "user turn.",
    )
    ttl: Optional[Literal["5m", "1h"]] = Field(
        default=None,
        description="How long the provider keeps what the breakpoints mark; "
        "omitted, 5m.",
    )
    keep_warm: Optional[PromptCacheKeepWarm] = Field(
        default=None,
        description="Whether the Router reads a prompt again while the client "
        "runs tools, so the provider still holds it when they end.",
    )


TOKENIZER_BUILTINS = ("o200k_base", "cl100k_base")
_TOKENIZER_HUB_REPO = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9][A-Za-z0-9._-]*)?$"
)
# Each part of a revision starts with a letter or digit, so none climbs out of
# the Hugging Face cache, which keeps a revision under its own name.
_TOKENIZER_HUB_REVISION = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._+-]*(/[A-Za-z0-9][A-Za-z0-9._+-]*)*$"
)


def validate_tokenizer_spec(value: Optional[str]) -> Optional[str]:
    """A tokenizer the Router counts prompts with: a built-in encoding, a
    tokenizer.json path or a Hugging Face repo id, as the Router reads it."""
    if value is None:
        return value
    spec = value.strip()
    if not spec:
        raise ValueError("a tokenizer cannot be empty")
    if (
        spec in TOKENIZER_BUILTINS
        or spec.startswith(("/", "./", "../"))
        or spec.endswith(".json")
    ):
        return value
    repo, _, revision = spec.partition("@")
    if not _TOKENIZER_HUB_REPO.match(repo) or (
        revision and not _TOKENIZER_HUB_REVISION.match(revision)
    ):
        raise ValueError(
            "a tokenizer is a built-in encoding (o200k_base, cl100k_base), "
            "a tokenizer.json path or a Hugging Face repo id"
        )
    return value


class Reasoning(BaseModel):
    """Built-in family reference or inline behavior for a custom model."""

    model_config = ConfigDict(extra="forbid")

    family: Optional[str] = None
    type: Optional[
        Literal[
            "chat_template_kwargs",
            "reasoning_effort",
            "reasoning_mode",
            "top_level_reasoning_effort",
        ]
    ] = None
    parameter: Optional[str] = None
    activation_parameter: Optional[str] = None
    effort_flags: Dict[str, str] = Field(default_factory=dict)
    levels: List[str] = Field(default_factory=list)
    default: Optional[str] = None
    modes: List[Literal["enabled", "disabled", "adaptive"]] = Field(
        default_factory=list
    )
    default_mode: Optional[Literal["enabled", "disabled", "adaptive"]] = None
    disabled: Optional[str] = None

    def _has_inline_fields(self) -> bool:
        return bool(
            self.type
            or self.parameter
            or self.activation_parameter
            or self.effort_flags
            or self.levels
            or self.default
            or self.modes
            or self.default_mode
            or self.disabled
        )

    def _validate_reference_shape(self, inline: bool) -> None:
        if self.family and inline:
            raise ValueError(
                "family and inline reasoning fields are mutually exclusive"
            )
        if not self.family and not inline:
            raise ValueError(
                "reasoning must reference a family or define inline behavior"
            )
        if inline and (not self.type or not self.parameter):
            raise ValueError("inline reasoning requires type and parameter")

    def _validate_activation_parameter(self) -> None:
        if self.activation_parameter:
            if not self.activation_parameter.strip():
                raise ValueError(
                    "inline reasoning activation_parameter cannot be blank"
                )
            if self.activation_parameter == self.parameter:
                raise ValueError(
                    "inline reasoning activation_parameter must differ from parameter"
                )
            if self.type != "reasoning_effort":
                raise ValueError(
                    "inline reasoning activation_parameter requires reasoning_effort type"
                )

    def _validate_effort_flags(self) -> None:
        if self.effort_flags:
            if self.type != "reasoning_effort":
                raise ValueError(
                    "inline reasoning effort_flags requires reasoning_effort type"
                )
            if not self.activation_parameter:
                raise ValueError(
                    "inline reasoning effort_flags requires activation_parameter"
                )
            if any(effort not in self.levels for effort in self.effort_flags):
                raise ValueError(
                    "inline reasoning effort_flags keys must be listed in levels"
                )
            parameters = list(self.effort_flags.values())
            if any(not parameter.strip() for parameter in parameters):
                raise ValueError("inline reasoning effort_flags values cannot be blank")
            if len(parameters) != len(set(parameters)):
                raise ValueError("inline reasoning effort_flags values must be unique")
            if self.parameter in parameters or self.activation_parameter in parameters:
                raise ValueError(
                    "inline reasoning effort_flags values must differ from parameter and activation_parameter"
                )
            active_levels = [level for level in self.levels if level != self.disabled]
            if len(active_levels) - len(self.effort_flags) > 1:
                raise ValueError(
                    "inline reasoning effort_flags cannot leave multiple levels indistinguishable by omission"
                )

    def _validate_effort_levels(self) -> None:
        if self.levels and self.default is not None and self.default not in self.levels:
            raise ValueError("inline reasoning default must be listed in levels")
        if (
            self.type
            in {
                "reasoning_effort",
                "top_level_reasoning_effort",
            }
            and not self.levels
        ):
            raise ValueError("inline effort-based reasoning requires levels")
        # Operator-authored families may omit the mode contract entirely. This
        # keeps the user-facing custom-model form small for the common cases
        # where a boolean activation flag or an effort value already describes
        # the complete wire behavior. Built-in families are validated strictly
        # by the catalog generator.

    def _validate_modes(self) -> None:
        if not self.modes and self.default_mode is not None:
            raise ValueError(
                "inline reasoning modes are required when default_mode is set"
            )
        if self.modes and self.default_mode is None:
            raise ValueError(
                "inline reasoning default_mode is required when modes are set"
            )
        if self.default_mode is not None and self.default_mode not in self.modes:
            raise ValueError("inline reasoning default_mode must be listed in modes")
        if self.disabled and self.modes and "disabled" not in self.modes:
            raise ValueError("inline reasoning disabled value requires disabled mode")

    @model_validator(mode="after")
    def validate_shape(self):
        inline = self._has_inline_fields()
        self._validate_reference_shape(inline)
        if not inline:
            return self
        self._validate_activation_parameter()
        self._validate_effort_flags()
        self._validate_effort_levels()
        self._validate_modes()
        return self


class LoRAAdapter(BaseModel):
    """LoRA adapter metadata exposed under providers.models[].loras."""

    name: str
    description: Optional[str] = None


class EvaluationRecord(BaseModel):
    """Small operator-authored benchmark result linked to one model card."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(min_length=1)
    benchmark: str = Field(
        min_length=1,
        pattern=r"^[a-z0-9][a-z0-9._-]*(?:/[a-z0-9][a-z0-9._-]*)+@[0-9]+(?:\.[0-9]+\.[0-9]+)?$",
    )
    benchmark_profile: Optional[str] = None
    reasoning_effort: Optional[str] = None
    metrics: Dict[str, float]
    source: Optional[str] = None
    measured_at: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("measured_at", mode="before")
    @classmethod
    def normalize_measured_at(cls, value: Any) -> Any:
        # YAML reads an unquoted 2026-09-09 as a date; the Router keeps its text.
        return value.isoformat() if isinstance(value, date) else value

    @model_validator(mode="after")
    def validate_measurement(self):
        if not self.metrics:
            raise ValueError("metrics cannot be empty")
        if any(
            not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", key) or not math.isfinite(value)
            for key, value in self.metrics.items()
        ):
            raise ValueError("metrics must contain named finite numbers")
        if any(
            isinstance(value, (dict, list, tuple, set))
            or (isinstance(value, float) and not math.isfinite(value))
            for value in self.metadata.values()
        ):
            raise ValueError("metadata values must be scalar")
        if any(not key.strip() for key in self.metadata):
            raise ValueError("metadata keys cannot be empty")
        if self.measured_at:
            try:
                if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", self.measured_at):
                    raise ValueError
                date.fromisoformat(self.measured_at)
            except ValueError as error:
                raise ValueError("measured_at must use YYYY-MM-DD") from error
        return self


EVALUATION_RESOURCE_ID_PATTERN = (
    r"^[a-z0-9][a-z0-9._-]*(?:/[a-z0-9][a-z0-9._-]*)+" r"@[0-9]+(?:\.[0-9]+\.[0-9]+)?$"
)


class EvaluationBenchmarkProfile(BaseModel):
    """One reproducible execution profile for an operator benchmark."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    display_name: str = Field(min_length=1)
    description: str = Field(min_length=1)


class EvaluationNormalizationPoint(BaseModel):
    """One point in a piecewise-linear metric normalization."""

    model_config = ConfigDict(extra="forbid")

    input: float
    output: float = Field(ge=0, le=1)


class EvaluationNormalization(BaseModel):
    """Maps one benchmark metric onto the common [0, 1] utility scale."""

    model_config = ConfigDict(extra="forbid")

    type: Literal[
        "identity",
        "one_minus",
        "linear_clamp",
        "piecewise_linear",
        "logistic",
        "lookup",
    ] = "identity"
    min: Optional[float] = None
    max: Optional[float] = None
    k: Optional[float] = None
    x0: Optional[float] = None
    points: List[EvaluationNormalizationPoint] = Field(default_factory=list)
    values: Dict[str, float] = Field(default_factory=dict)


class EvaluationBenchmarkMetric(BaseModel):
    """Metric semantics owned by a versioned benchmark definition."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, pattern=r"^[a-z0-9][a-z0-9._-]*$")
    unit: str = Field(min_length=1)
    direction: Literal["higher_is_better", "lower_is_better"]
    range: List[float] = Field(min_length=2, max_length=2)
    normalization: Optional[EvaluationNormalization] = None

    @field_validator("range")
    @classmethod
    def validate_range(cls, value: List[float]) -> List[float]:
        if any(not math.isfinite(item) for item in value) or value[0] >= value[1]:
            raise ValueError("range must contain two finite increasing values")
        return value


class EvaluationBenchmarkDefinition(BaseModel):
    """Operator-owned, namespaced benchmark contract."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=EVALUATION_RESOURCE_ID_PATTERN)
    display_name: str = Field(min_length=1)
    domain: str = Field(min_length=1)
    tags: List[str] = Field(default_factory=list)
    source: Optional[str] = None
    default_profile: str = Field(min_length=1)
    profiles: List[EvaluationBenchmarkProfile] = Field(min_length=1)
    metrics: List[EvaluationBenchmarkMetric] = Field(min_length=1)


class EvaluationMissingPolicy(BaseModel):
    """Completeness policy for a custom capability or aggregate index."""

    model_config = ConfigDict(extra="forbid")

    policy: Literal["require_all", "reported_only", "require_coverage"]
    minimum: Optional[float] = Field(default=None, gt=0, le=1)


class EvaluationIndexComponent(BaseModel):
    """One benchmark metric or nested index in an index DAG."""

    model_config = ConfigDict(extra="forbid")

    benchmark: Optional[str] = None
    metric: Optional[str] = None
    benchmark_profile: Optional[str] = None
    benchmark_profiles: List[str] = Field(default_factory=list)
    index: Optional[str] = None
    weight: float = Field(gt=0)
    normalization: EvaluationNormalization = Field(
        default_factory=EvaluationNormalization
    )

    @model_validator(mode="after")
    def validate_reference(self):
        if (self.metric is None) == (self.index is None):
            raise ValueError("component must reference exactly one metric or index")
        return self


class EvaluationIndexDefinition(BaseModel):
    """Operator-owned, versioned capability or aggregate index."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=EVALUATION_RESOURCE_ID_PATTERN)
    display_name: str = Field(min_length=1)
    description: Optional[str] = None
    methodology: Optional[str] = None
    aggregation: Literal["weighted_mean"]
    scale: List[float] = Field(min_length=2, max_length=2)
    missing: EvaluationMissingPolicy
    domains: Dict[str, float] = Field(default_factory=dict)
    components: List[EvaluationIndexComponent] = Field(min_length=1)


class Evaluation(BaseModel):
    """Unified benchmark definitions, index DAGs, and model measurements."""

    model_config = ConfigDict(extra="forbid")

    calibrations: List[CalibrationArtifact] = Field(default_factory=list)
    benchmarks: List[EvaluationBenchmarkDefinition] = Field(default_factory=list)
    indices: List[EvaluationIndexDefinition] = Field(default_factory=list)
    records: List[EvaluationRecord] = Field(default_factory=list)


class RoutingModelPresentation(BaseModel):
    """Optional product presentation for a handwritten model card."""

    model_config = ConfigDict(extra="forbid")

    logo: str
    monogram: str
    monochrome: bool = False


class RoutingModelDistribution(BaseModel):
    """Distribution metadata for a handwritten physical or virtual model."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["open_weights", "proprietary_api", "router_recipe"]
    source: str
    license: Optional[str] = None


class ModelFacts(BaseModel):
    """What routing reads about a model: a handwritten card, or an explicit
    overlay of its built-in card."""

    model_config = ConfigDict(extra="forbid")

    display_name: Optional[str] = None
    publisher: Optional[str] = None
    presentation: Optional[RoutingModelPresentation] = None
    distribution: Optional[RoutingModelDistribution] = None
    family: Optional[str] = None
    revision: Optional[str] = None
    released_at: Optional[str] = None
    knowledge_cutoff: Optional[str] = None
    lifecycle: Optional[str] = None
    param_size: Optional[str] = None
    context_window_size: Optional[int] = Field(default=None, ge=1)
    max_output_tokens: Optional[int] = Field(default=None, ge=1)
    description: Optional[str] = None
    capabilities: Optional[List[str]] = None
    loras: Optional[List[LoRAAdapter]] = None
    tags: Optional[List[str]] = None
    modalities: Optional[Dict[str, List[str]]] = None

    @field_validator("released_at", "knowledge_cutoff", mode="before")
    @classmethod
    def normalize_date_metadata(cls, value: Any) -> Any:
        if isinstance(value, (date, datetime)):
            return value.isoformat()
        return value


MODEL_FACT_FIELDS = tuple(ModelFacts.model_fields)


class Model(ModelFacts):
    """A providers.models[] entry: its transport, and the facts routing reads
    about it."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    name: str
    catalog: Optional[str] = None
    reasoning: Optional[Reasoning] = None
    provider_model_id: Optional[str] = None
    deployment: Optional[str] = None
    backend_refs: List["BackendRef"] = Field(default_factory=list)
    pricing: Optional[ModelPricing] = None
    reliability: Optional[ProviderReliability] = None
    api_format: Optional[str] = Field(
        default=None,
        description="The API the model's backends serve: chat_completions "
        "(the default), responses, messages, images, image_edits, speech or "
        "systemone; openai and anthropic are aliases of chat_completions and messages.",
    )
    schema_: Optional[str] = Field(
        default=None,
        alias="schema",
        description="The version of that API the backends speak; omitted, the "
        "API's default (systemone/0.2 for systemone).",
    )
    external_model_ids: Optional[Dict[str, str]] = None
    unsupported_capabilities: Optional[List[str]] = Field(
        default=None,
        description="Request capabilities the model's backends reject: optional "
        "sampling controls (sampling_seed, sampling_top_k, sampling_penalties, "
        "repetition_penalty, sampling_min_p, sampling_logit_bias) and options no "
        "answer depends on (end_user_id, participant_names, request_metadata, "
        "request_storage, prompt_cache_key, prompt_cache_retention, cache_isolation, "
        "text_verbosity, chat_template_kwargs), which the Router leaves out of this "
        "model's requests, or developer_role.",
    )
    reasoning_history: Optional[Literal["accepted", "refused", "required"]] = Field(
        default=None,
        description="What the model's Chat Completions backends do with the "
        "reasoning of earlier replies in reasoning_content: accepted, refused "
        "or required; omitted, the provider's catalog entry says it, else accepted.",
    )
    system_messages: Optional[Literal["anywhere", "first"]] = Field(
        default=None,
        description="What the model's Chat Completions and Responses backends do "
        "with a system message that is not the first message: anywhere follows it "
        "where it stands, first reads one system message alone; omitted, the "
        "provider's catalog entry says it, else messages[].role in "
        "allow_lossy_translation decides.",
    )
    reasoning_efforts: Optional[
        List[Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]]
    ] = Field(
        default=None,
        description="The efforts the model's backends take when they refuse any "
        "other: the Router sends the one nearest to what a client or a decision "
        "asks for, the higher of two, and the lowest for none. It needs no reasoning "
        "family.",
    )
    sealed_reasoning: Optional[List[Literal["messages", "chat", "responses"]]] = Field(
        default=None,
        description="The client APIs whose clients carry the model's reasoning for "
        "it, sealed in a field that they send back as they got it, so that the model "
        "has it in the next step of a tool loop: messages for a GPT, chat for a GPT "
        "or a Claude, responses for a Claude or an open model. Omitted, none does.",
    )
    max_tools: Optional[int] = Field(
        default=None,
        ge=0,
        description="The most tools the model's backends accept in one "
        "request, such as 512 for Gemini on Vertex AI. Auto routing passes the "
        "model over for a request that declares more; unset, "
        "global.router.max_tools_per_request bounds it.",
    )
    tokenizer: Optional[str] = Field(
        default=None,
        description="Counts the model's prompts for the context window check: "
        "a Hugging Face repo id ([org/]name[@revision]), whose tokenizer.json "
        "the Router downloads beside its models, a built-in encoding "
        "(o200k_base, cl100k_base), or a path to a tokenizer.json. Omitted, it "
        "is the repo the model comes from, if any; else "
        "global.router.context_window.proxy_tokenizer counts.",
    )
    prompt_cache: Optional[ModelPromptCache] = Field(
        default=None,
        description="How the Router marks prompt-cache breakpoints in the "
        "requests it sends the model.",
    )

    @field_validator("api_format")
    @classmethod
    def canonical_api_format(cls, value):
        return None if value is None else canonical_api(value)

    @field_validator("tokenizer")
    @classmethod
    def _tokenizer_spec(cls, value):
        return validate_tokenizer_spec(value)

    @model_validator(mode="after")
    def validate_schema(self):
        if self.schema_ is not None:
            if self.deployment:
                raise ValueError(
                    "schema: a model on a deployment speaks that deployment's API; "
                    "schema applies to a model its backend_refs reach"
                )
            upstream_schema(self.api_format or "chat_completions", self.schema_)
        return self

    def declares_facts(self) -> bool:
        return any(getattr(self, field) is not None for field in MODEL_FACT_FIELDS)

    def states_only_facts(self) -> bool:
        """A name and facts, and no transport: a model routing reads about,
        which the Router does not serve."""
        transport = self.model_dump(exclude_none=True, exclude_defaults=True)
        for field in ("name", *MODEL_FACT_FIELDS):
            transport.pop(field, None)
        return not transport


class ReasoningFamily(BaseModel):
    """Reasoning family configuration."""

    type: str
    parameter: str
    activation_parameter: Optional[str] = None
    effort_flags: Dict[str, str] = Field(default_factory=dict)
    levels: List[str] = Field(default_factory=list)
    default: Optional[str] = None
    modes: List[Literal["enabled", "disabled", "adaptive"]]
    default_mode: Literal["enabled", "disabled", "adaptive"]
    disabled: Optional[str] = None


# Backend ref settings the Router removed; mirrors removedBackendRefFields in
# src/semantic-router/pkg/config/removed_backend_ref_fields.go.
REMOVED_BACKEND_REF_FIELDS = ("compat_gateway", "openai_compat_gateway")


class BackendAuth(BaseModel):
    """A backend's credential: the mode (delegated sends the requesting user's
    credential instead of a key, caller the client's own provider login), the
    header (the provider's own when unset), the prefix ("" sends the bare key)
    and the key's environment variable or owner-only file, which the Router
    reads at every load."""

    model_config = ConfigDict(extra="forbid")

    credential: Optional[Literal["delegated", "caller"]] = None
    header: Optional[str] = None
    prefix: Optional[str] = None
    api_key_env: Optional[str] = None
    api_key_file: Optional[str] = None

    @field_validator("api_key_file")
    @classmethod
    def absolute_key_file(cls, value: Optional[str]) -> Optional[str]:
        if value and not os.path.isabs(value):
            raise ValueError("auth.api_key_file must be an absolute path")
        return value


class BackendTLS(BaseModel):
    """How Envoy and the Router verify an https backend, as a deployment's tls
    block does: ca_file replaces the system roots, server_name the endpoint's
    host, and cert_file with key_file present a client certificate."""

    model_config = ConfigDict(extra="forbid")

    ca_file: Optional[str] = None
    server_name: Optional[str] = None
    cert_file: Optional[str] = None
    key_file: Optional[str] = None
    insecure_skip_verify: bool = False

    @model_validator(mode="after")
    def validate_shape(self):
        if self.insecure_skip_verify:
            raise ValueError(
                "tls.insecure_skip_verify applies to global.model_catalog.deployments; "
                "Envoy and the Router always verify a chat backend, so name its CA "
                "in tls.ca_file"
            )
        for field in ("ca_file", "cert_file", "key_file"):
            path = getattr(self, field)
            if path and not os.path.isabs(path):
                raise ValueError(f"tls.{field} must be an absolute path")
        if bool(self.cert_file) != bool(self.key_file):
            raise ValueError("tls.cert_file and tls.key_file go together")
        server_name = self.server_name or ""
        if server_name != server_name.strip() or any(c in server_name for c in "/: "):
            raise ValueError("tls.server_name must be a host name")
        return self


class BackendRef(BaseModel):
    """Inline backend access details carried under providers.models[].backend_refs.

    A backend connects as a deployment does: endpoint (host:port with protocol,
    or a full URL), auth, headers and tls.
    """

    model_config = ConfigDict(extra="forbid")

    name: Optional[str] = None
    endpoint: Optional[str] = None
    protocol: str = "http"
    weight: int = Field(default=1, ge=0)
    provider: str = "vllm"
    auth: Optional[BackendAuth] = None
    headers: Optional[Dict[str, str]] = None
    api_version: Optional[str] = None
    chat_path: Optional[str] = None
    api_key: Optional[str] = None
    tls: Optional[BackendTLS] = None

    @model_validator(mode="before")
    @classmethod
    def reject_removed_fields(cls, data):
        # Every backend now accepts response fields its api_format does not
        # define, so the opt-ins are gone; name them instead of reporting a
        # generic extra field, as the Router does.
        if isinstance(data, dict):
            if "trusted_gateway" in data:
                raise ValueError(
                    "trusted_gateway was removed; write auth: {credential: delegated}"
                )
            for field in REMOVED_BACKEND_REF_FIELDS:
                if field in data:
                    raise ValueError(
                        f"{field} was removed; gateway response fields are "
                        "accepted by default, so delete it"
                    )
        return data

    def resolve_api_key(self) -> Optional[str]:
        if self.api_key:
            return self.api_key
        if self.auth is not None and self.auth.api_key_env:
            return os.getenv(self.auth.api_key_env)
        return None


class ProviderDefaultsTLS(BaseModel):
    """The CA bundle of every https backend whose own tls names none. Like a
    backend's ca_file it replaces the system roots."""

    model_config = ConfigDict(extra="forbid")

    ca_file: str = Field(min_length=1)

    @field_validator("ca_file")
    @classmethod
    def absolute_path(cls, value: str) -> str:
        if not os.path.isabs(value):
            raise ValueError("tls.ca_file must be an absolute path")
        return value


class ProviderDefaults(BaseModel):
    """Provider-wide defaults that should not be mixed into per-model access bindings."""

    model_config = ConfigDict(extra="forbid")

    model: Optional[str] = None
    reasoning_effort: Optional[str] = None
    # A request that states no reasoning preference and sets a smaller output
    # limit runs with reasoning off; 0 or unset turns the rule off.
    reasoning_min_output_tokens: Optional[int] = Field(default=None, ge=0)
    tls: Optional[ProviderDefaultsTLS] = None


class Providers(BaseModel):
    """Provider configuration."""

    model_config = ConfigDict(extra="forbid")

    defaults: ProviderDefaults = Field(default_factory=ProviderDefaults)
    models: List[Model] = Field(default_factory=list)

    @property
    def default_model(self) -> Optional[str]:
        return self.defaults.model

    @property
    def default_reasoning_effort(self) -> Optional[str]:
        return self.defaults.reasoning_effort


class ModelBinding(BaseModel):
    """The deployment that answers one shared-answer signal, globally or in one recipe.

    A binding is written as the deployment's name (`pii: local-vela`) or as
    {deployment: local-vela}; the signal decides the question and the
    deployment's provider how it is asked. A rule that asks its own question
    names its deployment on the rule.
    """

    model_config = ConfigDict(extra="forbid")

    deployment: str

    @model_validator(mode="before")
    @classmethod
    def read_deployment_name(cls, value):
        if isinstance(value, str):
            return {"deployment": value.strip()}
        return value

    @model_serializer(mode="plain")
    def write_deployment_name(self):
        return self.deployment


class CandidateRequirements(BaseModel):
    """Recipe candidate constraints; input token accounting remains estimated."""

    model_config = ConfigDict(extra="forbid")

    capabilities: Optional[Literal["declared"]] = None
    context: Optional[Literal["known_limits"]] = None


class EntrypointTarget(BaseModel):
    """Weighted target recipe inside a chat entrypoint."""

    model_config = ConfigDict(extra="forbid")

    recipe: str = Field(min_length=1)
    weight: int = Field(gt=0)

    @field_validator("recipe")
    @classmethod
    def normalize_target_recipe(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("recipe must not be empty")
        return normalized


class EntrypointClientAuth(BaseModel):
    """Client key references carried by configuration tools."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    type: Literal["bearer_api_key"]
    api_key_envs: List[StrictStr] = Field(min_length=1, strict=True)

    @field_validator("api_key_envs")
    @classmethod
    def validate_key_env_names(cls, names: list[str]) -> list[str]:
        if any(not valid_entrypoint_key_env_name(name) for name in names):
            raise ValueError("api_key_envs entries must be environment variable names")
        if len(set(names)) != len(names):
            raise ValueError("api_key_envs entries must be distinct")
        return names


class Entrypoint(BaseModel):
    """Request-facing virtual model names mapped to one routing recipe or weighted targets."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    api: Literal["chat", "systemone"] | None = None
    model_names: List[str] = Field(min_length=1)
    recipe: Optional[str] = Field(default=None, min_length=1)
    targets: Optional[List[EntrypointTarget]] = None
    client_auth: EntrypointClientAuth | None = None
    default: Optional[bool] = None
    review_model: Optional[str] = Field(default=None, min_length=1)
    memory_model: Optional[str] = Field(default=None, min_length=1)
    # Replaces global.router.allow_lossy_translation for this entrypoint; an
    # empty list accepts no loss. The Router validates the entries.
    allow_lossy_translation: Optional[List[str]] = None

    @field_validator("model_names", mode="before")
    @classmethod
    def normalize_model_names(cls, value):
        if not isinstance(value, list):
            return value
        if any(not isinstance(item, str) for item in value):
            raise ValueError("model_names entries must be strings")
        normalized = list(dict.fromkeys(item.strip() for item in value if item.strip()))
        if not normalized:
            raise ValueError("model_names must contain at least one non-empty name")
        return normalized

    @field_validator("recipe", "review_model", "memory_model")
    @classmethod
    def normalize_recipe(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        if not normalized:
            raise ValueError(f"{info.field_name} must not be empty")
        return normalized

    @model_validator(mode="after")
    def validate_recipe_or_targets(self) -> "Entrypoint":
        if self.targets is not None and len(self.targets) == 0:
            raise ValueError("targets must not be empty")
        has_recipe = self.recipe is not None
        has_targets = self.targets is not None
        if has_recipe and has_targets:
            raise ValueError("cannot set both recipe and targets")
        if not has_recipe and not has_targets:
            raise ValueError("recipe or targets must be set")
        if has_targets:
            if self.api == "systemone":
                raise ValueError("only chat entrypoints support weighted targets")
            seen: set[str] = set()
            for target in self.targets or []:
                if target.recipe in seen:
                    raise ValueError(f"duplicate target recipe '{target.recipe}'")
                seen.add(target.recipe)
        return self

    @property
    def primary_recipe(self) -> Optional[str]:
        if self.targets:
            return self.targets[0].recipe
        return self.recipe

    @property
    def target_recipes(self) -> List[str]:
        if self.targets:
            return [target.recipe for target in self.targets]
        if self.recipe:
            return [self.recipe]
        return []


class Recipe(BaseModel):
    """A routing profile: its signals, projections, decisions and policy. The
    shared model catalog is providers.models."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    description: Optional[str] = None
    model_bindings: Dict[str, ModelBinding] = Field(default_factory=dict)
    plugins: Optional[List[PluginConfig]] = None
    candidate_requirements: Optional[CandidateRequirements] = None
    signals: Signals = Field(default_factory=Signals)
    projections: Projections = Field(default_factory=Projections)
    decisions: List[Decision] = Field(default_factory=list)
    strategy: Optional[RoutingStrategy] = None
    fallback: Optional[FallbackPolicy] = None

    @field_validator("name")
    @classmethod
    def normalize_name(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("name must not be empty")
        return normalized


class UserConfig(BaseModel):
    """Canonical v0.5 user configuration."""

    model_config = ConfigDict(
        populate_by_name=True, extra="forbid", hide_input_in_errors=True
    )

    version: str
    listeners: List[Listener] = Field(default_factory=list)
    providers: Providers = Field(default_factory=Providers)
    evaluation: Optional[Evaluation] = None
    recipes: List[Recipe] = Field(default_factory=list)
    entrypoints: List[Entrypoint] = Field(default_factory=list)
    global_: Optional[Dict[str, Any]] = Field(default=None, alias="global")
    setup: Optional[Dict[str, Any]] = None

    @field_validator("listeners")
    @classmethod
    def unique_listener_names(cls, listeners):
        names = set()
        for listener in listeners:
            if listener.name in names:
                raise ValueError(
                    f"listener '{listener.name}' is defined twice; "
                    "give each listener its own name"
                )
            names.add(listener.name)
        return listeners

    @field_validator("global_")
    @classmethod
    def validate_routing_mode(cls, value):
        router = (value or {}).get("router") or {}
        for field in ("enabled", "entrypoints_only"):
            if field in router and not isinstance(router[field], bool):
                raise ValueError(f"global.router.{field} must be a boolean")
        return value

    @property
    def routing_enabled(self) -> bool:
        router = (self.global_ or {}).get("router") or {}
        return router.get("enabled", True)

    @property
    def default_recipe(self) -> Recipe:
        """The only recipe, or the one the entrypoint marked default maps; an
        empty recipe named default without either."""
        if len(self.recipes) == 1:
            return self.recipes[0]
        for entrypoint in self.entrypoints:
            if entrypoint.default:
                primary = entrypoint.primary_recipe
                for recipe in self.recipes:
                    if recipe.name == primary:
                        return recipe
        for recipe in self.recipes:
            if recipe.name == DEFAULT_RECIPE_NAME:
                return recipe
        return Recipe(name=DEFAULT_RECIPE_NAME)

    @property
    def signals(self) -> Signals:
        return self.default_recipe.signals

    @property
    def decisions(self) -> List[Decision]:
        return self.default_recipe.decisions


# Resolve forward references for recursive condition trees.
Condition.model_rebuild()
Model.model_rebuild()
