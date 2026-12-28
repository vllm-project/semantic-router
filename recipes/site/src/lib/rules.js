// A routing decision's rule in words, and the group the recipe diagram draws it in. Pure, so the
// static HTML and the client agree.

// The groups, top to bottom in the diagram. A decision's group comes from its rule: a ladder move,
// a harness call (agent signal), a private cue, a picture, else System One's role reading.
export const GROUPS = [
  { id: "private", title: "Private" },
  { id: "plan", title: "Plan" },
  { id: "review", title: "Review" },
  { id: "implement", title: "Implement" },
  { id: "ask", title: "Ask" },
  { id: "pictures", title: "Pictures" },
  { id: "moves", title: "Session moves" },
  { id: "harness", title: "Harness calls" },
  { id: "other", title: "Other" },
];

const ROLE_GROUPS = { plan: "plan", judge: "review", work: "implement", ask: "ask" };
const NAME_GROUPS = [
  [/^private/, "private"], [/^plan/, "plan"], [/^review/, "review"], [/^implement/, "implement"],
  [/^quick/, "ask"], [/^pictures/, "pictures"], [/^(titles|housekeeping)/, "harness"],
];

// The conditions a rule requires (not those under a NOT).
function required(node, out = []) {
  if (!node) return out;
  if (node.operator === "NOT") return out;
  if (node.type) out.push(node);
  for (const c of node.conditions || []) required(c, out);
  return out;
}

export function groupOf(decision) {
  if (decision.move) return "moves";
  const conds = required(decision.rules);
  if (conds.some((c) => c.type === "agent")) return "harness";
  if (conds.some((c) => (c.type === "systemone" || c.type === "keyword") && /private/.test(c.name))) return "private";
  if (conds.some((c) => c.type === "input_modality")) return "pictures";
  const role = conds.find((c) => c.type === "systemone" && c.name === "role" && c.label)?.label;
  if (ROLE_GROUPS[role]) return ROLE_GROUPS[role];
  return NAME_GROUPS.find(([re]) => re.test(decision.name))?.[1] || "other";
}

export const MOVES = {
  up: "one step up the ladder, the effort first",
  down: "one step down the ladder, the effort first",
  keep: "the session's model and effort",
  next_model: "the next model on the session's step",
};

const RELATION = { continue: "continues the task", reask: "asks again", shift: "changes topic", return: "returns to an earlier task" };
const FEEDBACK = { WRONG_ANSWER: "says the last answer was wrong", WANT_DIFFERENT: "wants another approach", NEED_CLARIFICATION: "asks for a clarification" };
const CUES = {
  "cue-satisfied": "approves the last answer or says go on",
  "cue-wrong": "says it's wrong",
  "cue-side": "says it's a side question",
  "cue-speed": "asks for speed",
  "cue-reask": "asks for the last answer again",
};
const SYSTEMONE = { "role-change": "the kind of work changes", "same-kind": "the same kind of work goes on", private: "System One reads it as private" };
const CLASSES = { auxiliary: "a harness's title call", compaction: "a harness's compaction" };

function either(words) {
  return words.length > 1 ? `${words.slice(0, -1).join(", ")} or ${words.at(-1)}` : words[0];
}

// signals: the recipe policy's `signals` block, keyed by kind (keywords, agent, context, ...).
function conditionText(c, signals = {}) {
  const def = (kind) => (signals[kind] || []).find((s) => s.name === c.name) || {};
  switch (c.type) {
    case "systemone":
      return c.label ? `${c.name.replace(/-/g, " ")} is ${c.label}` : SYSTEMONE[c.name] || c.name.replace(/-/g, " ");
    case "keyword":
      return CUES[c.name] || (c.name === "private-cue" ? "says it's private" : `matches ${c.name}`);
    case "agent": {
      const classes = def("agent").request_classes || [];
      return classes.length ? either(classes.map((k) => CLASSES[k] || `a harness's ${k} call`)) : "a harness call";
    }
    case "context": {
      const d = def("context");
      return d.max_tokens ? `under ${d.max_tokens} tokens of context` : "its context size";
    }
    case "input_modality":
      return "with an image";
    case "user_feedback":
      return either((def("user_feedbacks").labels || []).map((l) => FEEDBACK[l] || l.toLowerCase())) || "feedback";
    case "turn_relation":
      return either((def("turn_relation").labels || []).map((l) => RELATION[l] || l)) || "the turn's relation";
    default:
      return c.name || c.type;
  }
}

function series(parts, word) {
  return parts.length > 2 ? `${parts.slice(0, -1).join(", ")} ${word} ${parts.at(-1)}` : parts.join(` ${word} `);
}

function nodeText(node, signals, top) {
  if (node.type) return conditionText(node, signals);
  const kids = node.conditions || [];
  if (node.operator === "NOT") {
    if (kids.length === 1 && kids[0].type === "input_modality") return "without an image";
    return `not ${series(kids.map((c) => nodeText(c, signals, false)), "and")}`;
  }
  const parts = kids.map((c) => nodeText(c, signals, false));
  const joined = series(parts, node.operator === "OR" ? "or" : "and");
  return top || parts.length < 2 ? joined : `(${joined})`;
}

export function ruleText(rules, signals) {
  if (!rules || !(rules.conditions || []).length) return "anything no other decision takes";
  const text = nodeText(rules, signals, true);
  return text.charAt(0).toUpperCase() + text.slice(1);
}
