# =============================================================================
# SIGNALS
# =============================================================================

# =============================================================================
# ROUTES
# =============================================================================

# =============================================================================
# ENTRYPOINTS
# =============================================================================

ENTRYPOINT {
  model_names: ["vllm-sr/software-engineering", "vllm-sr/auto"]
  recipe: "software-engineering"
  reasoning_effort_policy: "always"
  default: true
}

# =============================================================================
# RECIPE software-engineering
# =============================================================================

RECIPE software-engineering (description = "Plans and reviews go to a strong model, implementation to a general one, and quick questions to the fast or free level. A failed answer moves one step up, effort first, and an agent's tool loop keeps its instruction's model.") {
  # =============================================================================
  # SIGNALS
  # =============================================================================

  SIGNAL keyword cue-satisfied {
    description: "The message opens by approving the last answer or asking to go on, such as \"Looks good.\", \"Good. Continue\", \"Thanks, next\", \"Keep going\", \"好的，继续\" or \"不错，接着写测试\"."
    operator: "OR"
    keywords: ["(?i)\\A[\\s\"“*]*(?:looks good|looks great|lgtm|good|great|nice|perfect|excellent|awesome|thanks|thank you|ok|okay|cool|that works|it works|works|continue|keep going|go on|go ahead|carry on|next)\\b", "\\A[\\s\"“*]*(?:不错|很好|非常好|挺好|没问题|谢谢|多谢|感谢|完美|太好了|收到|没错|继续|接着|下一步)", "\\A[\\s\"“*]*(?:好的|好啊|好吧|好|可以|行|对|嗯)(?:[\\s，,。.!！~～：:；;、]|继续|接着|下一步|现在|然后|再|\\z)"]
    method: "regex"
  }

  SIGNAL keyword cue-wrong {
    description: "The message says the last answer is wrong or broken, or asks for another method; an instruction that only mentions failures, such as \"fix anything that fails\", is not a complaint."
    operator: "OR"
    keywords: ["(?i)\\b(?:that|this|it)(?:'s|’s| is| was)?\\s+(?:all\\s+|completely\\s+|totally\\s+|still\\s+|just\\s+)?(?:wrong|incorrect|not right|not correct|not how|not what (?:i|we) (?:asked|wanted|meant|need(?:ed)?|expected)|not the \\w+ (?:i|we) (?:use|want|wanted|need|asked for))\\b", "(?i)\\b(?:is|are|was|were|looks|seems|still|got (?:it|that|this|them))\\s+(?:all\\s+|completely\\s+|totally\\s+)?(?:wrong|incorrect)\\b", "(?i)\\b(?:isn.?t right|not what (?:i|we) (?:asked|wanted|meant|need(?:ed)?|expected))\\b", "(?i)\\bstill\\s+(?:fails?|failing|failed|broken|crash(?:es|ed|ing)?|errors?|doesn.?t work|does not work|not working|isn.?t working|leaks?)\\b", "(?i)(?:\\A|[.!?;:,]\\s*|\\b(?:but|and|now|yet|however)\\s+)(?:it|this|that|they|these|those|your\\s+\\w+|the\\s+(?:tests?|build|code|script|fix|change|patch|answer|output|result|query|function|solution|program|app|numbers?|totals?|figures|summary|report|email|draft|plan|testbench|simulation))\\s+(?:still\\s+|now\\s+|again\\s+)?(?:fails?|failed|is failing|are failing|crash(?:es|ed)|is crashing|is broken|are broken|was broken|doesn.?t work|does not work|didn.?t work|did not work|isn.?t working|is not working|don.?t work|do not work|leaks?|errors? out)\\b", "(?i)\\A[\\s\"“*]*(?:wrong|incorrect|nope|broken|fails|failed|doesn.?t work|not working|not quite)\\b", "(?i)(?:\\A|[.!?;:]\\s*|\\b(?:please|so|but)\\s+)(?:try again|redo|start over)\\b", "(?i)\\b(?:another|a different|other) (?:approach|way|method|solution)\\b", "(?:不对(?:[\\s，,。.!！~～：:；;]|\\z)|不太对|还是不对|错了|是错的|搞错|弄错|不正确|还是有问题|有问题(?:[，,。.!！：:]|\\z)|还是不行|不行(?:[，,。.!！：:]|\\z)|不是我要的|不是我想要的|不是我要求的|还是没用|没用(?:[，,。.!！]|\\z)|还是不能用|跑不通|跑不起来|还是失败|又失败|还是报错|又报错|还是崩溃|(?:失败|报错|崩溃)了(?:[，,。.!！~～]|\\z)|重新做|重做|再试一次|重新来)", "(?:换个方法|换一种方法|换种方法|换个思路|换一种思路|换个方式|换一种方式|另一种方法|另外一种方法|别的方法|其他方法|用别的办法)"]
    method: "regex"
  }

  SIGNAL keyword cue-side {
    description: "The message says it is a side question on another topic, such as \"Unrelated quick question\", \"Different topic\" or \"顺便问一下\"."
    operator: "OR"
    keywords: ["(?i)\\b(?:unrelated|different topic|separate question|side question|off[- ]topic|by the way|btw)\\b", "(?i)\\A[\\s\"“*]*(?:quick question|random question)\\b", "(?:顺便问|顺便说一下|题外话|另外问一下|换个话题|无关的问题|和这个无关|跟这个无关|插一句|插个问题|随便问一下)"]
    method: "regex"
  }

  SIGNAL keyword cue-speed {
    description: "An explicit ask for speed or less depth, such as \"quickly\", \"just the answer\", \"skip the explanation\", \"快点\" or \"别解释\"; a limit on the answer's length or format, such as \"one line\", \"in 3 bullets\", \"简短点\" or \"一句话\", is not one."
    operator: "OR"
    keywords: ["(?i)\\b(?:quickly|quick answer|just the answer|only the answer|just the name|the name only|faster|hurry|no explanation|skip the explanation)\\b", "(?:快点|快一点|快些|直接给(?:我)?答案|只要答案|只给答案|只要结果(?:就行|就好|$|[。！!，,；;])|不用解释|别解释|不要解释)"]
    method: "regex"
  }

  SIGNAL keyword cue-reask {
    description: "The instruction opens by asking for the last answer again, without saying it is wrong or naming new work."
    operator: "OR"
    keywords: ["(?i)\\A[\\s\"“*]*(?:(?:can|could|would|will) you\\s+)?(?:please,?\\s+)?(?:go (?:through|over) (?:that|it|this)(?: once more| again| one more time)|do (?:that|it|this)(?: once more| again| one more time)|check (?:that|it|this) again|re-?check (?:that|it|this)|take another look|look (?:at (?:that|it|this) )?again|one more time|once more|again)(?:,?\\s*please)?(?:[,.;:!?]|\\s*\\z)", "\\A[\\s\"“*]*(?:请你?|你)?(?:再来一[次遍]|再试一[次遍]|再做一[次遍]|重新(?:检查|看|做|想)一[下遍次]|再(?:检查|看|想|过)一[下遍])吧?(?:[，,。.！!？?；;：:\\s]|\\z)"]
    method: "regex"
  }

  SIGNAL user_feedback feedback-wrong-answer {
    labels: ["WRONG_ANSWER"]
    predicate: { gte: 0.5 }
    input: { history_turns: 1, max_state_bytes: 8000, render: "text" }
  }

  SIGNAL user_feedback feedback-want-different {
    labels: ["WANT_DIFFERENT"]
    predicate: { gte: 0.5 }
    input: { history_turns: 1, max_state_bytes: 8000, render: "text" }
  }

  SIGNAL user_feedback feedback-need-clarification {
    labels: ["NEED_CLARIFICATION"]
    predicate: { gte: 0.5 }
    input: { history_turns: 1, max_state_bytes: 8000, render: "text" }
  }

  SIGNAL turn_relation relation-continue-reask-shift-return {
    labels: ["continue", "reask", "shift", "return"]
    input: { history_turns: 1, max_state_bytes: 8000, render: "text" }
  }

  SIGNAL turn_relation relation-shift-return {
    labels: ["shift", "return"]
    input: { history_turns: 1, max_state_bytes: 8000, render: "text" }
  }

  SIGNAL turn_relation relation-reask {
    labels: ["reask"]
    input: { history_turns: 1, max_state_bytes: 8000, render: "text" }
  }

  SIGNAL turn_relation relation-continue-reask-shift {
    labels: ["continue", "reask", "shift"]
    input: { history_turns: 1, max_state_bytes: 8000, render: "text" }
  }

  SIGNAL turn_relation relation-continue {
    labels: ["continue"]
    input: { history_turns: 1, max_state_bytes: 8000, render: "text" }
  }

  SIGNAL context titles-context {
    description: "Session titles, on the free level"
    min_tokens: "0K"
    max_tokens: "12K"
  }

  SIGNAL context pictures-free-context {
    description: "Simple questions about a picture, on the free level"
    min_tokens: "0K"
    max_tokens: "12K"
  }

  SIGNAL context quick-free-context {
    description: "Quick questions, on the free level"
    min_tokens: "0K"
    max_tokens: "12K"
  }

  SIGNAL input_modality images {
    description: "The request carries an image."
    modality: "image"
  }

  SIGNAL agent titles-agent {
    description: "Session titles, on the free level"
    request_classes: ["auxiliary"]
  }

  SIGNAL agent housekeeping-agent {
    description: "Compactions, on the fast level"
    request_classes: ["compaction"]
  }

  SIGNAL systemone pace {
    description: "Whether the instruction explicitly asks for speed or less depth (faster), for more careful reasoning (deeper), or for neither (normal); a limit on the length or format of the answer is normal."
    question: { choices: [{ description: "an explicit ask for speed or less depth, such as \"quicker\", \"faster\", \"hurry\", \"just the answer\" or \"skip the explanation\"; a limit on the length or format of the answer is not faster, and a quick or short question on another topic is a new task, not faster", key: "faster" }, { description: "no ask for speed or depth: a new task, a continuation, a clarification, feedback on the answer, or a limit on the length or format of the answer, such as \"at most 120 words\", \"shorter\", \"Slack version\" or \"bullet points\"; for example \"Good. Now give me the Slack version: at most 120 words, keeping every fact\" and \"Make it shorter, as bullet points\" are normal, and so is a quick side question on another topic, such as \"Unrelated quick question while I have you: ...? One sentence.\"", key: "normal" }, { description: "an explicit ask for more careful or thorough reasoning on the same task, such as \"think harder\", \"take your time\", \"be more careful\" or \"double-check your reasoning\"; asking for a longer or more detailed answer is not deeper", key: "deeper" }], instructions: "Does the current instruction explicitly ask the assistant for speed or less depth (faster), for more careful reasoning (deeper), or for neither (normal)? A limit on the length or format of the answer, such as a word count, a shorter answer, a Slack version or bullet points, asks for neither. Read the previous instruction and answer, when there are any, only to understand the current instruction.", type: "choice" }
    input: { history_turns: 1, max_state_bytes: 8000, render: "text" }
  }

  SIGNAL systemone role-change {
    description: "The instruction moves to another kind of work than the previous one, such as from a plan to the code, or from the code to a review."
    question: { instructions: "Does the current instruction move to a different kind of work than the previous instruction: from planning or designing to writing the code, from doing the work to reviewing it, or from reviewing to planning? Adding tests, a feature or a fix to work already under way is the same kind of work, not a move.", type: "noul" }
    predicate: { gte: 0.6 }
    input: { history_turns: 1, max_state_bytes: 8000, render: "text" }
  }

  SIGNAL systemone role {
    description: "What the instruction asks for: plan, work, judge or ask."
    question: { choices: [{ description: "Think through how something should be done, before or instead of doing it: discuss, compare or decide approaches, designs, architectures and trade-offs; plan a strategy, a migration, an experiment, a rollout, a schedule or a checklist; or work out the root cause of a hard problem before changing anything. It need not ask for a written plan.", key: "plan" }, { description: "Do the work now: write, change, fix, refactor, run or test code, scripts, configs, documents, emails or translations, including what an agreed plan or design describes; or go on with work already under way.", key: "work" }, { description: "Review, verify or evaluate something that already exists: a code review, a design or a document to check, a proof, results or a contract; or choose between finished options, such as products or offers, and say why.", key: "judge" }, { description: "Ask a quick question, look something up or have something explained: a definition, a fact, a command, a flag, a location, a number or a short explanation.", key: "ask" }], instructions: "What does the current instruction ask the assistant to do? Read the previous instruction and answer, when there are any, only to understand the current instruction.", type: "choice" }
    input: { history_turns: 1, max_state_bytes: 8000, render: "text" }
  }

  SIGNAL systemone same-kind {
    description: "The instruction asks for the same kind of work as the previous one."
    question: { instructions: "Does the current instruction ask for the same kind of work as the previous instruction: both planning, both doing the work, both reviewing, or both asking a question, rather than moving from one kind to another (for example from planning to implementing)?", type: "noul" }
    predicate: { gte: 0.5 }
    input: { history_turns: 1, max_state_bytes: 8000, render: "text" }
  }

  SIGNAL systemone complexity {
    description: "How hard the instruction is: easy, medium or hard."
    question: { choices: [{ description: "straightforward retrieval, rewriting or formatting", key: "easy" }, { description: "several steps of reasoning or a moderate amount of code or analysis", key: "medium" }, { description: "advanced multi-step reasoning or specialized expertise", key: "hard" }], instructions: "How difficult is this request to answer well?", type: "choice" }
    input: { history_turns: 1, max_state_bytes: 8000, render: "text" }
  }

  SIGNAL systemone continuity {
    description: "Whether the instruction continues the previous instruction's task (continues), starts a new subtask toward the same goal (related), goes back to an earlier task (returns:1 to returns:3, by the task's number in the list of earlier tasks), or starts an unrelated task or side question (new)."
    question: { choices: [{ description: "the same task goes on: its next step, part or section, its tests, its docs, a fix or change to what the assistant just did, or a reply to the assistant's question; for example \"Good. Continue with the tests\", \"Now the docs for it\", \"Next section\", \"Use a map instead\", \"Still fails, fix it\" and \"yes, go ahead\" continue the task", key: "continues" }, { description: "a new piece of work toward the same goal, on the same code, document or topic, that is not a step of the previous task; for example, after \"Add a TTL cache module\", \"Now add metrics to the server that uses it\" is related", key: "related" }, { description: "back to a task from before the previous instruction, one the conversation already worked on: the earlier task listed as [1], the most recent, or any earlier task when none are listed; for example \"Back to the cache module: add eviction\" or \"Going back to the parser bug from earlier\"", key: "returns:1" }, { description: "back to the earlier task listed as [2]", key: "returns:2" }, { description: "back to the earlier task listed as [3]", key: "returns:3" }, { description: "an unrelated task, or a question on another topic, even a short one; for example \"Unrelated quick question: what does HTTP 429 mean? One sentence.\" is new; a session's first instruction is new", key: "new" }], instructions: "How does the current instruction relate to the task the previous instruction asked for? It continues that task (continues), starts a new subtask toward the same goal (related), goes back to a task from before the previous instruction (returns:1, returns:2 or returns:3, by that task's number in the list of earlier tasks, and returns:1 when no tasks are listed), or starts an unrelated task or a question on another topic (new). Approval or criticism of the previous answer does not change the task. With no previous instruction, the answer is new. Read the previous instruction and answer only to understand the current instruction.", type: "choice" }
    input: { history_turns: 1, max_state_bytes: 8000, render: "text" }
  }

  SIGNAL systemone feedback {
    description: "What the instruction says about the assistant's previous answer, explicitly (negative-explicit) or by its actions (negative-implicit), or that it approves it (positive) or says nothing about it (neutral)."
    question: { choices: [{ description: "says the previous answer is wrong, broken or not what was asked, such as \"that is wrong\", \"this doesn't work\", \"not what I asked\", \"you broke the build\" or \"try again\"", key: "negative-explicit" }, { description: "shows that the previous answer fell short without saying it is wrong: asks the same thing again, even with nothing new, such as \"go through that once more\", \"one more time\", \"again, please\", \"take another look\" or \"再来一次\"; corrects a detail of it, asks to revert or undo it, or reports that it \"still fails\" or gives the same error; for example \"No, I meant the other file\" and \"Still fails with the same error\" are negative-implicit", key: "negative-implicit" }, { description: "says nothing about the previous answer: a new task, a next step, a question, or a limit on length or format; for example \"Fix anything that fails and make sure it prints PASS\", \"Now add the docs\", \"Make it shorter\" and \"Do the same for the other file\" are neutral", key: "neutral" }, { description: "approves the previous answer, such as \"great\", \"perfect\", \"thanks, that works\" or \"Good. Continue with the tests\"", key: "positive" }], instructions: "What does the current instruction say about the assistant's previous answer? It says the answer is wrong (negative-explicit), shows that the answer fell short without saying so (negative-implicit), approves it (positive), or says nothing about it (neutral). Judge the previous answer only, not the task; words such as \"fails\", \"bug\" or \"broken\" that describe the work to do say nothing about the answer. With no previous answer, the answer is neutral. Read the previous instruction and answer only to understand the current instruction.", type: "choice" }
    input: { history_turns: 1, max_state_bytes: 8000, render: "text" }
  }

  # =============================================================================
  # PLUGINS
  # =============================================================================

  PLUGIN prompt_cache prompt_cache {}

  PLUGIN request_params request_params {}

  # =============================================================================
  # ROUTES
  # =============================================================================

  ROUTE titles (description = "Session titles, on the free level") {
    PRIORITY 310
    WHEN agent("titles-agent") AND context("titles-context") AND NOT input_modality("images")
    MODEL "google/gemini-3.5-flash-lite" (reasoning = true),
          "anthropic/claude-haiku-5.5" (reasoning = true)
    PLUGIN request_params {
      default_max_tokens: 65536
    }
    PLUGIN prompt_cache {
      enabled: true
    }
  }

  ROUTE housekeeping (description = "Compactions, on the fast level") {
    PRIORITY 300
    WHEN agent("housekeeping-agent")
    MODEL "anthropic/claude-haiku-5.5" (reasoning = true),
          "google/gemini-3.8-flash" (reasoning = true)
    PLUGIN request_params {
      default_max_tokens: 65536
    }
    PLUGIN prompt_cache {
      enabled: true
    }
  }

  ROUTE escalate (description = "The last answer was wrong: one step up, the effort first", on_unknown = "no_match") {
    PRIORITY 290
    WHEN user_feedback("feedback-wrong-answer") AND turn_relation("relation-continue-reask-shift-return")
    MODEL "google/gemini-3.5-flash-lite" (reasoning = true),
          "anthropic/claude-haiku-5.5" (reasoning = true, rung = 1),
          "google/gemini-3.8-flash" (reasoning = true, rung = 1),
          "anthropic/claude-sonnet-5.5" (reasoning = true, effort = "high", rung = 2),
          "google/gemini-4-hydrogen" (reasoning = true, effort = "high", rung = 2),
          "anthropic/claude-opus-5.5" (reasoning = true, effort = "low", rung = 3),
          "google/gemini-4-argon" (reasoning = true, effort = "low", rung = 3),
          "anthropic/claude-opus-5.5" (reasoning = true, effort = "high", rung = 4),
          "google/gemini-4-argon" (reasoning = true, effort = "high", rung = 4),
          "anthropic/claude-fable-5.2" (reasoning = true, effort = "high", rung = 5),
          "openai/gpt-6.2-astra" (reasoning = true, effort = "high", rung = 6),
          "openai/gpt-6.2-astra" (reasoning = true, effort = "xhigh", rung = 7)
    PLUGIN request_params {
      default_max_tokens: 65536
    }
    PLUGIN prompt_cache {
      enabled: true
    }
    RETENTION {
      move: "up"
    }
  }

  ROUTE faster (description = "Faster: one step down, the effort first", on_unknown = "no_match") {
    PRIORITY 280
    WHEN systemone("pace", label: "faster", predicate: { gte: 0.5 })
    MODEL "google/gemini-3.5-flash-lite" (reasoning = true),
          "anthropic/claude-haiku-5.5" (reasoning = true, rung = 1),
          "google/gemini-3.8-flash" (reasoning = true, rung = 1),
          "anthropic/claude-sonnet-5.5" (reasoning = true, effort = "high", rung = 2),
          "google/gemini-4-hydrogen" (reasoning = true, effort = "high", rung = 2),
          "anthropic/claude-opus-5.5" (reasoning = true, effort = "low", rung = 3),
          "google/gemini-4-argon" (reasoning = true, effort = "low", rung = 3),
          "anthropic/claude-opus-5.5" (reasoning = true, effort = "high", rung = 4),
          "google/gemini-4-argon" (reasoning = true, effort = "high", rung = 4),
          "anthropic/claude-fable-5.2" (reasoning = true, effort = "high", rung = 5),
          "openai/gpt-6.2-astra" (reasoning = true, effort = "high", rung = 6),
          "openai/gpt-6.2-astra" (reasoning = true, effort = "xhigh", rung = 7)
    PLUGIN request_params {
      default_max_tokens: 65536
    }
    PLUGIN prompt_cache {
      enabled: true
    }
    RETENTION {
      move: "down"
    }
  }

  ROUTE another-approach (description = "Another approach: the next model", on_unknown = "no_match") {
    PRIORITY 270
    WHEN user_feedback("feedback-want-different") AND turn_relation("relation-continue-reask-shift-return")
    MODEL "google/gemini-3.5-flash-lite" (reasoning = true),
          "anthropic/claude-haiku-5.5" (reasoning = true, rung = 1),
          "google/gemini-3.8-flash" (reasoning = true, rung = 1),
          "anthropic/claude-sonnet-5.5" (reasoning = true, effort = "high", rung = 2),
          "google/gemini-4-hydrogen" (reasoning = true, effort = "high", rung = 2),
          "anthropic/claude-opus-5.5" (reasoning = true, effort = "low", rung = 3),
          "google/gemini-4-argon" (reasoning = true, effort = "low", rung = 3),
          "anthropic/claude-opus-5.5" (reasoning = true, effort = "high", rung = 4),
          "google/gemini-4-argon" (reasoning = true, effort = "high", rung = 4),
          "anthropic/claude-fable-5.2" (reasoning = true, effort = "high", rung = 5),
          "openai/gpt-6.2-astra" (reasoning = true, effort = "high", rung = 6),
          "openai/gpt-6.2-astra" (reasoning = true, effort = "xhigh", rung = 7)
    PLUGIN request_params {
      default_max_tokens: 65536
    }
    PLUGIN prompt_cache {
      enabled: true
    }
    RETENTION {
      move: "next_model"
    }
  }

  ROUTE deeper (description = "Think harder: one step up, the effort first", on_unknown = "no_match") {
    PRIORITY 260
    WHEN systemone("pace", label: "deeper", predicate: { gte: 0.5 })
    MODEL "google/gemini-3.5-flash-lite" (reasoning = true),
          "anthropic/claude-haiku-5.5" (reasoning = true, rung = 1),
          "google/gemini-3.8-flash" (reasoning = true, rung = 1),
          "anthropic/claude-sonnet-5.5" (reasoning = true, effort = "high", rung = 2),
          "google/gemini-4-hydrogen" (reasoning = true, effort = "high", rung = 2),
          "anthropic/claude-opus-5.5" (reasoning = true, effort = "low", rung = 3),
          "google/gemini-4-argon" (reasoning = true, effort = "low", rung = 3),
          "anthropic/claude-opus-5.5" (reasoning = true, effort = "high", rung = 4),
          "google/gemini-4-argon" (reasoning = true, effort = "high", rung = 4),
          "anthropic/claude-fable-5.2" (reasoning = true, effort = "high", rung = 5),
          "openai/gpt-6.2-astra" (reasoning = true, effort = "high", rung = 6),
          "openai/gpt-6.2-astra" (reasoning = true, effort = "xhigh", rung = 7)
    PLUGIN request_params {
      default_max_tokens: 65536
    }
    PLUGIN prompt_cache {
      enabled: true
    }
    RETENTION {
      move: "up"
    }
  }

  ROUTE keep-satisfied (description = "A satisfied or plain continuation of the same task: the same model and effort", on_unknown = "match") {
    PRIORITY 250
    WHEN keyword("cue-satisfied") AND NOT keyword("cue-wrong") AND NOT keyword("cue-side") AND NOT keyword("cue-speed") AND NOT turn_relation("relation-shift-return") AND NOT systemone("role-change")
    MODEL "google/gemini-3.5-flash-lite" (reasoning = true),
          "anthropic/claude-haiku-5.5" (reasoning = true, rung = 1),
          "google/gemini-3.8-flash" (reasoning = true, rung = 1),
          "anthropic/claude-sonnet-5.5" (reasoning = true, effort = "high", rung = 2),
          "google/gemini-4-hydrogen" (reasoning = true, effort = "high", rung = 2),
          "anthropic/claude-opus-5.5" (reasoning = true, effort = "low", rung = 3),
          "google/gemini-4-argon" (reasoning = true, effort = "low", rung = 3),
          "anthropic/claude-opus-5.5" (reasoning = true, effort = "high", rung = 4),
          "google/gemini-4-argon" (reasoning = true, effort = "high", rung = 4),
          "anthropic/claude-fable-5.2" (reasoning = true, effort = "high", rung = 5),
          "openai/gpt-6.2-astra" (reasoning = true, effort = "high", rung = 6),
          "openai/gpt-6.2-astra" (reasoning = true, effort = "xhigh", rung = 7)
    PLUGIN request_params {
      default_max_tokens: 65536
    }
    PLUGIN prompt_cache {
      enabled: true
    }
    RETENTION {
      move: "keep"
    }
  }

  ROUTE escalate-reask (description = "Asked again: one step up", on_unknown = "no_match") {
    PRIORITY 240
    WHEN turn_relation("relation-reask")
    MODEL "google/gemini-3.5-flash-lite" (reasoning = true),
          "anthropic/claude-haiku-5.5" (reasoning = true, rung = 1),
          "google/gemini-3.8-flash" (reasoning = true, rung = 1),
          "anthropic/claude-sonnet-5.5" (reasoning = true, effort = "high", rung = 2),
          "google/gemini-4-hydrogen" (reasoning = true, effort = "high", rung = 2),
          "anthropic/claude-opus-5.5" (reasoning = true, effort = "low", rung = 3),
          "google/gemini-4-argon" (reasoning = true, effort = "low", rung = 3),
          "anthropic/claude-opus-5.5" (reasoning = true, effort = "high", rung = 4),
          "google/gemini-4-argon" (reasoning = true, effort = "high", rung = 4),
          "anthropic/claude-fable-5.2" (reasoning = true, effort = "high", rung = 5),
          "openai/gpt-6.2-astra" (reasoning = true, effort = "high", rung = 6),
          "openai/gpt-6.2-astra" (reasoning = true, effort = "xhigh", rung = 7)
    PLUGIN request_params {
      default_max_tokens: 65536
    }
    PLUGIN prompt_cache {
      enabled: true
    }
    RETENTION {
      move: "up"
    }
  }

  ROUTE keep-clarify (description = "A clarification: the same model", on_unknown = "no_match") {
    PRIORITY 230
    WHEN NOT systemone("role", label: "work") AND user_feedback("feedback-need-clarification") AND turn_relation("relation-continue-reask-shift")
    MODEL "google/gemini-3.5-flash-lite" (reasoning = true),
          "anthropic/claude-haiku-5.5" (reasoning = true, rung = 1),
          "google/gemini-3.8-flash" (reasoning = true, rung = 1),
          "anthropic/claude-sonnet-5.5" (reasoning = true, effort = "high", rung = 2),
          "google/gemini-4-hydrogen" (reasoning = true, effort = "high", rung = 2),
          "anthropic/claude-opus-5.5" (reasoning = true, effort = "low", rung = 3),
          "google/gemini-4-argon" (reasoning = true, effort = "low", rung = 3),
          "anthropic/claude-opus-5.5" (reasoning = true, effort = "high", rung = 4),
          "google/gemini-4-argon" (reasoning = true, effort = "high", rung = 4),
          "anthropic/claude-fable-5.2" (reasoning = true, effort = "high", rung = 5),
          "openai/gpt-6.2-astra" (reasoning = true, effort = "high", rung = 6),
          "openai/gpt-6.2-astra" (reasoning = true, effort = "xhigh", rung = 7)
    PLUGIN request_params {
      default_max_tokens: 65536
    }
    PLUGIN prompt_cache {
      enabled: true
    }
    RETENTION {
      move: "keep"
    }
  }

  ROUTE keep (description = "The same task goes on: the same model", on_unknown = "no_match") {
    PRIORITY 220
    WHEN systemone("same-kind") AND turn_relation("relation-continue")
    MODEL "google/gemini-3.5-flash-lite" (reasoning = true),
          "anthropic/claude-haiku-5.5" (reasoning = true, rung = 1),
          "google/gemini-3.8-flash" (reasoning = true, rung = 1),
          "anthropic/claude-sonnet-5.5" (reasoning = true, effort = "high", rung = 2),
          "google/gemini-4-hydrogen" (reasoning = true, effort = "high", rung = 2),
          "anthropic/claude-opus-5.5" (reasoning = true, effort = "low", rung = 3),
          "google/gemini-4-argon" (reasoning = true, effort = "low", rung = 3),
          "anthropic/claude-opus-5.5" (reasoning = true, effort = "high", rung = 4),
          "google/gemini-4-argon" (reasoning = true, effort = "high", rung = 4),
          "anthropic/claude-fable-5.2" (reasoning = true, effort = "high", rung = 5),
          "openai/gpt-6.2-astra" (reasoning = true, effort = "high", rung = 6),
          "openai/gpt-6.2-astra" (reasoning = true, effort = "xhigh", rung = 7)
    PLUGIN request_params {
      default_max_tokens: 65536
    }
    PLUGIN prompt_cache {
      enabled: true
    }
    RETENTION {
      move: "keep"
    }
  }

  ROUTE plan-hard (description = "Hard planning and design", on_unknown = "no_match") {
    PRIORITY 210
    WHEN systemone("role", label: "plan") AND systemone("complexity", label: "hard")
    MODEL "anthropic/claude-opus-5.5" (reasoning = true, effort = "high"),
          "google/gemini-4-argon" (reasoning = true, effort = "high")
    PLUGIN request_params {
      default_max_tokens: 65536
    }
    PLUGIN prompt_cache {
      enabled: true
    }
  }

  ROUTE plan (description = "Planning and design", on_unknown = "no_match") {
    PRIORITY 200
    WHEN systemone("role", label: "plan")
    MODEL "anthropic/claude-opus-5.5" (reasoning = true, effort = "high"),
          "google/gemini-4-argon" (reasoning = true, effort = "high")
    PLUGIN request_params {
      default_max_tokens: 65536
    }
    PLUGIN prompt_cache {
      enabled: true
    }
  }

  ROUTE review-hard (description = "Hard reviews and judgement", on_unknown = "no_match") {
    PRIORITY 190
    WHEN systemone("role", label: "judge") AND systemone("complexity", label: "hard")
    MODEL "anthropic/claude-opus-5.5" (reasoning = true, effort = "high"),
          "google/gemini-4-argon" (reasoning = true, effort = "high")
    PLUGIN request_params {
      default_max_tokens: 65536
    }
    PLUGIN prompt_cache {
      enabled: true
    }
  }

  ROUTE review (description = "Reviews and judgement", on_unknown = "no_match") {
    PRIORITY 180
    WHEN systemone("role", label: "judge")
    MODEL "anthropic/claude-opus-5.5" (reasoning = true, effort = "high"),
          "google/gemini-4-argon" (reasoning = true, effort = "high")
    PLUGIN request_params {
      default_max_tokens: 65536
    }
    PLUGIN prompt_cache {
      enabled: true
    }
  }

  ROUTE implement-hard (description = "Hard implementation", on_unknown = "no_match") {
    PRIORITY 170
    WHEN systemone("role", label: "work") AND systemone("complexity", label: "hard")
    MODEL "anthropic/claude-opus-5.5" (reasoning = true, effort = "low"),
          "google/gemini-4-argon" (reasoning = true, effort = "low")
    PLUGIN request_params {
      default_max_tokens: 65536
    }
    PLUGIN prompt_cache {
      enabled: true
    }
  }

  ROUTE pictures-free (description = "Simple questions about a picture, on the free level", on_unknown = "no_match") {
    PRIORITY 160
    WHEN context("pictures-free-context") AND systemone("role", label: "ask") AND systemone("complexity", label: "easy") AND input_modality("images")
    MODEL "google/gemini-3.5-flash-lite" (reasoning = true),
          "anthropic/claude-haiku-5.5" (reasoning = true)
    PLUGIN request_params {
      default_max_tokens: 65536
    }
    PLUGIN prompt_cache {
      enabled: true
    }
  }

  ROUTE pictures (description = "Instructions with pictures") {
    PRIORITY 150
    WHEN input_modality("images")
    MODEL "anthropic/claude-sonnet-5.5" (reasoning = true),
          "google/gemini-4-hydrogen" (reasoning = true)
    PLUGIN request_params {
      default_max_tokens: 65536
    }
    PLUGIN prompt_cache {
      enabled: true
    }
  }

  ROUTE quick-free (description = "Quick questions, on the free level", on_unknown = "no_match") {
    PRIORITY 140
    WHEN context("quick-free-context") AND systemone("role", label: "ask") AND systemone("complexity", label: "easy") AND NOT input_modality("images")
    MODEL "google/gemini-3.5-flash-lite" (reasoning = true),
          "anthropic/claude-haiku-5.5" (reasoning = true)
    PLUGIN request_params {
      default_max_tokens: 65536
    }
    PLUGIN prompt_cache {
      enabled: true
    }
  }

  ROUTE quick-medium (description = "Questions that need some thought", on_unknown = "no_match") {
    PRIORITY 130
    WHEN systemone("role", label: "ask") AND (systemone("complexity", label: "medium") OR systemone("complexity", label: "hard"))
    MODEL "anthropic/claude-sonnet-5.5" (reasoning = true, effort = "high"),
          "google/gemini-4-hydrogen" (reasoning = true, effort = "high")
    PLUGIN request_params {
      default_max_tokens: 65536
    }
    PLUGIN prompt_cache {
      enabled: true
    }
  }

  ROUTE quick (description = "Quick questions", on_unknown = "no_match") {
    PRIORITY 120
    WHEN systemone("role", label: "ask")
    MODEL "anthropic/claude-haiku-5.5" (reasoning = true),
          "google/gemini-3.8-flash" (reasoning = true)
    PLUGIN request_params {
      default_max_tokens: 65536
    }
    PLUGIN prompt_cache {
      enabled: true
    }
  }

  ROUTE implement (description = "Implementation") {
    PRIORITY 1
    MODEL "anthropic/claude-sonnet-5.5" (reasoning = true, effort = "high"),
          "google/gemini-4-hydrogen" (reasoning = true, effort = "high")
    PLUGIN request_params {
      default_max_tokens: 65536
    }
    PLUGIN prompt_cache {
      enabled: true
    }
  }

}
