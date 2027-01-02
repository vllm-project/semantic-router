// The MOBIUS 1.0 post's first call. Code is kept here rather than in the post's MDX props, which strip the leading
// spaces of a template literal's lines. The response is the free API's real answer to this request (24 Dec 2026).

const TICKET = 'I was charged twice for order A-58213 and need the duplicate refunded today.'

export const FIRST_CALL_CURL = `curl https://app.vllm-sr.ai/v1/systemone \\
  -H "Authorization: Bearer $VLLM_SR_API_KEY" \\
  -H "Content-Type: application/json" \\
  -d '{"model": "vllm-sr/mobius-1",
       "state": "${TICKET}",
       "questions": {
         "team":  {"type": "choice", "instructions": "Which team should handle this ticket?",
                   "criteria": {"billing": "Payments and refunds", "tech": "Bugs and outages"}},
         "order": {"type": "extract", "instructions": "The order number"}}}'`

export const FIRST_CALL_PYTHON = `import os
import requests

r = requests.post(
    "https://app.vllm-sr.ai/v1/systemone",
    headers={"Authorization": f"Bearer {os.environ['VLLM_SR_API_KEY']}"},
    json={
        "model": "vllm-sr/mobius-1",
        "state": "${TICKET}",
        "questions": {
            "team": {
                "type": "choice",
                "instructions": "Which team should handle this ticket?",
                "criteria": {"billing": "Payments and refunds", "tech": "Bugs and outages"},
            },
            "order": {"type": "extract", "instructions": "The order number"},
        },
    },
)
print(r.json()["answers"])`

export const FIRST_CALL_RESPONSE = {
  answers: {
    team: {
      type: 'choice',
      choice: 'billing',
      confidence: 0.9986727708167464,
      probabilities: { billing: 0.9993363854083732, tech: 0.0006636145916268613 },
    },
    order: {
      type: 'extract',
      found: 0.9999998807907104,
      value: 'A-58213',
      text: 'A-58213',
      start: 30,
      end: 37,
    },
  },
  model: 'vllm-sr/mobius-1',
  usage: { input_tokens: 490, output_tokens: 0 },
}

export const FIRST_CALL = {
  tabs: [
    { label: 'curl', language: 'bash', code: FIRST_CALL_CURL },
    { label: 'Python', language: 'python', code: FIRST_CALL_PYTHON },
  ],
  results: [
    { name: 'team', value: 'billing', p: FIRST_CALL_RESPONSE.answers.team.confidence, measure: 'confidence' },
    { name: 'order', value: 'A-58213', p: FIRST_CALL_RESPONSE.answers.order.found, measure: 'found' },
  ],
  response: FIRST_CALL_RESPONSE,
  responseNote: 'from the free API',
}

// How MOBIUS 1.0 compares, from each vendor's own docs (24 Dec 2026). `ext` follows MATRIX_EXTENSIONS.
export const MATRIX_EXTENSIONS = ['Extract', 'Span', 'Verify', 'Relation', 'Box', 'Track']

export const QUESTION_MATRIX = [
  { name: 'MOBIUS-1', logo: '/img/blog/mobius-1/logos/mobius.webp', sub: '', ext: [true, true, true, true, true, true], open: true, us: true },
  { name: 'Liquid', logo: '/img/blog/mobius-1/logos/liquid-ai.png', sub: 'd1.3', ext: [true, true, false, false, true, false], open: false },
  { name: 'GLiNER2.5', logo: '/img/blog/mobius-1/logos/fastino.png', sub: 'Decide', ext: [true, true, false, true, false, false], open: true },
  { name: 'Perplexity', logo: '/img/blog/mobius-1/logos/perplexity.png', sub: 'Decider v1.3', ext: [true, true, false, false, false, false], open: true },
  { name: 'Amos 1', logo: '/img/blog/mobius-1/logos/amos.png', sub: 'large', ext: [true, false, false, false, true, false], open: true },
  { name: 'Jev', logo: '/img/blog/mobius-1/logos/typesafe.png', sub: '1.16', ext: [false, false, false, false, true, false], open: false },
  { name: 'Gemini', logo: '/img/blog/mobius-1/logos/google.png', sub: 'Decision 2', ext: [false, false, false, false, false, false], open: false },
  { name: 'Microsoft', logo: '/img/blog/mobius-1/logos/microsoft.png', sub: 'Decision-1.1', ext: [false, false, false, false, false, false], open: false },
  { name: 'GPT-6 Luna', logo: '/img/blog/mobius-1/logos/openai.png', sub: 'Decisions API', ext: [false, false, false, false, false, false], open: false },
  { name: 'Nemotron 3.5', logo: '/img/blog/mobius-1/logos/nvidia.png', sub: 'Decision 8B', ext: [false, false, false, false, false, false], open: true },
]

// The loop every task of the MOBIUS autoresearch ran through, for the posts of MOBIUS 1.0 and MOBIUS-1 Flash.
export const TRAINING_LOOP = ['Charter', 'Pre-register', 'Run with gates', 'Verdict', 'Record', 'Release', 'Lesson']
