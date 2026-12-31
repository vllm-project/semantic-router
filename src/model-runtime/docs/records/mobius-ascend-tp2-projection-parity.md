# MOBIUS-1 on Ascend TP2 with complete dot products

On a mixed extraction and classification request, the previous 910B2
layout moved a numeric field by 0.042253 from its native value. Keeping
each attention output and MLP down dot product on one device removed
that difference. The new layout also used about 2.3 GiB more per device
on this request. The single-device model, golden answers, comparison
rules and 0.02 absolute tolerance are unchanged.

## What changed

The previous layout split each dot product between the ranks. FP32
reduction improved the sum, but could not recover the order of operations
in a full-width matrix multiplication. The new layout splits the **outputs**.
Both ranks collect the input features, compute their own output channels
with the complete inner dimension, and exchange finished BF16 channels.
They can overlap transfers with computation on long inputs.

Projection shape also matters. Short products preserve the original
output width with temporary local copies. Eligible rectangular attention
calls can repeat local heads. A native forward containing several fresh
states can share one projection while retaining separate attention and
readout boundaries. The worker checks memory for these operations before
starting the step. The [placement design](../design.md#1011-tensor-parallel-placement)
describes the ordering and cache rules.

## Initial TP2 comparison against each device's native execution

We used the pinned BF16 model, PyTorch 2.10.0+cpu and torch_npu
2.10.0.post7. The comparison includes the LoRA paths and FP32 readout.
For each successful request we checked the structure, selections, spans,
thresholds and token counts and measured the largest absolute difference
over scores, probabilities and confidence values. Each single-device
response also matched the saved native response for that input exactly.

| Device | Compared requests | Earlier TP2 over 0.02 | Output channels over 0.02 | Max difference | Exact replies |
| --- | ---: | ---: | ---: | ---: | ---: |
| 910B2 | 44 | 15 | 0 | 0.005648 | 39 |
| 950DT, diagnostic only | 45 | 14 | 0 | 0.015049 | 31 |

The panel contains 45 distinct inputs. On 910B2 both placements refused
the 32,768-token input with HTTP 413 and served the next small request.
It contributes no accuracy sample. The 950DT run used a test-only device
selection override. It does not enable production placement or supply a
startup reference for 950DT.

The new layout does not reduce every individual difference. On 950DT
the 4,096-token article probe moved from 0.000936 to 0.014649. On 910B2
the same probe improved from 0.019448 to zero. Neither observation gives
a bound for other prompts or a measure of task accuracy against labeled
answers. See the [TP4 follow-up](mobius-tp4-precision.md) for the
4,096-token threshold crossing and a wider comparison. That replay also
covers the subsequent TP2 change for 2,049 to 3,071 rows and its cost.
CUDA TP2 also retains the existing projection layout.

## Long mixed request

One request asks for spans, a date and a topic. The long variant replaces
the message with 4,050 repetitions of `" article"`. The model renders
several state variants for these question types. Reported input usage is
12,862 tokens in aggregate. This differs from a single 12,862-token
attention sequence.

The baseline is the PR at `ba03aafa2`. For each device we reused the same
pair of cards across four fresh processes, alternating versions in ABBA
order on 910B2 and BAAB on 950DT. Each process ran two warmups and five
timed calls for this input. We timed `Runtime.call` through final decisions
with two CPU threads, one request at a time, and the result cache off.
Startup and HTTP transport are excluded. P95 is the largest of only ten
samples per version. Peak is the larger rank's maximum allocated memory
through this first measured case, including startup.

| Device | P50 ms, earlier → current | Change | P95 ms, earlier → current | Peak GiB per rank, earlier → current | Max difference, earlier → current |
| --- | ---: | ---: | ---: | ---: | ---: |
| 910B2 | 5,101.8 → 4,729.1 | −7.30% | 5,116.9 → 4,742.3 | 28.94 → 31.21 | 0.042253 → 0 |
| 950DT | 3,481.9 → 2,572.7 | −26.11% | 3,533.1 → 2,581.9 | 28.90 → 31.14 | 0.002788 → 0 |

An earlier comparison against a separate optimized partial-sum prototype
found about 16–17% higher latency for the complete-dot-product layout.
That prototype was never the PR baseline. The table measures the whole
change, including the reduction in separate forwards and synchronization.
The extra activation buffers still matter for capacity planning.

## Reproduce the accuracy panel

From `src/model-runtime`, use the built-in nine probes and supply
the other 36 as a JSON array. The following generates only synthetic text.

```python
import json
from pathlib import Path

from vllm_srun.families.mobius.family import GOLDEN_QUESTIONS

lengths = [
    1536, 2047, 2049, 3072, 3551, 3970, 4127, 4333, 4583, 4732, 5120,
    5258, 5945, 6144, 6263, 6409, 7055, 7150, 7257, 7743, 8121, 8192,
    8533, 9216, 9493, 10531, 11857, 12419, 13312, 13834, 14377, 16384, 32768,
]
requests = [
    {"state": " article" * (length - 338), "questions": GOLDEN_QUESTIONS}
    for length in lengths
]
mixed = {
    "who": {
        "type": "span",
        "instructions": "Find the people and companies.",
        "criteria": {"person": None, "company": "a business"},
    },
    "founded": {
        "type": "extract",
        "instructions": "When was Acme founded?",
        "value": "date",
    },
    "topic": {
        "type": "choice",
        "instructions": "What is the message about?",
        "criteria": {"company history": None, "sports": None},
    },
}
short = "Jane Roe founded Acme in Lyon in 1999, and Max Mustermann runs its Berlin office today."
for state in (short, " article" * 4050, " article" * 4200):
    requests.append({"state": state, "questions": mixed})
Path("extra.json").write_text(json.dumps(requests), encoding="utf-8")
```

Run each placement separately with the same release directory in `$MODEL`.

```bash
python tools/tp_parity.py capture --model "$MODEL" --device npu:0 --requests extra.json --output single.json
python tools/tp_parity.py capture --model "$MODEL" --device npu:0,1 --requests extra.json --output tp2.json
python tools/tp_parity.py compare single.json tp2.json
```

The comparison exits with status 2 for capacity refusals alone. Review
those separately from numerical differences. For deployment, add real
routing examples close to the thresholds used by your application.
