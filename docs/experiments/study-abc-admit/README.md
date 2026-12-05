# A/B/Admit study (AgentX-shaped + QA under 32B pressure)

Arms: A=bare vllm-router pin 32B (power_of_two); B=bare SR multi_factor no runtime_metrics; Admit=SR+Validity→Admit→Rank.
Models: Qwen2.5-32B / Qwen2.5-7B / Llama3.1-8B. Seeds 0–2. 54 cells.

| workload | goodput A/B/Admit | Admit vs A/B | p95 A→Admit |
|---|---|---|---|
| agentx-cap | 0.178/0.179/0.484 | +171% / +171% | 42s→15s |
| agentx-cap-x2 | 0.182/0.188/0.515 | +183% / +175% | 46s→18s |
| agentx-cap-x3 | 0.240/0.245/0.685 | +185% / +180% | 55s→27s |
| agentx-cap-noext | 0.308/0.307/0.312 | +1% / +1% | 29s→31s |
| qa-c16 | 0.629/0.629/3.391 | +439% / +439% | 46s→10s |
| qa-c24 | 0.888/0.901/4.653 | +424% / +416% | 43s→9s |

Under pressure Admit diverts from congested 32B to 7B; without external pressure (noext) arms stay on 32B and match.
Note: this matrix used multi_factor without semantic/Vela lanes; a follow-up will add cache_aware A and semantic+multi_factor B/Admit.
