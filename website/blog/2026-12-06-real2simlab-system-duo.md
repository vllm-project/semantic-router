---
slug: real2simlab-system-duo
title: "Trying System Duo on Agentic Robotics: Three Video-to-Simulation Tasks in Real2SimLab"
description: "Codex on System Duo's free vllm-sr/auto endpoint, with no code changes, watched a video and wrote a working simulation program on three Real2SimLab robotics tasks; with the setup and what System Duo could do next in this direction."
authors: [ZJLi2013]
tags: [agents, robotics, evaluation, amd, semantic-router, community]
image: /img/blog/real2simlab-system-duo/physcodegym_side_by_side.gif
---

import { ArticleFigure } from '@site/src/components/ArticleMedia';

**System Duo's free `vllm-sr/auto` endpoint can drive a coding agent through embodied tasks. We connected Codex to it, with no code changes, and gave it three robotics tasks: watch a video, then write a program that reproduces it in simulation. All three tasks produced a working program, and on PhysCodeGym its score is almost the same as Real2SimLab's reference run with `gpt-6-astra`.**

<ArticleFigure
  src="/img/blog/real2simlab-system-duo/physcodegym_side_by_side.gif"
  width={720} height={202}
  alt="PhysCodeGym: the input video of a ball falling onto a block (left) and the frozen re-run of the Blender program the agent wrote on System Duo (right)."
>
  PhysCodeGym, one of the three tasks: the input video (left) and the frozen re-run of the Blender program Codex wrote on System Duo (right). This PhysCodeGym task is built on a video from [Physics-IQ](https://github.com/google-deepmind/physics-IQ-benchmark) (CC BY 4.0).
</ArticleFigure>

This is a first attempt at agentic robotics on System Duo. Below are the results, the steps to run it yourself, and what System Duo could do next in this direction.

:::tip
**Try it:** take a free key at [app.vllm-sr.ai](https://app.vllm-sr.ai/#key), add the ten lines of [Running it yourself](/blog/real2simlab-system-duo#running-it-yourself) to `~/.codex/config.toml`, and run any Real2SimLab task with `r2s eval`.
:::

<!-- truncate -->

## Video in, simulation program out

**Each task gives the agent one video and asks for a program that reproduces it in simulation.** [Real2SimLab](https://github.com/Real2SimHub/Real2SimLab) then re-runs the program offline, without the model, and scores it with the benchmark's own scorer, so the score measures what the program does, not what the agent said in its session.

```mermaid
flowchart LR
    V["Benchmark video"] --> A
    subgraph S["Agent session (sandbox: network to the model only)"]
        direction TB
        A["Codex CLI"] <-->|"Responses API · at most 6 images"| M["System Duo · vllm-sr/auto"]
        A --> P["Program it writes"]
    end
    P --> R["Frozen re-run<br/>offline, no model"]
    R --> J["Benchmark's own scorer"]
```

| Benchmark | Task | The agent delivers |
|---|---|---|
| PhysCodeGym | `physics_iq_0001_ball_and_block_fall` (video from Physics-IQ) | A Blender scene program that renders the same motion |
| Video2World | Push-T `twin_pusht_demo_0` | A scene and an action file that a ManiSkill evaluator replays |
| 4DCodeBench | synthetic case `B_30` | A program that builds a 4D world: camera, meshes, trajectories and a render |

**`vllm-sr/auto` on [System Duo](https://app.vllm-sr.ai/) is a pool of open models behind one name.** System Duo is the free hosted endpoint of vLLM Semantic Router, with OpenAI Chat Completions, OpenAI Responses and Anthropic Messages APIs; keys are for research and evaluation only, and requests are logged. For each request the router reads signals such as difficulty, deliberation and tool use, and picks a model and a reasoning effort from DeepSeek-V4.1-Flash, GLM-5.3-Flash and Qwen3.8-27B. These tasks need both kinds of request: the agent looks at video frames and then spends most of its turns calling tools to write, run and fix code.

The runs used Real2SimLab's `codex` agent on AMD Instinct MI325X GPUs, with Real2SimLab's AMD GPU support ([issue #1](https://github.com/Real2SimHub/Real2SimLab/issues/1)).

## Results

**All three tasks produced a working program; the scores sit beside Real2SimLab's own run of the same tasks with `gpt-6-astra` as a reference point, not a ranking.**

| Task (headline metric) | System Duo score | `gpt-6-astra` reference ([Real2SimLab](https://github.com/Real2SimHub/Real2SimLab/blob/main/docs/results.md)) | Session time |
|---|---|---|---|
| PhysCodeGym (motion IoU, 0–1) | 0.470 | 0.472 | 1422 s |
| Video2World Push-T (V2WScore, 0–100; reference solution 99.0) | 8.8 | 17.9 | 944 s |
| 4DCodeBench B_30 (dynamic IoU, 0–1) | 0.869 | 0.978 | 60 min |

- **PhysCodeGym.** The agent rebuilt the falling ball and block in Blender, and the program scores almost the same motion IoU as the reference run (the figure at the top).
- **Push-T.** This task asks for the scene at its real scale and for actions that push the block to its goal. The program replays cleanly in the official evaluator; both models stay far from the reference solution's 99.0, because a monocular video does not give metric depth. On the AMD host the evaluator reproduces the shipped reference records within 0.002.
- **4DCodeBench.** The agent wrote a complete 4D-world program, but CPU rendering inside the session did not fit the 60-minute budget; re-run offline with the task's 8 cores, it rendered in 13 minutes and scored 0.869. The reference run rendered on a GPU.

<ArticleFigure
  src="/img/blog/real2simlab-system-duo/pusht_side_by_side.gif"
  width={480} height={240}
  alt="Push-T: the input video of a robot pushing a T block onto a yellow goal (left) and the offline replay of the agent's scene and actions in ManiSkill (right), where the block is smaller and placed higher."
>
  Video2World Push-T with System Duo: the input video (left) and the offline replay of the agent's scene and actions in ManiSkill (right). The agent declared a camera inside the robot base, so the right side is rendered through the task's published reference camera, with the agent's scene and actions unchanged; the agent delivered 31 actions, stretched to the input's length. Input video from [Video2World](https://huggingface.co/datasets/AetherLabs-AI/Video2World) (MIT).
</ArticleFigure>

<ArticleFigure
  src="/img/blog/real2simlab-system-duo/fourdcodebench_agent_render.gif"
  width={480} height={270}
  alt="4DCodeBench B_30: the render of the 4D world built by the agent's program, from its frozen re-run."
>
  4DCodeBench B_30 with System Duo: the render of the 4D world the agent's program builds, from its frozen re-run. The input video is not shown: the 4DCodeBench dataset declares no license.
</ArticleFigure>

<details>
<summary>Tokens and what they would cost at list prices</summary>

| Task | Input tokens (cached) | Output tokens | List-price estimate |
|---|---|---|---|
| PhysCodeGym | 6.9 M (94%) | 128 k | $0.16–1.24 |
| Video2World Push-T | 10.8 M (96%) | 89 k | $0.15–1.52 |

System Duo is free to use. The estimate is what the same tokens would cost on the providers' APIs, from every turn on the pool's cheapest model (DeepSeek-V4.1-Flash, off-peak) to every turn on its most expensive (Qwen3.8-27B), with the measured cache shares. Prices: [DeepSeek](https://api-docs.deepseek.com/quick_start/pricing), [Z.ai](https://docs.z.ai/guides/overview/pricing), [Alibaba Cloud](https://www.alibabacloud.com/help/en/model-studio/qwen3-8-27b), as of 2026-12-05. The 4DCodeBench session was stopped and recorded no token counts.

</details>

## Running it yourself

**A key comes from [app.vllm-sr.ai](https://app.vllm-sr.ai/#key) or the proof-of-work script in [llms.txt](https://app.vllm-sr.ai/llms.txt); Codex then needs ten lines in `~/.codex/config.toml`.**

<details>
<summary>The Codex configuration, from llms.txt</summary>

```toml
model = "vllm-sr/auto"
model_provider = "vllm-sr"
web_search = "disabled"
model_context_window = 1000000

[model_providers.vllm-sr]
name = "vLLM Semantic Router"
base_url = "https://app.vllm-sr.ai/v1"
env_key = "VLLM_SR_API_KEY"
wire_api = "responses"
```

</details>

**Turn web search off again on the command line.** System Duo accepts only function tools, and with Codex's built-in web search on, every request fails with `unsupported_tool`; Real2SimLab's sandbox does not read the config setting. For render-heavy tasks, also add the task's declared `cpus=` and `memory_mb=`, since the method otherwise gives the agent 4 cores:

```sh
export VLLM_SR_API_KEY="$(cat ~/.config/vllm-sr/key)"
r2s eval --tasks tasks/ --out runs/agent \
  --method 'codex:gpus=none,extra_args=["-c","web_search=\"disabled\""]'
```

**At most 8 images per session.** The endpoint accepts at most 8 images per prompt, and every image the agent views stays in its history. With this paragraph at the end of each task statement, all three tasks ran through:

```text
The model endpoint accepts at most 8 images in the whole session (every image you view stays in the
conversation). View at most 6 images in total: tile several frames into one contact sheet, and
measure positions numerically from the video rather than by viewing more frames.
```

## What could come next

**The first two come from this setup; the third is worth trying.**

1. **Spare users the two workarounds above.** Document the image limit and that history counts toward it; have the `unsupported_tool` error name `web_search = "disabled"`.
2. **See which model served each turn.** The endpoint returns the routed model in the `x-vsr-selected-model` header, but Codex does not log it, so these runs record only `vllm-sr/auto`. [`vllm-sr connect codex` and the Dashboard's Agent runs view](/blog/coding-agent-runs) already record the model, tokens and cost of every call; pointed at System Duo, they would show how an agent uses the pool on embodied tasks.
3. **More visual input, and a stronger lane for planning turns.** Embodied tasks are video tasks, so a higher image limit or video input would help directly. For the turns where the agent plans, vLLM Semantic Router's `escalate` recipe or the [hybrid recipe](/blog/micro-agent-frontier-models), which keeps open models for routine tool calls and gives the hardest turns to a stronger model, are ready to try.

## Limitations

- **One run per task, three tasks.** The scores show that the path works end to end, not how strong the pool is overall; for large open-versus-closed comparisons, see [RLE-Bench](https://github.com/RLE-Bench/RLE-Bench), [Uni-Robot-Agent](https://github.com/Open-RUA/uni-robot-agent) and [EmbodiedLab](https://github.com/HexaFuture/EmbodiedLab).
- **Different conditions from the reference runs.** The System Duo task statements carry the image-limit paragraph; the reference runs used NVIDIA GPUs and Real2SimLab's budgets (20 minutes on 4DCodeBench against 60 here).

The System Duo runs were recorded on 4 and 5 December 2026 with Codex 0.167.2 (PhysCodeGym) and 0.174.0 (4DCodeBench).

## References

- System Duo: [app.vllm-sr.ai](https://app.vllm-sr.ai/), [llms.txt](https://app.vllm-sr.ai/llms.txt), [docs](https://app.vllm-sr.ai/docs)
- Real2SimLab: [repository](https://github.com/Real2SimHub/Real2SimLab), [example run with `gpt-6-astra`](https://github.com/Real2SimHub/Real2SimLab/blob/main/docs/results.md), [AMD GPU support (issue #1)](https://github.com/Real2SimHub/Real2SimLab/issues/1)
- Benchmarks: [PhysCodeGym](https://github.com/Real2SimHub/Real2SimLab/blob/main/docs/benchmarks/physcodegym.md), [Video2World](https://github.com/Real2SimHub/Real2SimLab/blob/main/docs/benchmarks/video2world.md), [4DCodeBench](https://github.com/4DCodeBench/4DCodeBench), [Physics-IQ](https://github.com/google-deepmind/physics-IQ-benchmark)

---
Disclosure: the System Duo runs were set up and executed by an AI coding agent (Cursor, Claude), which also drafted this post; the author reviewed and edited it.
