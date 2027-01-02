<div align="center">

<img src="website/static/img/artworks/vllm-sr-logo.dark.png" alt="vLLM Semantic Router" width="50%"/>

<p>An open, programmable <strong>decision layer</strong> for models and compute.</p>

<p>
  <a href="https://vllm-sr.ai">Documentation</a> |
  <a href="https://recipes.vllm-sr.ai/">Recipes</a> |
  <a href="https://app.vllm-sr.ai/">System Duo</a> |
  <a href="https://vllm-sr.ai/blog/">Blog</a> |
  <a href="https://vllm-sr.ai/publications/">Publications</a> |
  <a href="https://vllm-sr.ai/community/contributor-guide">Contributor Guide</a> |
  <a href="https://huggingface.co/vllm-sr">Hugging Face</a> |
  <a href="https://vllm-dev.slack.com/archives/C09CTGF8KCN">Slack</a>
</p>

<a href="https://trendshift.io/repositories/15581?utm_source=trendshift-badge&utm_medium=badge&utm_campaign=badge-trendshift-15581" target="_blank" rel="noopener noreferrer">
  <img src="https://trendshift.io/api/badge/trendshift/repositories/15581/daily?language=Go" alt="vllm-project%2Fsemantic-router | Trendshift" width="250" height="55"/>
</a>
<a href="https://huggingface.co/collections/vllm-sr/decision-30">
  <img src="website/static/img/hf-trending.svg" alt="Decision 3.0 — #1 on Hugging Face Trending Collections, October 14, 2026" width="300" height="55"/>
</a>

[![Main](https://github.com/vllm-project/semantic-router/actions/workflows/main.yml/badge.svg)](https://github.com/vllm-project/semantic-router/actions/workflows/main.yml)
[![GitHub Release](https://img.shields.io/github/v/release/vllm-project/semantic-router?sort=semver)](https://github.com/vllm-project/semantic-router/releases)
![Go](https://img.shields.io/badge/Go-1.25-00ADD8?logo=go&logoColor=white)
[![Ask DeepWiki](https://img.shields.io/badge/Ask-DeepWiki-6E56CF)](https://deepwiki.com/vllm-project/semantic-router)

</div>

---

## About

**Intelligence beyond any one model.**

Give your agent harness one API for many models. vLLM Semantic Router selects or combines models for each call, guided by your policy.

Your harness keeps the agent loop, tools, and task state. The Router chooses among configured backends across local, private, and cloud compute.

In standalone mode, the Router serves the inference API directly and can run its built-in decision model on a CPU. Use [`vllm-sr connect`](https://vllm-sr.ai/docs/installation/agent-harness/) to point coding agents at the same gateway.

| Dimension | Fragmented today | With vLLM SR |
| --- | --- | --- |
| **Models** | Different models excel at different tasks. | Select or combine models. |
| **Compute** | Hardware varies in speed and capacity. | Choose among configured backends. |
| **Location** | Edge, private, and cloud. | Keep calls within approved locations. |
| **Preference** | Priorities change by task. | Set quality, latency, and cost priorities. |

[Explore how it works →](https://vllm-sr.ai/docs/intro/)

## Supported Providers

The built-in catalog covers hosted APIs, gateways, and self-hosted runtimes. See the live list on the [Models page](https://vllm-sr.ai/models).

<table>
  <tr>
    <td align="center" width="12%"><img src="https://www.google.com/s2/favicons?domain=openai.com&sz=128" height="40" alt="OpenAI"/><br/><sub>OpenAI</sub></td>
    <td align="center" width="12%"><img src="https://www.google.com/s2/favicons?domain=azure.microsoft.com&sz=128" height="40" alt="Azure OpenAI"/><br/><sub>Azure OpenAI</sub></td>
    <td align="center" width="12%"><img src="https://www.google.com/s2/favicons?domain=anthropic.com&sz=128" height="40" alt="Anthropic"/><br/><sub>Anthropic</sub></td>
    <td align="center" width="12%"><img src="https://www.google.com/s2/favicons?domain=gemini.google.com&sz=128" height="40" alt="Google Gemini"/><br/><sub>Google Gemini</sub></td>
    <td align="center" width="12%"><img src="https://www.google.com/s2/favicons?domain=cloud.google.com&sz=128" height="40" alt="Vertex AI"/><br/><sub>Vertex AI</sub></td>
    <td align="center" width="12%"><img src="https://www.google.com/s2/favicons?domain=aws.amazon.com&sz=128" height="40" alt="Amazon Bedrock"/><br/><sub>Amazon Bedrock</sub></td>
    <td align="center" width="12%"><img src="https://www.google.com/s2/favicons?domain=microsoft.com&sz=128" height="40" alt="Microsoft Foundry"/><br/><sub>Microsoft Foundry</sub></td>
    <td align="center" width="12%"><img src="https://www.google.com/s2/favicons?domain=ai.meta.com&sz=128" height="40" alt="Meta"/><br/><sub>Meta</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=mistral.ai&sz=128" height="40" alt="Mistral AI"/><br/><sub>Mistral AI</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=cohere.com&sz=128" height="40" alt="Cohere"/><br/><sub>Cohere</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=deepseek.com&sz=128" height="40" alt="DeepSeek"/><br/><sub>DeepSeek</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=x.ai&sz=128" height="40" alt="xAI"/><br/><sub>xAI</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=moonshot.ai&sz=128" height="40" alt="Moonshot AI"/><br/><sub>Moonshot AI</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=minimax.io&sz=128" height="40" alt="MiniMax"/><br/><sub>MiniMax</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=z.ai&sz=128" height="40" alt="Z.ai"/><br/><sub>Z.ai</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=dashscope.aliyun.com&sz=128" height="40" alt="DashScope"/><br/><sub>DashScope</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=volcengine.com&sz=128" height="40" alt="Volcengine Ark"/><br/><sub>Volcengine Ark</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=xiaomi.com&sz=128" height="40" alt="Xiaomi MiMo"/><br/><sub>Xiaomi MiMo</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=upstage.ai&sz=128" height="40" alt="Upstage"/><br/><sub>Upstage</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=stepfun.ai&sz=128" height="40" alt="StepFun"/><br/><sub>StepFun</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=qianfan.cloud.baidu.com&sz=128" height="40" alt="Baidu Qianfan"/><br/><sub>Baidu Qianfan</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=aistudio.baidu.com&sz=128" height="40" alt="Baidu AI Studio"/><br/><sub>Baidu AI Studio</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=groq.com&sz=128" height="40" alt="Groq"/><br/><sub>Groq</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=together.ai&sz=128" height="40" alt="Together AI"/><br/><sub>Together AI</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=fireworks.ai&sz=128" height="40" alt="Fireworks AI"/><br/><sub>Fireworks AI</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=openrouter.ai&sz=128" height="40" alt="OpenRouter"/><br/><sub>OpenRouter</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=vercel.com&sz=128" height="40" alt="Vercel AI Gateway"/><br/><sub>Vercel AI Gateway</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=huggingface.co&sz=128" height="40" alt="Hugging Face"/><br/><sub>Hugging Face</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=deepinfra.com&sz=128" height="40" alt="DeepInfra"/><br/><sub>DeepInfra</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=novita.ai&sz=128" height="40" alt="Novita AI"/><br/><sub>Novita AI</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=nebius.com&sz=128" height="40" alt="Nebius"/><br/><sub>Nebius</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=cerebras.ai&sz=128" height="40" alt="Cerebras"/><br/><sub>Cerebras</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=sambanova.ai&sz=128" height="40" alt="SambaNova"/><br/><sub>SambaNova</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=perplexity.ai&sz=128" height="40" alt="Perplexity"/><br/><sub>Perplexity</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=friendli.ai&sz=128" height="40" alt="FriendliAI"/><br/><sub>FriendliAI</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=featherless.ai&sz=128" height="40" alt="Featherless"/><br/><sub>Featherless</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=cometapi.com&sz=128" height="40" alt="CometAPI"/><br/><sub>CometAPI</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=cloudflare.com&sz=128" height="40" alt="Cloudflare Workers AI"/><br/><sub>Cloudflare Workers AI</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=nvidia.com&sz=128" height="40" alt="NVIDIA NIM"/><br/><sub>NVIDIA NIM</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=writer.com&sz=128" height="40" alt="Writer"/><br/><sub>Writer</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=reka.ai&sz=128" height="40" alt="Reka AI"/><br/><sub>Reka AI</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=sarvam.ai&sz=128" height="40" alt="Sarvam AI"/><br/><sub>Sarvam AI</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=agnes-ai.com&sz=128" height="40" alt="Agnes AI"/><br/><sub>Agnes AI</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=www.aionlabs.ai&sz=128" height="40" alt="Aion Labs"/><br/><sub>Aion Labs</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=apodex.ai&sz=128" height="40" alt="Apodex AI"/><br/><sub>Apodex AI</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=celeris.ai&sz=128" height="40" alt="Celeris"/><br/><sub>Celeris</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=compactif.ai&sz=128" height="40" alt="CompactifAI"/><br/><sub>CompactifAI</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=inceptionlabs.ai&sz=128" height="40" alt="Inception"/><br/><sub>Inception</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=sakana.ai&sz=128" height="40" alt="Sakana AI"/><br/><sub>Sakana AI</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=vllm.ai&sz=128" height="40" alt="vLLM"/><br/><sub>vLLM</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=docs.sglang.ai&sz=128" height="40" alt="SGLang"/><br/><sub>SGLang</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=amd.com&sz=128" height="40" alt="AMD ATOM"/><br/><sub>AMD ATOM</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=ollama.com&sz=128" height="40" alt="Ollama"/><br/><sub>Ollama</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=lmstudio.ai&sz=128" height="40" alt="LM Studio"/><br/><sub>LM Studio</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=inference.readthedocs.io&sz=128" height="40" alt="Xinference"/><br/><sub>Xinference</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=developer.nvidia.com&sz=128" height="40" alt="NVIDIA Triton"/><br/><sub>NVIDIA Triton</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=nvidia.com&sz=128" height="40" alt="NVIDIA Riva"/><br/><sub>NVIDIA Riva</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=lemonade-server.ai&sz=128" height="40" alt="Lemonade"/><br/><sub>Lemonade</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=docker.com&sz=128" height="40" alt="Docker Model Runner"/><br/><sub>Docker Model Runner</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=openai.com&sz=128" height="40" alt="OpenAI Compatible"/><br/><sub>OpenAI Compatible</sub></td>
    <td align="center"><img src="https://www.google.com/s2/favicons?domain=anthropic.com&sz=128" height="40" alt="Anthropic Compatible"/><br/><sub>Anthropic Compatible</sub></td>
    <td></td>
    <td></td>
    <td></td>
  </tr>
</table>

## Getting Started

### Install

```bash
curl -fsSL https://vllm-sr.ai/install.sh | bash -s -- --channel stable
```

For pip, uv, or agent-driven installation, see the **[Installation Guide](https://vllm-sr.ai/docs/installation/)**.

**Upgrading from v0.4?** Follow the **[v0.5 migration guide](https://vllm-sr.ai/docs/installation/migrate-to-v0-5/)** before starting the new release.

To build a routing recipe for your own model pair and evaluate changes on graded tasks, see [Recipe Lab](tools/recipe-lab/README.md).

### Try it online

Try [System Duo](https://app.vllm-sr.ai/#try): pick an example and it runs live in your browser, with a free key on first run.

## Latest News

- [2026/12/28] [MOBIUS-1 Flash: the Loop Transformer that decides](https://vllm-sr.ai/blog/mobius-1-flash)
- [2026/12/24] [MOBIUS 1.0: one read, every decision](https://vllm-sr.ai/blog/mobius-1-0-one-read-every-decision)
- [2026/12/21] [Introducing vLLM-SR Recipes](https://vllm.ai/blog/2026-12-21-vllm-sr-recipes)
- [2026/12/02] [vLLM Semantic Router v0.5 Ariadne](https://vllm.ai/blog/2026-12-02-v0.5-vllm-sr-ariadne-release)
- [2026/11/26] [Semantic Router Labs launches](https://vllm.ai/blog/2026-12-02-v0.5-vllm-sr-ariadne-release#semantic-router-labs)

<details>
<summary>Earlier announcements</summary>

- [2026/11/10] [vSR: vLLM Semantic Router Inside Claude Code](https://vllm-sr.ai/blog/vsr-claude-code/)
- [2026/10/26] [Vela 3.0: name it, Vela finds it](https://vllm-sr.ai/blog/vela-3-0-name-it-vela-finds-it/)
- [2026/10/14] [d3](https://huggingface.co/vllm-sr/d3) ranks #1 on text and vision in the [Jev Decision Index](https://huggingface.co/spaces/multimodalart/jev-decision-index), with smaller sizes on the Pareto frontier.
- [2026/10/14] [Decision 3.0](https://huggingface.co/collections/vllm-sr/decision-30), [Decision 2.0](https://huggingface.co/collections/vllm-sr/decision-20), and [Vela 2.0](https://huggingface.co/collections/vllm-sr/vela-20) reached Hugging Face Trending Collections.
- [2026/10/06] [Vela 2.0: Towards Open Foundation Routing Models](https://vllm-sr.ai/blog/vela-2-0-open-foundation-routing-models/)
- [2026/09/24] [vLLM Semantic Router v0.4 Hermes: Many Models, One Improving System](https://vllm-sr.ai/blog/v0.4-vllm-sr-hermes-release/)
- [2026/09/22] [Introducing Decision 1.0: Open Decision Foundation Models](https://vllm-sr.ai/blog/decision-models/)
- [2026/09/18] [Introducing Vela 1.0](https://vllm-sr.ai/blog/vela-models/)
- [2026/08/24] [Find Your Focus: How to Join and Work Together](https://vllm-sr.ai/blog/join-vllm-sr-workgroups/)
- [2026/08/05] [LettuceDetect v2 in Semantic Router: Generative Hallucination Detection as a vLLM Endpoint](https://vllm-sr.ai/blog/lettucedetect-v2-generative-hallucination-detection/)
- [2026/07/21] [Beyond a Single Model: Building Mixture-of-Models Systems with vLLM Semantic Router](https://vllm-sr.ai/blog/vllm-sr-new-chapter-mom/)
- [2026/07/09] [Adding Cursor-Style Auto Model Selection to OpenCode with vLLM Semantic Router](https://vllm-sr.ai/blog/opencode-auto-mode/)
- [2026/06/29] [Micro-Agent: Beat Frontier Models with Collaboration inside Model API](https://vllm-sr.ai/blog/micro-agent-frontier-models/)
- [2026/06/16] [Beyond One Model: Fusion in vLLM Semantic Router](https://vllm-sr.ai/blog/vllm-sr-fusion-api/)
- [2026/06/05] [vLLM Semantic Router v0.3 Themis: From Signals to Stateful Production Routing](https://vllm-sr.ai/blog/v0.3-vllm-sr-themis-release/)
- [2026/03/24] Vision Paper Released: [The Workload-Router-Pool Architecture for LLM Inference Optimization](https://vllm-sr.ai/vision-paper)
- [2026/03/10] v0.2 Released: [vLLM Semantic Router v0.2 Athena Release](https://vllm.ai/blog/v0.2-vllm-sr-athena-release)
- [2026/02/27] White Paper Released: [Signal Driven Decision Routing for Mixture-of-Modality Models](https://vllm-sr.ai/white-paper/)
- [2026/01/05] Iris v0.1 Released: [vLLM Semantic Router v0.1 Iris: The First Major Release](https://blog.vllm.ai/2026/01/05/vllm-sr-iris.html)
- [2025/12/16] Collaboration: [AMD × vLLM Semantic Router: Building the System Intelligence Together](https://blog.vllm.ai/2025/12/16/vllm-sr-amd.html)
- [2025/12/15] New Blog: [Token-Level Truth: Real-Time Hallucination Detection for Production LLMs](https://blog.vllm.ai/2025/12/14/halugate.html)
- [2025/11/19] New Blog: [Signal-Decision Driven Architecture: Reshaping Semantic Routing at Scale](https://blog.vllm.ai/2025/11/19/signal-decision.html)
- [2025/11/03] Paper Published: [Category-Aware Semantic Caching for Heterogeneous LLM Workloads](https://arxiv.org/abs/2510.26835)
- [2025/10/27] New Blog: [Scaling Semantic Routing with Extensible LoRA](https://blog.vllm.ai/2025/10/27/semantic-router-modular.html)
- [2025/10/12] Paper Accepted: [When to Reason: Semantic Router for vLLM](https://arxiv.org/abs/2510.08731)
- [2025/10/08] Collaboration: vLLM Semantic Router with [vLLM Production Stack](https://github.com/vllm-project/production-stack) Team.
- [2025/09/01] Released the project: [vLLM Semantic Router: Next Phase in LLM inference](https://blog.vllm.ai/2025/09/11/semantic-router.html).

</details>

More announcements are available on the **[Blog](https://vllm-sr.ai/blog/)** and **[Publications](https://vllm-sr.ai/publications/)** pages.

## Community

For questions, feedback, or to contribute, please join the [`#semantic-router`](https://vllm-dev.slack.com/archives/C09CTGF8KCN) channel in vLLM Slack.
Track contributors, workgroups, and weekly activity at [community.vllm-sr.ai](https://community.vllm-sr.ai).

[Semantic Router Labs](https://semantic-router.org/) is an open research lab started by the team behind vLLM Semantic Router.

### Community Meetings

We host two monthly community meetings across APAC and the Americas:

- **APAC-friendly meeting — second Wednesday of the month**: 9:00-10:00 AM Singapore time (UTC+8; the same local time in Beijing)
  - [Google Meet](https://meet.google.com/sed-jmht-ddm)
- **Americas-friendly meeting — fourth Wednesday of the month**: 8:00-9:00 PM Eastern Time (`America/New_York`) / 5:00-6:00 PM Pacific Time
  - [Google Meet](https://meet.google.com/wvm-vbfy-xzj)

## Contributing

New to the project? The **[Contributor Guide](https://vllm-sr.ai/community/contributor-guide)** explains how vLLM Semantic Router works, where you can help, and how to grow from your first pull request to maintainer.

When you are ready to contribute, start with **[CONTRIBUTING.md](CONTRIBUTING.md)**.

For repository-native development workflow and validation commands, use **[AGENTS.md](AGENTS.md)** as the entrypoint and **[tools/agent/docs/README.md](tools/agent/docs/README.md)** as the canonical index.

## Citation

If you find Semantic Router helpful in your research or projects, please consider citing it:

```
@misc{semanticrouter2025,
  title={vLLM Semantic Router},
  author={vLLM Semantic Router Team},
  year={2025},
  howpublished={\url{https://github.com/vllm-project/semantic-router}},
}
```

## Ecosystem & partnerships

An open ecosystem spanning research, infrastructure, and enterprise adoption.

<div align="center">
  <a href="https://vllm-sr.ai/#ecosystem">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="website/static/img/ecosystem/ecosystem-dark-theme.png">
      <img src="website/static/img/ecosystem/ecosystem-light-theme.png" alt="vLLM Semantic Router's growing ecosystem: AMD, Hugging Face, Microsoft, Intel, NVIDIA, Red Hat, IBM, Liquid, DaoCloud, Delta, MBZUAI, McGill, KR Labs, University of Chicago, UC Berkeley, UMass Boston, University of Illinois Chicago, National Taiwan University, New York University, UBS, AI21, Bayer, Dell, and Nutanix." width="100%"/>
    </picture>
  </a>
</div>
