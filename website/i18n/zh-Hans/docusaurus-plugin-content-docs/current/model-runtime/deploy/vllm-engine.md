---
title: vLLM 引擎
sidebar_label: vLLM 引擎
sidebar_position: 7
description: 在 CUDA 或 ROCm gfx942 GPU 上通过 vLLM 的 pooling runner 运行 Decision 2.0 骨干网络。
translation:
  source_commit: "c0f9cd78f2b98a755d35aed97d2bb61c5aa4eadf"
  source_file: "docs/model-runtime/deploy/vllm-engine.md"
  outdated: false
is_mtpe: true
---

# vLLM 引擎 {#vllm-engine}

可选的 `vllm` 引擎在模型运行时的进程内，通过 vLLM 的 pooling runner 运行
Decision 2.0 模型的解码器骨干网络。族的读出仍由运行时自己完成，所以请求和答案的
形式不变。Router 镜像不包含 vLLM，`--engine auto` 也不会选择它，所以需要按名称
选择它。

## 何时使用 {#when-to-use-it}

繁忙的 GPU 部署、每个请求的问题较少时，选择它。在一块 NVIDIA H200 上，每个请求一个问题、
16 或 64 个并发客户端时，它在 Decision 2.0 上每秒回答的请求数是 `native` 的 1.1 到 2.9 倍。
它在 ROCm 上的吞吐量还没有记录。

一次只处理一个请求、请求包含很多问题（`native` 会共享它们的上下文），或答案必须与 `native`
完全一致时，请继续使用 `native`。在 400 个问题的 MMLU-Pro 评测面板上，vllm 引擎让每个模型的
1 到 5 个选择发生改变；即使选择一致，概率也会不同。批次不变性没有测量。

## 支持的模型 {#supported-models}

| 模型 | 骨干网络 |
| --- | --- |
| [Kai-0.6B](../supported-models/decision-2/kai-0-6b) | Qwen3 |
| [Eos-0.8B](../supported-models/decision-2/eos-0-8b)、[Sol-2B](../supported-models/decision-2/sol-2b)、[Nox-4B](../supported-models/decision-2/nox-4b)、[Lux-9B](../supported-models/decision-2/lux-9b) | Qwen3.5 |
| [Vega-27B](../supported-models/decision-2/vega-27b) | Qwen3.5 加 LoRA |

其他模型在加载时都会被引擎拒绝：编码器、图像塔、门控适配器和量化检查点。

它在一块 CUDA GPU 或一块 ROCm gfx942 GPU（AMD Instinct MI300X、MI325X）上运行，并拒绝其他
设备。在 ROCm 上，Kai-0.6B 和 Eos-0.8B 在一块 MI300X 上检查过，各自的三个参考答案都一致。

## 安装与启动 {#install-and-serve}

vLLM 固定了自己的 PyTorch 版本，所以请在单独的环境中安装 `vllm` extra：

```bash
pip install "./src/model-runtime[vllm]"
vllm-srun serve vllm-sr/Decision-2.0-Kai-0.6B --engine vllm --device cuda:0 --port 8100
```

在 ROCm gfx942 上，请先在该环境中安装 ROCm 版 vLLM 以及与它匹配的 PyTorch 构建，因为只安装
extra 会装上 vLLM 默认的 CUDA 构建。然后安装 extra，并用 `--device rocm:0` 启动。MI300X 上的
检查使用 vLLM 0.35.0+rocm101 和 PyTorch 2.13.0+rocm10.1.0。Eos-0.8B 还需要 FLA 0.5.2，才能
使用它记录的内核选择。

- **显存：** 引擎按放置时为模型估算的显存（Kai-0.6B 约 4.2 GiB）来存放权重和 vLLM 的缓存。
  GPU 其余的显存留给其他模型。
- **首次启动：** vLLM 会编译骨干网络，并按 GPU 把结果缓存在 `VLLM_CACHE_ROOT`
  （默认 `~/.cache/vllm`）下；之后的启动会复用它。
- **共享上下文：** 关闭。引擎只运行填充后的行，`--enable-shared-context` 会在启动时失败。

## 用 `vllm serve` 运行 MOBIUS-1 {#mobius-1-with-vllm-serve}

`vllm serve` 也可以直接运行 [MOBIUS-1](../supported-models/mobius/mobius-1) 和
[MOBIUS-1 Flash](../supported-models/mobius/mobius-1-flash)，不需要模型运行时的服务器。请把本软件包安装到
vLLM 0.36.0 所在的环境中。vLLM 会找到其中的插件，并在自己的 `/v1/systemone` 和 `/v1/decisions` 上回答：

```bash
pip install ./src/model-runtime
vllm serve vllm-sr/mobius-1-flash
```

| | MOBIUS-1 | MOBIUS-1 Flash |
| --- | --- | --- |
| 软件包 | BF16 | BF16、FP8 和 INT4 |
| vLLM | 0.36.0 | 0.36 或更高版本 |
| 检查环境 | 一块 NVIDIA GB10 和一块 MI300X，使用 vLLM 的 Triton attention | 一块 MI300X，以及一块 NVIDIA GB10 上的 BF16 和 FP8 |

- **问题：** `choice`、`noul` 和 `score`。`/v1/systemone` 每个请求最多 4,096 个，与模型运行时相同；
  `/v1/decisions` 最多 200 个，这是 vLLM 自己的限制；
  [问题太多可能会降低准确率](../supported-models/mobius/many-questions)。它不支持图像、视频，也不支持 `box`、
  `span` 等扩展类型；这些请交给模型运行时。只要有一个问题无效，整个请求就会被拒绝。
- **置信度：** 答案的 `confidence` 是所选选项的概率，这是 vLLM 对其决策模型的规则。模型运行时会重新缩放它，
  让各选项概率相等时为 0，所以阈值不能直接沿用。
- **长度：** 最多 65,536 个 token，其中一个留给答案。vLLM 会按最长的提示预留内存，所以 `--max-model-len`
  不要设得比需要的更高；仅 MOBIUS-1 的权重就占 50 GiB。问题不超过 128 个（MOBIUS-1）或 64 个（Flash）时，
  提示还会列出这些问题；放不下时就省略这个列表，所以上限较低时，长请求的答案可能与模型运行时不同。
- **GPU：** 一块。
- **速度：** 不使用 FlashInfer 的内核时，vLLM 0.36.0 会为 MOBIUS-1 Flash 关闭前缀缓存，所以在 AMD GPU 上每个问题都会重新读取状态。模型运行时
  读取一次状态就能供许多问题共用，在一块 MI300X 上更快。一个有 4,096 个问题的 Flash 请求，每个问题前约有 7,000 个 token，
  在一块 NVIDIA GB10 上用了 10 分钟。在 MI300X 上会更久，所以在 AMD GPU 上问题很多时请使用模型运行时。

## 记录 {#records}

- [与 native 的答案对比](https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/docs/records/cuda-decision2-vllm-parity.md)：在一块 H200 上，
  400 个 MMLU-Pro 选择中有 1 到 5 个改变，重跑结果完全相同。
- [与 native 的速度对比](https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/docs/records/cuda-decision2-vllm-performance.md)：在一块 H200 上，
  单个请求、每个请求多个问题，以及 1 到 64 个并发客户端。
- [用 `vllm serve` 运行 MOBIUS-1 Flash](https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/docs/records/rocm-mobius-1-flash-vllm.md)：在一块 MI300X 上，
  与模型运行时的答案和速度对比，以及[一块 NVIDIA GB10 上的答案](https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/docs/records/cuda-mobius-1-flash-vllm.md)。
- [用 `vllm serve` 运行 MOBIUS-1](https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/docs/records/cuda-mobius-1-vllm.md)：在一块 NVIDIA GB10 上，
  与模型运行时的答案和速度对比。
