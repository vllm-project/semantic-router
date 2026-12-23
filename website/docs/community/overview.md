---
title: Contributing
description: How to contribute to vLLM Semantic Router, from where to start to the checks a pull request needs and the contributor guides.
---

# Contributing

Contributions are welcome across the Router, CLI, Dashboard, deployment assets,
documentation, and evaluation tools. The repository's
[CONTRIBUTING.md](https://github.com/vllm-project/semantic-router/blob/main/CONTRIBUTING.md)
is the authoritative workflow; this page is a short path to the checks most
contributors need.

## Before you start

- Search existing issues and pull requests before opening overlapping work.
- Read the nearest `AGENTS.md` before changing a module with local rules.
- Keep a pull request focused on one behavior or documentation outcome.
- Add or update tests when a change affects observable behavior.

## Local workflow

```bash
git clone https://github.com/vllm-project/semantic-router.git
cd semantic-router

make harness-bootstrap
make impact ENV=cpu CHANGED_FILES="path/to/changed-file"
```

`impact` reports ownership, minimum checks, and candidate CI or E2E work for
the changed paths. It does not choose a development procedure. Use `ENV=amd`
only for ROCm-specific behavior.

For the default local image workflow:

```bash
make vllm-sr-dev
VLLM_SR_IMAGE=ghcr.io/vllm-project/semantic-router/vllm-sr:latest \
  vllm-sr serve --image-pull-policy never
```

See the [Development Guide](./development) for targeted tests and runtime
commands.

## Before opening a pull request

Contributors without repository write access are limited to six open pull
requests, including drafts. See
[pull request limits](https://github.com/vllm-project/semantic-router/blob/main/CONTRIBUTING.md#submit-a-pull-request)
in the contributor guide.

Run the checks reported for your change. These repository-wide entrypoints are
useful when their scope matches your work:

```bash
make check CHANGED_FILES="path/to/changed-file"
make ci-full  # high-risk changes or full local PR parity
```

Every commit in a pull request must include a Developer Certificate of Origin
sign-off:

```bash
git commit -s -m "describe the change"
```

In the pull request, explain the problem, the user-visible result, and the
validation you ran. Include screenshots only when they help reviewers evaluate
a visual change.

## Contributor guides

- [Model and Provider Day-0 Support](./model-provider-day-0-support)
- [Development Guide](./development)
- [Documentation Guide](./documentation)
- [Code Style and Quality](./code-style)
- [Architecture overview](/docs/overview/semantic-router-overview)
