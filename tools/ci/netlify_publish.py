#!/usr/bin/env python3
"""Publish a Netlify site from main through its build hook, and wait for the outcome.

A push builds nothing: the ignore rule in each site's netlify.toml skips it. Netlify runs a
build that a hook asks for whatever that rule says.
"""

from __future__ import annotations

import json
import os
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

API = "https://api.netlify.com/api/v1"
HOOK_TITLE = "scheduled-publish"
POLL_SECONDS = 20
WAIT_SECONDS = 25 * 60


class PublishError(RuntimeError):
    """A safe, credential-free error for workflow logs and summaries."""


def request(url: str, token: str | None = None, *, method: str = "GET"):
    headers = {"User-Agent": "vllm-sr-publish"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = b"{}" if method == "POST" else None
    try:
        with urlopen(
            Request(url, data=data, method=method, headers=headers), timeout=30
        ) as response:
            body = response.read()
        return json.loads(body) if body.strip() and method == "GET" else None
    except HTTPError as error:
        raise PublishError(f"Netlify returned HTTP {error.code}.") from None
    except (URLError, OSError, ValueError):
        raise PublishError(
            "The Netlify request failed or returned invalid JSON."
        ) from None


def summary(message: str) -> None:
    print(message)
    if path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(path, "a", encoding="utf-8") as output:
            output.write(message + "\n")


def find_deploy(token: str, site: str, title: str) -> dict | None:
    deploys = request(f"{API}/sites/{site}/deploys?per_page=50", token)
    return next((deploy for deploy in deploys if deploy.get("title") == title), None)


def publish(token: str, site: str, commit: str, run: str, *, sleep=time.sleep) -> str:
    live = request(f"{API}/sites/{site}", token).get("published_deploy") or {}
    if live.get("commit_ref") == commit:
        return f"`{commit[:12]}` is already live."
    hooks = request(f"{API}/sites/{site}/build_hooks", token)
    hook = next((hook for hook in hooks if hook.get("title") == HOOK_TITLE), None)
    if hook is None:
        raise PublishError(f"The Netlify site has no build hook named {HOOK_TITLE}.")
    title = f"Scheduled publish {run}"
    request(f"{hook['url']}?{urlencode({'trigger_title': title})}", method="POST")
    for _ in range(WAIT_SECONDS // POLL_SECONDS):
        sleep(POLL_SECONDS)
        deploy = find_deploy(token, site, title) or {}
        if deploy.get("state") == "ready":
            return f"Published `{(deploy.get('commit_ref') or '')[:12]}`."
        if deploy.get("state") == "error":
            raise PublishError(
                f"The build failed: {deploy.get('error_message') or 'see its Netlify log'}"
            )
    raise PublishError(f"No result after {WAIT_SECONDS // 60} minutes.")


def main() -> int:
    token, site = os.environ.get("NETLIFY_AUTH_TOKEN"), os.environ.get(
        "NETLIFY_SITE_ID"
    )
    name = os.environ.get("SITE_NAME", "site")
    if not token or not site:
        summary(f"{name}: configure NETLIFY_AUTH_TOKEN and the site ID variable.")
        return 1
    run = f"{os.environ['GITHUB_RUN_ID']}.{os.environ.get('GITHUB_RUN_ATTEMPT', '1')}"
    try:
        summary(f"{name}: {publish(token, site, os.environ['GITHUB_SHA'], run)}")
    except PublishError as error:
        summary(f"{name}: {error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
