"""GitHub API adapters for community lifecycle policy enforcement."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote, urlparse

from community_lifecycle_policy import (
    ACCEPTED,
    API_PAGE_SIZE,
    ASSIGNMENT_COMMAND_EVENT,
    ISSUE_DELIVERY_STATE_LABELS,
    MAINTAINER_PERMISSIONS,
    NEEDS_ACCEPTANCE,
    OWNER_LABELS,
    PR_STATE_LABELS,
    PROTECTED_ISSUE_LABELS,
    RELEASE_BLOCKER,
    WORKGROUP_LABELS,
    WORKGROUP_OPTIONS,
    IssuePlan,
    PullRequestEvaluation,
    assignment_command,
    evaluate_issue_acceptance,
    evaluate_pull_request,
    extract_related_issue_numbers,
    label_names,
    normalize_delivery_state,
    plan_issue,
    plan_issue_kind,
    title_format_error,
)
from community_reviewers import (
    DEFAULT_REVIEWERS,
    desired_workgroup_reviewer,
    workgroup_reviewers,
)

# gh prints "message (HTTP 502)" for a JSON error and a bare "HTTP 502" otherwise.
SERVER_ERROR = re.compile(
    r"(?:\(HTTP |^gh: HTTP )(5[0-9]{2})\)?\s*\Z", flags=re.MULTILINE
)
RETRY_DELAYS_SECONDS: tuple[int, ...] = (5, 15, 45)
RETRY_BUDGET_SECONDS = 120

# Requests the acceptance sweep leaves to every other workflow sharing the
# repository's Actions token, whose hourly budget is about a thousand.
API_RESERVE_REQUESTS = 300


def is_read(method: str, endpoint: str, payload: dict[str, Any] | None) -> bool:
    """A GET, or a GraphQL query, which travels as a POST but only reads."""

    if method == "GET":
        return True
    query = (payload or {}).get("query") or ""
    return endpoint == "graphql" and query.lstrip().startswith("query")


class GitHubClient:
    """Call ``gh api`` and remember the token's remaining REST budget."""

    retry_budget_seconds = RETRY_BUDGET_SECONDS

    def __init__(self) -> None:
        self.rate_limit_remaining: int | None = None

    def request(
        self,
        endpoint: str,
        *,
        method: str = "GET",
        payload: dict[str, Any] | None = None,
        ignore_not_found: bool = False,
        ignore_unprocessable: bool = False,
    ) -> Any:
        command = ["gh", "api", endpoint, "--method", method, "--include"]
        if payload is not None:
            command.extend(["--input", "-"])
        read = is_read(method, endpoint, payload)
        delays = iter(RETRY_DELAYS_SECONDS)
        while True:
            result = subprocess.run(
                command,
                input=json.dumps(payload) if payload is not None else None,
                text=True,
                capture_output=True,
                check=False,
            )
            headers, body = split_http_response(result.stdout)
            remaining = headers.get("x-ratelimit-remaining", "")
            # GraphQL's separate pool must not replace the REST reserve.
            if (
                remaining.isdigit()
                and headers.get("x-ratelimit-resource", "core") == "core"
            ):
                self.rate_limit_remaining = int(remaining)
            if result.returncode == 0:
                return json.loads(body) if body.strip() else None
            if ignore_not_found and "HTTP 404" in result.stderr:
                return None
            if ignore_unprocessable and "HTTP 422" in result.stderr:
                sys.stderr.write(result.stderr)
                return None
            server_error = SERVER_ERROR.search(result.stderr[-256:])
            delay = next(delays, None)
            # A write that failed with a 5xx may already have landed, so only reads wait.
            if (
                not read
                or server_error is None
                or delay is None
                or delay > self.retry_budget_seconds
            ):
                sys.stderr.write(result.stderr)
                raise SystemExit(result.returncode)
            print(
                f"::warning::GitHub returned HTTP {server_error[1]} for a read;"
                f" retrying in {delay} seconds."
            )
            self.retry_budget_seconds -= delay
            time.sleep(delay)


def split_http_response(output: str) -> tuple[dict[str, str], str]:
    """Split ``gh api --include`` output into lower-cased headers and the body."""

    if not output.startswith("HTTP/"):
        return {}, output
    ends = [
        (index, len(separator))
        for separator in ("\r\n\r\n", "\n\n")
        if (index := output.find(separator)) >= 0
    ]
    index, length = min(ends) if ends else (len(output), 0)
    headers: dict[str, str] = {}
    for line in output[:index].splitlines()[1:]:
        name, separator, value = line.partition(":")
        if separator:
            headers[name.strip().lower()] = value.strip()
    return headers, output[index + length :]


def repository_name(event: dict[str, Any]) -> str:
    value = os.environ.get("GITHUB_REPOSITORY")
    if value:
        return value
    return event["repository"]["full_name"]


def validate_title_event(event: dict[str, Any]) -> None:
    """Validate the issue or pull-request title carried by one webhook event."""

    item = event.get("pull_request") or event.get("issue") or {}
    error = title_format_error(item.get("title"))
    if error:
        print(f"::error::{error}")
        raise SystemExit(1)


def actor_can_manage(client: GitHubClient, repo: str, actor: str | None) -> bool:
    if not actor:
        return False
    if actor == "github-actions[bot]":
        return True
    result = client.request(
        f"repos/{repo}/collaborators/{quote(actor, safe='')}/permission",
        ignore_not_found=True,
    )
    return (result or {}).get("permission") in MAINTAINER_PERMISSIONS


def add_labels(client: GitHubClient, repo: str, number: int, labels: set[str]) -> None:
    if labels:
        client.request(
            f"repos/{repo}/issues/{number}/labels",
            method="POST",
            payload={"labels": sorted(labels)},
        )


def remove_labels(
    client: GitHubClient, repo: str, number: int, labels: set[str]
) -> None:
    for label in sorted(labels):
        client.request(
            f"repos/{repo}/issues/{number}/labels/{quote(label, safe='')}",
            method="DELETE",
            ignore_not_found=True,
        )


def comment_once(
    client: GitHubClient, repo: str, number: int, code: str, message: str
) -> None:
    marker = f"<!-- community-lifecycle:{code} -->"
    comments = (
        client.request(f"repos/{repo}/issues/{number}/comments?per_page=100") or []
    )
    if any(marker in (comment.get("body") or "") for comment in comments):
        return
    client.request(
        f"repos/{repo}/issues/{number}/comments",
        method="POST",
        payload={"body": f"{marker}\n{message}"},
    )


def apply_issue_plan(
    client: GitHubClient,
    repo: str,
    number: int,
    issue: dict[str, Any],
    *,
    event_action: str = "",
    event_label: str | None = None,
    actor_can_manage: bool = False,
) -> None:
    """Apply the lifecycle plan for one freshly read issue."""

    plan = plan_issue(
        issue,
        event_action=event_action,
        event_label=event_label,
        actor_can_manage=actor_can_manage,
    )

    remove_labels(client, repo, number, plan.remove_labels)
    add_labels(client, repo, number, plan.add_labels)
    if plan.clear_milestone:
        client.request(
            f"repos/{repo}/issues/{number}",
            method="PATCH",
            payload={"milestone": None},
        )
    if plan.remove_assignees:
        client.request(
            f"repos/{repo}/issues/{number}/assignees",
            method="DELETE",
            payload={"assignees": sorted(plan.remove_assignees)},
        )
    for code, message in plan.comments:
        comment_once(client, repo, number, code, message)


def sync_issue(
    client: GitHubClient,
    repo: str,
    number: int,
    *,
    event_action: str = "",
    event_label: str | None = None,
    actor_can_manage: bool = False,
) -> None:
    """Fetch one issue and apply its current label plan."""

    issue = client.request(f"repos/{repo}/issues/{number}", ignore_not_found=True)
    if not issue:
        return
    apply_issue_plan(
        client,
        repo,
        number,
        issue,
        event_action=event_action,
        event_label=event_label,
        actor_can_manage=actor_can_manage,
    )


def sync_issue_event(client: GitHubClient, event: dict[str, Any]) -> None:
    repo = repository_name(event)
    number = int(event["issue"]["number"])
    event_action = event.get("action", "")
    event_label = (event.get("label") or {}).get("name")
    sender = (event.get("sender") or {}).get("login")
    sync_issue(
        client,
        repo,
        number,
        event_action=event_action,
        event_label=event_label,
        actor_can_manage=(
            event_action in {"labeled", "unlabeled"}
            and event_label in PROTECTED_ISSUE_LABELS
            and actor_can_manage(client, repo, sender)
        ),
    )


def sync_issue_assignment_event(client: GitHubClient, event: dict[str, Any]) -> None:
    """Reconcile delivery state after ``/assign`` or ``/unassign``.

    GitHub suppresses the ``issues.assigned`` and ``issues.unassigned`` runs for
    writes made with the workflow token, so the command job reads the issue back
    instead of waiting for a lifecycle event.
    """

    body = (event.get("comment") or {}).get("body")
    if assignment_command(body) is None:
        print(
            "::notice::Only `/assign` and `/unassign` comments reconcile "
            "issue assignment state."
        )
        return
    repo = repository_name(event)
    issue_payload = event.get("issue") or {}
    if issue_payload.get("pull_request") is not None:
        return
    number = int(issue_payload["number"])
    issue = client.request(f"repos/{repo}/issues/{number}", ignore_not_found=True)
    if not issue or issue.get("pull_request") is not None:
        return
    apply_issue_plan(
        client,
        repo,
        number,
        issue,
        event_action=ASSIGNMENT_COMMAND_EVENT,
    )


def sync_released_issue(client: GitHubClient, repo: str, number: int) -> None:
    """Apply only delivery labels, never ownership or acceptance changes."""

    # A claim can land between the read and the label write. Recheck once
    # after a change so a delayed DELETE cannot erase the new claim's label.
    for _ in range(2):
        issue = client.request(f"repos/{repo}/issues/{number}", ignore_not_found=True)
        if not issue or issue.get("state") != "open" or "pull_request" in issue:
            return
        labels = label_names(issue)
        if ACCEPTED not in labels:
            return

        plan = IssuePlan()
        normalize_delivery_state(
            plan,
            labels,
            accepted=True,
            workgroups=labels.intersection(WORKGROUP_LABELS),
            assignees={user["login"] for user in issue["assignees"]},
        )
        remove = plan.remove_labels & labels
        add = plan.add_labels - labels
        if not remove and not add:
            return
        remove_labels(client, repo, number, remove)
        add_labels(client, repo, number, add)


def sync_released_issues(client: GitHubClient, event: dict[str, Any]) -> None:
    """Reconcile this sweep's successful releases, independently per issue."""

    repo = repository_name(event)
    failed = []
    for number in map(int, os.environ["RELEASED_ISSUES"].split()):
        try:
            sync_released_issue(client, repo, number)
        except SystemExit:
            # GitHubClient exits on API errors. Still process the other releases.
            failed.append(f"#{number}")
    if failed:
        raise SystemExit(f"Failed to reconcile released issues: {', '.join(failed)}")


def sync_labeled_closed_issues(client: GitHubClient, repo: str) -> None:
    """Sweep closed issues that still carry a stale delivery-state label."""

    numbers: set[int] = set()
    for label in sorted(ISSUE_DELIVERY_STATE_LABELS):
        page = 1
        while True:
            issues = (
                client.request(
                    f"repos/{repo}/issues?state=closed"
                    f"&labels={quote(label, safe='')}"
                    f"&per_page={API_PAGE_SIZE}&page={page}"
                )
                or []
            )
            numbers.update(
                int(issue["number"]) for issue in issues if "pull_request" not in issue
            )
            if len(issues) < API_PAGE_SIZE:
                break
            page += 1
    for number in sorted(numbers):
        sync_issue(client, repo, number)


def sync_issue_queue(client: GitHubClient, event: dict[str, Any]) -> None:
    sync_labeled_closed_issues(client, repository_name(event))


def sync_issue_kind_event(client: GitHubClient, event: dict[str, Any]) -> None:
    """Synchronize only structural kind metadata for a title-only edit."""

    repo = repository_name(event)
    number = int(event["issue"]["number"])
    issue = client.request(f"repos/{repo}/issues/{number}")
    plan = plan_issue_kind(issue)
    remove_labels(client, repo, number, plan.remove_labels)
    add_labels(client, repo, number, plan.add_labels)


def issue_acceptance_actors(client: GitHubClient, repo: str, number: int) -> set[str]:
    """Return the authors of every exact ``/accept`` comment on one issue."""

    actors: set[str] = set()
    page = 1
    while True:
        comments = (
            client.request(
                f"repos/{repo}/issues/{number}/comments"
                f"?per_page={API_PAGE_SIZE}&page={page}"
            )
            or []
        )
        for comment in comments:
            actor = (comment.get("user") or {}).get("login")
            if comment.get("body") == "/accept" and actor:
                actors.add(actor)
        if len(comments) < API_PAGE_SIZE:
            return actors
        page += 1


def linked_open_pull_requests(
    client: GitHubClient, repo: str, number: int
) -> list[int]:
    """List this repository's open pull requests that reference one issue."""

    numbers: set[int] = set()
    page = 1
    while True:
        events = (
            client.request(
                f"repos/{repo}/issues/{number}/timeline"
                f"?per_page={API_PAGE_SIZE}&page={page}"
            )
            or []
        )
        for event in events:
            source = (event.get("source") or {}).get("issue") or {}
            if (
                event.get("event") == "cross-referenced"
                and source.get("pull_request")
                and source.get("state") == "open"
                and urlparse(source.get("repository_url") or "").path
                == f"/repos/{repo}"
            ):
                numbers.add(int(source["number"]))
        if len(events) < API_PAGE_SIZE:
            return sorted(numbers)
        page += 1


def acceptance_actor_can_manage(
    client: GitHubClient,
    repo: str,
    actors: set[str],
    permission_cache: dict[str, bool],
) -> bool:
    """Return whether any command actor is authorized, failing closed on API errors."""

    permission_failed = False
    for actor in sorted(actors):
        try:
            if actor not in permission_cache:
                permission_cache[actor] = actor_can_manage(client, repo, actor)
            if permission_cache[actor]:
                return True
        except (Exception, SystemExit):
            permission_failed = True
    if permission_failed:
        raise RuntimeError(
            "Could not verify every `/accept` actor's repository permission."
        )
    return False


def reconcile_acceptance_candidate(
    client: GitHubClient,
    repo: str,
    number: int,
    actors: set[str],
    permission_cache: dict[str, bool],
) -> str:
    """Fetch, validate, and reconcile one deduplicated acceptance candidate."""

    issue = client.request(f"repos/{repo}/issues/{number}", ignore_not_found=True)
    if not issue:
        print(
            f"::warning title=Issue #{number} skipped::"
            "The issue is no longer available."
        )
        return "skipped"
    if issue.get("pull_request"):
        print(
            f"::notice title=Issue #{number} skipped::"
            "Exact `/accept` comments on pull requests do not accept issues."
        )
        return "skipped"

    labels = label_names(issue)
    if ACCEPTED in labels and NEEDS_ACCEPTANCE not in labels:
        print(
            f"::notice title=Issue #{number} already synchronized::"
            f"{ACCEPTED} is present and {NEEDS_ACCEPTANCE} is absent."
        )
        return "synchronized"

    evaluation = evaluate_issue_acceptance(
        issue,
        actor_can_manage=acceptance_actor_can_manage(
            client,
            repo,
            actors,
            permission_cache,
        ),
    )
    if not evaluation.valid:
        print(f"::warning title=Issue #{number} not accepted::{evaluation.error}")
        return "skipped"

    add_labels(client, repo, number, {ACCEPTED})
    remove_labels(client, repo, number, {NEEDS_ACCEPTANCE})
    print(
        f"::notice title=Issue #{number} accepted::"
        f"Added {ACCEPTED} and removed {NEEDS_ACCEPTANCE}."
    )
    return "accepted"


def reconciliation_failure_message(error: BaseException) -> str:
    if isinstance(error, SystemExit):
        return "A GitHub API request failed; see the preceding `gh api` error."
    return str(error) or "A GitHub API request failed."


def accept_issue_event(client: GitHubClient, event: dict[str, Any]) -> None:
    """Reconcile the commented issue, then the open pull requests that link it."""

    comment = event.get("comment") or {}
    if (comment.get("body") or "") != "/accept":
        print("::error::The acceptance command must be exactly `/accept`.")
        raise SystemExit(1)

    repo = repository_name(event)
    number = int(event["issue"]["number"])
    # Read the decisions back instead of trusting the payload, so an `/accept`
    # edited or deleted before this job runs is withdrawn.
    actors = issue_acceptance_actors(client, repo, number)
    if not actors:
        print(
            f"::notice title=Issue #{number} skipped::"
            "No exact `/accept` comment remains on the issue."
        )
        return
    result = reconcile_acceptance_candidate(client, repo, number, actors, {})
    if result == "skipped":
        return

    failures = 0
    for pull_request in linked_open_pull_requests(client, repo, number):
        try:
            sync_pull_request(client, repo, pull_request)
        except (Exception, SystemExit) as error:
            failures += 1
            print(
                f"::error title=Pull request #{pull_request} sync failed::"
                f"{reconciliation_failure_message(error)}"
            )
    if failures:
        raise SystemExit(1)


ACCEPTANCE_QUEUE_QUERY = """
  query ($owner: String!, $repo: String!, $label: String!, $since: DateTime,
         $cursor: String) {
    repository(owner: $owner, name: $repo) {
      issues(
        first: 50
        after: $cursor
        states: OPEN
        labels: [$label]
        filterBy: {since: $since}
        orderBy: {field: UPDATED_AT, direction: DESC}
      ) {
        pageInfo { hasNextPage endCursor }
        nodes {
          number
          comments(last: 100) {
            totalCount
            nodes { body author { __typename login } }
          }
        }
      }
    }
  }
"""


def accept_actors(comments: list[dict[str, Any]]) -> set[str]:
    """Return the REST logins of the authors of exact ``/accept`` comments."""

    actors: set[str] = set()
    for comment in comments:
        author = comment.get("author") or {}
        login = author.get("login")
        if comment.get("body") == "/accept" and login:
            # GraphQL drops the "[bot]" suffix that REST keeps on app logins.
            actors.add(f"{login}[bot]" if author.get("__typename") == "Bot" else login)
    return actors


def acceptance_sweep_candidates(
    client: GitHubClient, repo: str, since: str | None
) -> list[tuple[int, set[str] | None]]:
    """List open ``needs-acceptance`` issues with their ``/accept`` actors.

    Newest activity comes first. Each request returns fifty issues with their
    latest hundred comments; ``None`` marks a longer thread, whose comments the
    sweep reads separately. The list is complete before any write because
    accepting an issue removes it from the queue being paged.
    """

    owner, name = repo.split("/", 1)
    candidates: list[tuple[int, set[str] | None]] = []
    cursor: str | None = None
    while True:
        result = client.request(
            "graphql",
            method="POST",
            payload={
                "query": ACCEPTANCE_QUEUE_QUERY,
                "variables": {
                    "owner": owner,
                    "repo": name,
                    "label": NEEDS_ACCEPTANCE,
                    "since": since,
                    "cursor": cursor,
                },
            },
        )
        issues = result["data"]["repository"]["issues"]
        for issue in issues["nodes"]:
            thread = issue["comments"]
            complete = thread["totalCount"] <= len(thread["nodes"])
            candidates.append(
                (
                    int(issue["number"]),
                    accept_actors(thread["nodes"]) if complete else None,
                )
            )
        if not issues["pageInfo"]["hasNextPage"]:
            return candidates
        cursor = issues["pageInfo"]["endCursor"]


def sweep_issue_acceptance(
    client: GitHubClient,
    repo: str,
    *,
    since: str | None,
    reserve: int,
) -> None:
    """Backfill missed ``/accept`` decisions without spending the API budget.

    The queue is read through GraphQL, so only an issue with an ``/accept``
    costs REST requests, a few each. The sweep stops before one once the
    token's remaining REST budget reaches ``reserve``. Accepted issues leave
    ``needs-acceptance``, so the next run resumes with the rest.
    """

    candidates = acceptance_sweep_candidates(client, repo, since)
    permission_cache: dict[str, bool] = {}
    results = {"accepted": 0, "synchronized": 0, "skipped": 0, "uncommanded": 0}
    failures = 0
    window = f"updated since {since}" if since else "open"
    print(f"::notice::Found {len(candidates)} {window} issue(s) awaiting acceptance.")
    for index, (number, queued_actors) in enumerate(candidates):
        remaining = client.rate_limit_remaining
        if remaining is not None and remaining <= reserve:
            print(
                f"::notice::Stopped with {remaining} API requests left "
                f"(reserve {reserve}); {len(candidates) - index} issue(s) "
                "remain for the next run."
            )
            break
        try:
            actors = (
                issue_acceptance_actors(client, repo, number)
                if queued_actors is None
                else queued_actors
            )
            if not actors:
                results["uncommanded"] += 1
                continue
            result = reconcile_acceptance_candidate(
                client,
                repo,
                number,
                actors,
                permission_cache,
            )
            results[result] += 1
        except (Exception, SystemExit) as error:
            failures += 1
            print(
                f"::error title=Issue #{number} reconciliation failed::"
                f"{reconciliation_failure_message(error)}"
            )

    print(
        "::notice::Acceptance sweep complete: "
        f"{results['accepted']} accepted, "
        f"{results['synchronized']} already synchronized, "
        f"{results['skipped']} skipped, "
        f"{results['uncommanded']} without `/accept`, {failures} failed."
    )
    if failures:
        raise SystemExit(1)


def accept_issue_queue(client: GitHubClient, event: dict[str, Any]) -> None:
    """Run the scheduled or manual acceptance backfill."""

    lookback_hours = int(os.environ.get("ACCEPTANCE_SWEEP_LOOKBACK_HOURS") or "0")
    since = None
    if lookback_hours > 0:
        start = datetime.now(timezone.utc) - timedelta(hours=lookback_hours)
        since = start.strftime("%Y-%m-%dT%H:%M:%SZ")
    sweep_issue_acceptance(
        client,
        repository_name(event),
        since=since,
        reserve=int(
            os.environ.get("COMMUNITY_API_RESERVE") or str(API_RESERVE_REQUESTS)
        ),
    )


PULL_REQUEST_GRAPH_FIELDS = """
        reviewDecision
        mergeStateStatus
        reviewRequests(first: 100) {
          nodes { requestedReviewer { ... on User { login } } }
        }
        latestReviews(first: 100) { nodes { author { login } } }
        closingIssuesReferences(first: 20) { nodes { number } }
        commits(last: 1) {
          nodes { commit { statusCheckRollup { state } } }
        }
"""

PULL_REQUEST_SNAPSHOT_FIELDS = """
        title body state isDraft
        author { __typename login }
        labels(first: 100) {
          nodes { name }
          pageInfo { hasNextPage }
        }
        milestone { number }
"""

PULL_REQUEST_QUERY = """
  query ($owner: String!, $repo: String!, $number: Int!) {
    repository(owner: $owner, name: $repo) {
      pullRequest(number: $number) {
%s
      }
    }
  }
"""

PR_SWEEP_BATCH_SIZE = 5


def pull_request_graph(
    client: GitHubClient,
    repo: str,
    number: int,
    *,
    include_snapshot: bool = False,
    reject_partial: bool = False,
) -> dict[str, Any]:
    """Read the closing references and review signals of one pull request."""

    owner, name = repo.split("/", 1)
    fields = PULL_REQUEST_GRAPH_FIELDS
    if include_snapshot:
        fields += PULL_REQUEST_SNAPSHOT_FIELDS
    result = client.request(
        "graphql",
        method="POST",
        payload={
            "query": PULL_REQUEST_QUERY % fields,
            "variables": {"owner": owner, "repo": name, "number": number},
        },
    )
    if (include_snapshot or reject_partial) and (result or {}).get("errors"):
        return {}
    repository = ((result or {}).get("data") or {}).get("repository") or {}
    return repository.get("pullRequest") or {}


def has_pull_request_graph_signals(graph: dict[str, Any]) -> bool:
    """Distinguish fields GitHub left out from explicitly empty results."""
    if not {"reviewDecision", "mergeStateStatus"} <= graph.keys():
        return False
    for connection, field in (
        ("reviewRequests", "requestedReviewer"),
        ("latestReviews", "author"),
        ("closingIssuesReferences", "number"),
        ("commits", "commit"),
    ):
        connection_data = graph.get(connection)
        nodes = (
            connection_data.get("nodes") if isinstance(connection_data, dict) else None
        )
        if not isinstance(nodes, list) or any(
            not isinstance(node, dict) or field not in node for node in nodes
        ):
            return False
    if any(
        node["author"] is not None and not (node["author"] or {}).get("login")
        for node in graph["latestReviews"]["nodes"]
    ):
        return False
    if any(
        not isinstance(node["number"], int)
        for node in graph["closingIssuesReferences"]["nodes"]
    ):
        return False
    for node in graph["commits"]["nodes"]:
        commit = node["commit"] or {}
        if "statusCheckRollup" not in commit:
            return False
        rollup = commit["statusCheckRollup"]
        if rollup is not None and "state" not in rollup:
            return False
    return True


def pull_request_from_graph(
    graph: dict[str, Any], number: int
) -> dict[str, Any] | None:
    """Project a complete GraphQL snapshot into the existing PR policy inputs."""
    fields = {"title", "body", "state", "isDraft", "author", "labels", "milestone"}
    if not fields <= graph.keys() or not has_pull_request_graph_signals(graph):
        return None
    state = graph["state"]
    if not isinstance(graph["isDraft"], bool) or state not in {
        "OPEN",
        "CLOSED",
        "MERGED",
    }:
        return None
    if (
        state == "OPEN"
        and not graph["isDraft"]
        and graph["mergeStateStatus"] in {None, "UNKNOWN"}
    ):
        return None
    label_connection = graph["labels"] or {}
    labels = label_connection.get("nodes")
    if (
        (label_connection.get("pageInfo") or {}).get("hasNextPage") is not False
        or not isinstance(labels, list)
        or any(not label or not label.get("name") for label in labels)
    ):
        return None

    author = graph["author"] or {}
    login = author.get("login")
    author_type = author.get("__typename")
    if graph["author"] is not None and not (author_type and login):
        return None
    if graph["milestone"] is not None and not isinstance(
        graph["milestone"].get("number"), int
    ):
        return None
    if author_type == "Bot" and login and not login.endswith("[bot]"):
        login += "[bot]"
    return {
        "number": number,
        "title": graph["title"],
        "body": graph["body"],
        "state": "open" if state == "OPEN" else "closed",
        "draft": graph["isDraft"],
        "user": {"login": login, "type": author_type},
        "labels": labels,
        "milestone": graph["milestone"],
    }


def pull_request_graph_batch(
    client: GitHubClient, repo: str, numbers: list[int]
) -> dict[str, Any]:
    """Load sweep signals and fields that detect stale REST list data."""
    owner, name = repo.split("/", 1)
    fields = "\n".join(
        f"pr{number}: pullRequest(number: {number}) {{"
        f" state isDraft updatedAt headRefOid {PULL_REQUEST_GRAPH_FIELDS} }}"
        for number in numbers
    )
    result = client.request(
        "graphql",
        method="POST",
        payload={
            "query": "query ($owner: String!, $repo: String!) {"
            " repository(owner: $owner, name: $repo) {\n" + fields + "\n} }",
            "variables": {"owner": owner, "repo": name},
        },
    )
    if not result or result.get("errors"):
        return {}
    return (result.get("data") or {}).get("repository") or {}


def linked_issues_for_pull_request(
    client: GitHubClient,
    repo: str,
    pull_request: dict[str, Any],
    graph: dict[str, Any] | None = None,
    *,
    issue_cache: dict[int, dict[str, Any] | None] | None = None,
) -> list[dict[str, Any]]:
    if graph is None:
        graph = pull_request_graph(client, repo, int(pull_request["number"]))
    closing_references = graph.get("closingIssuesReferences") or {}
    nodes = closing_references.get("nodes") or []
    issue_numbers = {int(node["number"]) for node in nodes}
    issue_numbers.update(
        extract_related_issue_numbers(
            pull_request.get("title"),
            pull_request.get("body"),
            repository=repo,
        )
    )
    if issue_cache is None:
        issue_cache = {}
    issues = []
    for issue_number in sorted(issue_numbers):
        if issue_number not in issue_cache:
            issue_cache[issue_number] = client.request(
                f"repos/{repo}/issues/{issue_number}",
                ignore_not_found=True,
            )
        issue = issue_cache[issue_number]
        if issue and not issue.get("pull_request"):
            issues.append(issue)
    return issues


def pull_request_signals(graph: dict[str, Any]) -> dict[str, str | None]:
    commits = (graph.get("commits") or {}).get("nodes") or []
    commit = (commits[-1] if commits else {}).get("commit") or {}
    rollup = commit.get("statusCheckRollup") or {}
    return {
        "review_decision": graph.get("reviewDecision"),
        "merge_state": graph.get("mergeStateStatus"),
        "checks_state": rollup.get("state"),
    }


def merge_state_can_change_label(
    pull_request: dict[str, Any],
    linked: list[dict[str, Any]],
    signals: dict[str, str | None],
    state_label: str,
) -> bool:
    return any(
        evaluate_pull_request(
            pull_request, linked, **{**signals, "merge_state": merge_state}
        ).state_label
        != state_label
        for merge_state in ("DIRTY", "CLEAN", None)
    )


def validate_pull_request_event(client: GitHubClient, event: dict[str, Any]) -> None:
    pull_request = event["pull_request"]
    if (
        pull_request.get("draft")
        or (pull_request.get("user") or {}).get("type") == "Bot"
    ):
        return
    repo = repository_name(event)
    linked = linked_issues_for_pull_request(client, repo, pull_request)
    evaluation = evaluate_pull_request(pull_request, linked)
    if not evaluation.valid:
        for error in evaluation.errors:
            print(f"::error::{error}")
        raise SystemExit(1)


def sync_pull_request(
    client: GitHubClient,
    repo: str,
    number: int,
    *,
    validation_succeeded: bool = True,
    issue_cache: dict[int, dict[str, Any] | None] | None = None,
    prefer_snapshot: bool = False,
) -> None:
    pull_request = None
    if prefer_snapshot:
        try:
            graph = pull_request_graph(client, repo, number, include_snapshot=True)
        except SystemExit:
            # A missing or unavailable node still uses the established lookup.
            graph = {}
        pull_request = pull_request_from_graph(graph, number)
    if pull_request is None:
        pull_request = client.request(
            f"repos/{repo}/pulls/{number}", ignore_not_found=True
        )
        if not pull_request:
            return
        graph = pull_request_graph(client, repo, number, reject_partial=prefer_snapshot)
        if prefer_snapshot and not has_pull_request_graph_signals(graph):
            print(
                f"::notice::Skipping PR #{number} after an incomplete reconciliation read."
            )
            return
    linked = linked_issues_for_pull_request(
        client, repo, pull_request, graph, issue_cache=issue_cache
    )
    signals = pull_request_signals(graph)
    evaluation = evaluate_pull_request(
        pull_request,
        linked,
        validation_succeeded=validation_succeeded,
        **signals,
    )
    if (
        prefer_snapshot
        and pull_request.get("state") == "open"
        and signals["merge_state"] in {None, "UNKNOWN"}
        and merge_state_can_change_label(
            pull_request, linked, signals, evaluation.state_label
        )
    ):
        print(f"::notice::Skipping PR #{number} until its merge state is known.")
        return
    apply_pull_request_evaluation(client, repo, number, pull_request, graph, evaluation)


def apply_pull_request_evaluation(
    client: GitHubClient,
    repo: str,
    number: int,
    pull_request: dict[str, Any],
    graph: dict[str, Any],
    evaluation: PullRequestEvaluation,
) -> None:
    current_labels = label_names(pull_request)
    desired_state = (
        {evaluation.state_label} if pull_request.get("state") == "open" else set()
    )
    remove = current_labels.intersection(PR_STATE_LABELS) - desired_state
    add = desired_state - current_labels

    current_owners = current_labels.intersection(OWNER_LABELS)
    desired_owners = {evaluation.owner_label} if evaluation.owner_label else set()
    remove.update(current_owners - desired_owners)
    add.update(desired_owners - current_owners)
    if evaluation.release_blocker:
        add.add(RELEASE_BLOCKER)
    else:
        remove.add(RELEASE_BLOCKER)

    remove_labels(client, repo, number, remove & current_labels)
    add_labels(client, repo, number, add - current_labels)
    current_milestone = pull_request.get("milestone") or {}
    current_milestone_number = current_milestone.get("number")
    if current_milestone_number != evaluation.milestone_number:
        client.request(
            f"repos/{repo}/issues/{number}",
            method="PATCH",
            payload={"milestone": evaluation.milestone_number},
        )

    if (
        pull_request.get("state") == "open"
        and not pull_request.get("draft")
        and evaluation.valid
    ):
        request_workgroup_review(
            client,
            repo,
            pull_request,
            graph,
            evaluation.owner_label,
            current_owners.intersection(WORKGROUP_LABELS),
        )


WORKGROUP_REVIEW_MARKER = "<!-- community-lifecycle:workgroup-review -->"
WORKGROUP_NAMES = {label: name for name, label in WORKGROUP_OPTIONS.items()}


def workgroup_review_comment(
    owner_label: str, reviewer: str, alternates: list[str]
) -> str:
    """Name the requested Lead; code spans keep the alternates un-notified."""

    advice = "To speed up the review, mention them in a reply."
    if alternates:
        handles = " or ".join(f"`@{login}`" for login in alternates)
        advice += f" No response? Ask another Lead: {handles}."
    return (
        f"{WORKGROUP_REVIEW_MARKER}\n"
        f"**Reviewer:** @{reviewer}, {WORKGROUP_NAMES[owner_label]} Lead\n\n"
        f"{advice}"
    )


def announce_workgroup_review(
    client: GitHubClient, repo: str, number: int, body: str
) -> None:
    """Keep one review comment per PR, editing it when the Lead changes."""

    comments = (
        client.request(f"repos/{repo}/issues/{number}/comments?per_page=100") or []
    )
    existing = next(
        (
            comment
            for comment in comments
            if WORKGROUP_REVIEW_MARKER in (comment.get("body") or "")
        ),
        None,
    )
    if existing is None:
        client.request(
            f"repos/{repo}/issues/{number}/comments",
            method="POST",
            payload={"body": body},
        )
    elif existing.get("body") != body:
        client.request(
            f"repos/{repo}/issues/comments/{existing['id']}",
            method="PATCH",
            payload={"body": body},
        )


def request_workgroup_review(
    client: GitHubClient,
    repo: str,
    pull_request: dict[str, Any],
    graph: dict[str, Any],
    owner_label: str | None,
    previous_workgroups: set[str],
) -> None:
    """Request one Lead of the owning group unless one is already engaged."""

    number = int(pull_request["number"])
    author = (pull_request.get("user") or {}).get("login") or ""
    reviewers = workgroup_reviewers(owner_label, author)
    leads = {login.casefold() for login in reviewers}
    keep = leads | {login.casefold() for login in DEFAULT_REVIEWERS}
    requested_logins = {
        requested_user["login"].casefold()
        for node in (graph.get("reviewRequests") or {}).get("nodes") or []
        if (requested_user := node.get("requestedReviewer"))
        and requested_user.get("login")
    }
    for previous_owner in previous_workgroups - {owner_label}:
        previous_reviewer = desired_workgroup_reviewer(previous_owner, number, author)
        if (
            previous_reviewer
            and previous_reviewer.casefold() in requested_logins
            and previous_reviewer.casefold() not in keep
        ):
            client.request(
                f"repos/{repo}/pulls/{number}/requested_reviewers",
                method="DELETE",
                payload={"reviewers": [previous_reviewer]},
            )

    reviewed_logins = {
        review_author["login"].casefold()
        for node in (graph.get("latestReviews") or {}).get("nodes") or []
        if (review_author := node.get("author")) and review_author.get("login")
    }
    if not reviewers or leads & (requested_logins | reviewed_logins):
        return

    # GitHub refuses a Lead who is not yet a collaborator, such as one with a
    # pending invitation; the next Lead in the rotation takes the request.
    start = number % len(reviewers)
    ordered = reviewers[start:] + reviewers[:start]
    for index, reviewer in enumerate(ordered):
        if (
            client.request(
                f"repos/{repo}/pulls/{number}/requested_reviewers",
                method="POST",
                payload={"reviewers": [reviewer]},
                ignore_unprocessable=True,
            )
            is not None
        ):
            print(
                f"::notice title=Review requested on #{number}::"
                f"Requested {reviewer} for {owner_label}."
            )
            alternates = list(ordered[index + 1 : index + 3])
            announce_workgroup_review(
                client,
                repo,
                number,
                workgroup_review_comment(owner_label, reviewer, alternates),
            )
            return
    print(
        f"::warning title=No review requested on #{number}::"
        f"GitHub refused every {owner_label} Lead."
    )


def sync_pull_request_event(client: GitHubClient, event: dict[str, Any]) -> None:
    run = event.get("workflow_run") or {}
    check_suite = event.get("check_suite") or {}
    pull_requests = run.get("pull_requests") or check_suite.get("pull_requests") or []
    if not pull_requests:
        return
    # Review-only Community runs skip validation and still carry fresh review
    # signals. Reconciliation independently validates the current linked issues.
    review_signal = (
        run.get("event") == "pull_request_review" and run.get("conclusion") == "skipped"
    )
    sync_pull_request(
        client,
        repository_name(event),
        int(pull_requests[0]["number"]),
        validation_succeeded=(
            not run or run.get("conclusion") == "success" or review_signal
        ),
    )


def sync_listed_pull_request(
    client: GitHubClient,
    repo: str,
    pull_request: dict[str, Any],
    graph: dict[str, Any] | None,
) -> None:
    number = int(pull_request["number"])
    if (
        pull_request.get("state") != "open"
        or not graph
        or not has_pull_request_graph_signals(graph)
        or graph.get("state") != "OPEN"
        or graph.get("isDraft") != pull_request.get("draft")
        or graph.get("updatedAt") != pull_request.get("updated_at")
        or graph.get("headRefOid") != (pull_request.get("head") or {}).get("sha")
    ):
        sync_pull_request(client, repo, number, prefer_snapshot=True)
        return

    issue_cache: dict[int, dict[str, Any] | None] = {}
    linked = linked_issues_for_pull_request(
        client, repo, pull_request, graph, issue_cache=issue_cache
    )
    signals = pull_request_signals(graph)
    evaluation = evaluate_pull_request(pull_request, linked, **signals)
    # The current label can agree with a stale batch result (#3786). Confirm
    # whenever DIRTY, CLEAN, or an unknown merge state could change the decision.
    if merge_state_can_change_label(
        pull_request, linked, signals, evaluation.state_label
    ):
        sync_pull_request(
            client, repo, number, issue_cache=issue_cache, prefer_snapshot=True
        )
        return
    apply_pull_request_evaluation(client, repo, number, pull_request, graph, evaluation)


def sync_open_pull_requests(client: GitHubClient, repo: str) -> None:
    page = 1
    while True:
        pull_requests = (
            client.request(
                f"repos/{repo}/pulls?state=open&per_page={API_PAGE_SIZE}&page={page}"
            )
            or []
        )
        for start in range(0, len(pull_requests), PR_SWEEP_BATCH_SIZE):
            batch = pull_requests[start : start + PR_SWEEP_BATCH_SIZE]
            graphs = pull_request_graph_batch(
                client, repo, [int(pr["number"]) for pr in batch]
            )
            for pull_request in batch:
                sync_listed_pull_request(
                    client,
                    repo,
                    pull_request,
                    graphs.get(f"pr{pull_request['number']}"),
                )
        if len(pull_requests) < API_PAGE_SIZE:
            return
        page += 1


def sync_labeled_closed_pull_requests(client: GitHubClient, repo: str) -> None:
    """Strip in-flight state labels from pull requests that already closed.

    A closed pull request appears in these listings only while it still
    carries a ``pr/*`` state label, so the walk shrinks to one near-empty
    request per state label once the backlog is clean. The numbers are
    collected before any write because removing a label while paging
    through its own listing would shift the pages under the walk.
    """

    numbers: set[int] = set()
    for label in sorted(PR_STATE_LABELS):
        page = 1
        while True:
            issues = (
                client.request(
                    f"repos/{repo}/issues?state=closed"
                    f"&labels={quote(label, safe='')}"
                    f"&per_page={API_PAGE_SIZE}&page={page}"
                )
                or []
            )
            numbers.update(
                int(issue["number"]) for issue in issues if "pull_request" in issue
            )
            if len(issues) < API_PAGE_SIZE:
                break
            page += 1
    for number in sorted(numbers):
        sync_pull_request(client, repo, number)


def sync_pull_request_queue(client: GitHubClient, event: dict[str, Any]) -> None:
    repo = repository_name(event)
    sync_open_pull_requests(client, repo)
    sync_labeled_closed_pull_requests(client, repo)
