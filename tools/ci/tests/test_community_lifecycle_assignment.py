"""Issue delivery state after assignment commands and inactivity releases."""

import copy
import importlib.util
import os
import sys
import unittest
from pathlib import Path
from unittest import mock
from urllib.parse import unquote, urlparse

SCRIPT = Path(__file__).resolve().parents[1] / "community_lifecycle.py"
if str(SCRIPT.parent) not in sys.path:
    sys.path.insert(0, str(SCRIPT.parent))
SPEC = importlib.util.spec_from_file_location("community_lifecycle", SCRIPT)
assert SPEC and SPEC.loader
community_lifecycle = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = community_lifecycle
SPEC.loader.exec_module(community_lifecycle)
community_lifecycle_github = sys.modules["community_lifecycle_github"]

REPO = "acme/router"


def labels(*names: str) -> list[dict[str, str]]:
    return [{"name": name} for name in names]


def assignees(*logins: str) -> list[dict[str, str]]:
    return [{"login": login} for login in logins]


def issue(number: int = 7, **overrides):
    value = {
        "number": number,
        "state": "open",
        "title": "[Feature] Improve context routing",
        "body": "",
        "labels": labels("accepted", "wg/mom-routing"),
        "assignees": assignees(),
        "milestone": None,
    }
    value.update(overrides)
    return value


class FakeAssignmentApi:
    """Serve the issue endpoints a command reconciliation calls.

    Label and assignee writes change the stored issue, so assertions can check
    the final delivery state rather than the request count.
    """

    def __init__(self, issues, *, permissions=None) -> None:
        self.issues = {int(item["number"]): copy.deepcopy(item) for item in issues}
        self.permissions = permissions or {}
        self.requests: list[tuple[str, str]] = []
        self.fetched: list[int] = []
        self.added: dict[int, set[str]] = {}
        self.removed: dict[int, set[str]] = {}
        self.removed_assignees: dict[int, set[str]] = {}
        self.comments: dict[int, list[str]] = {}

    def request(
        self,
        endpoint: str,
        *,
        method: str = "GET",
        payload=None,
        ignore_not_found: bool = False,
    ):
        self.requests.append((method, endpoint))
        parsed = urlparse(endpoint)
        parts = parsed.path.split("/")
        if method == "GET" and parts[3] == "collaborators":
            return {"permission": self.permissions.get(unquote(parts[4]), "read")}

        number = int(parts[4])
        item = self.issues[number]
        tail = parts[5:]
        if not tail:
            self.fetched.append(number)
            return copy.deepcopy(item)
        if tail == ["labels"] and method == "POST":
            current = {label["name"] for label in item["labels"]}
            for name in payload["labels"]:
                if name not in current:
                    item["labels"].append({"name": name})
                    current.add(name)
                    self.added.setdefault(number, set()).add(name)
            return None
        if tail[0] == "labels" and method == "DELETE":
            name = unquote(tail[1])
            remaining = [label for label in item["labels"] if label["name"] != name]
            if len(remaining) != len(item["labels"]):
                item["labels"] = remaining
                self.removed.setdefault(number, set()).add(name)
            return None
        if tail == ["assignees"] and method == "DELETE":
            removed = set(payload["assignees"])
            item["assignees"] = [
                assignee
                for assignee in item["assignees"]
                if assignee["login"] not in removed
            ]
            self.removed_assignees.setdefault(number, set()).update(removed)
            return None
        if tail == ["comments"]:
            if method == "GET":
                return [{"body": body} for body in self.comments.get(number, [])]
            if method == "POST":
                self.comments.setdefault(number, []).append(payload["body"])
                return {"id": len(self.comments[number])}
        return None

    def label_set(self, number: int = 7) -> set[str]:
        return {label["name"] for label in self.issues[number]["labels"]}

    def assignee_set(self, number: int = 7) -> set[str]:
        return {assignee["login"] for assignee in self.issues[number]["assignees"]}


class InactivityReleaseTests(unittest.TestCase):
    def sync(self, client, numbers="7"):
        with mock.patch.dict(
            os.environ, {"GITHUB_REPOSITORY": REPO, "RELEASED_ISSUES": numbers}
        ):
            community_lifecycle_github.sync_released_issues(client, {})

    def test_last_release_clears_only_in_progress_and_replay_is_a_noop(self):
        original = {"accepted", "wg/mom-routing", "priority/P1", "bug"}
        client = FakeAssignmentApi(
            [issue(labels=labels(*original, "in-progress")), issue(8)]
        )
        self.sync(client)
        self.assertEqual(client.label_set(), original)
        self.assertEqual(client.removed, {7: {"in-progress"}})
        self.assertFalse(client.comments)
        self.assertNotIn(8, client.fetched)

        client.requests.clear()
        self.sync(client)
        self.assertEqual(client.requests, [("GET", f"repos/{REPO}/issues/7")])

    def test_remaining_assignee_keeps_in_progress_without_label_churn(self):
        client = FakeAssignmentApi(
            [
                issue(
                    labels=labels("accepted", "wg/mom-routing", "in-progress"),
                    assignees=assignees("bob"),
                )
            ]
        )
        self.sync(client)
        self.assertEqual(client.requests, [("GET", f"repos/{REPO}/issues/7")])
        self.assertIn("in-progress", client.label_set())

    def test_claim_racing_label_removal_restores_in_progress(self):
        client = FakeAssignmentApi(
            [issue(labels=labels("accepted", "wg/mom-routing", "in-progress"))]
        )
        request = client.request

        def claim_before_delete(endpoint, **kwargs):
            if kwargs.get("method") == "DELETE":
                client.issues[7]["assignees"] = assignees("carol")
            return request(endpoint, **kwargs)

        with mock.patch.object(client, "request", side_effect=claim_before_delete):
            self.sync(client)

        self.assertEqual(client.assignee_set(), {"carol"})
        self.assertEqual(
            client.label_set(), {"accepted", "wg/mom-routing", "in-progress"}
        )
        self.assertEqual(client.added, {7: {"in-progress"}})

    def test_changed_acceptance_or_closed_issue_is_left_alone(self):
        for changes in (
            {"state": "closed"},
            {"labels": labels("needs-acceptance")},
            {"pull_request": {}},
        ):
            with self.subTest(changes=changes):
                client = FakeAssignmentApi(
                    [issue(assignees=assignees("bob"), **changes)]
                )
                self.sync(client)
                self.assertEqual(client.requests, [("GET", f"repos/{REPO}/issues/7")])

    def test_failed_read_is_reported_without_skipping_other_releases(self):
        client = FakeAssignmentApi(
            [issue(8, labels=labels("accepted", "wg/mom-routing", "in-progress"))]
        )
        request = client.request

        def fail_first(endpoint, **kwargs):
            if endpoint.endswith("/7"):
                raise SystemExit(1)
            return request(endpoint, **kwargs)

        with (
            mock.patch.object(client, "request", side_effect=fail_first),
            self.assertRaisesRegex(SystemExit, "#7"),
        ):
            self.sync(client, "7 8")
        self.assertEqual(client.removed, {8: {"in-progress"}})


class AssignmentCommandParsingTests(unittest.TestCase):
    def test_only_assignment_commands_at_the_start_of_a_comment_count(self) -> None:
        cases = {
            "/assign": "/assign",
            "/assign @contributor": "/assign",
            " /unassign me\n": "/unassign",
            "/unassign": "/unassign",
            "/cc\n/assign": "/assign",
            "/cc\n/unassign @contributor": "/unassign",
            "  /assign\n/cc": "/assign",
            "/assignment": None,
            "please /assign me": None,
            "/cc\nplease /assign": None,
            "": None,
        }
        for body, expected in cases.items():
            with self.subTest(body=body):
                self.assertEqual(community_lifecycle.assignment_command(body), expected)


class AssignmentCommandReconciliationTests(unittest.TestCase):
    def setUp(self) -> None:
        repository_environment = mock.patch.dict(
            os.environ,
            {"GITHUB_REPOSITORY": REPO},
        )
        repository_environment.start()
        self.addCleanup(repository_environment.stop)

    def event(self, body: str = "/assign", *, number: int = 7, pull_request=None):
        issue_payload = {"number": number}
        if pull_request is not None:
            issue_payload["pull_request"] = pull_request
        return {
            "repository": {"full_name": REPO},
            "issue": issue_payload,
            "comment": {"body": body},
            "sender": {"login": "contributor"},
        }

    def sync(self, client, body: str = "/assign", **kwargs) -> None:
        community_lifecycle_github.sync_issue_assignment_event(
            client, self.event(body, **kwargs)
        )

    def test_assign_moves_accepted_work_to_in_progress(self) -> None:
        client = FakeAssignmentApi(
            [
                issue(
                    labels=labels(
                        "accepted",
                        "ready-for-dev",
                        "help wanted",
                        "good first issue",
                        "wg/mom-routing",
                    ),
                    assignees=assignees("contributor"),
                )
            ]
        )

        self.sync(client)

        self.assertEqual(
            client.label_set(), {"accepted", "wg/mom-routing", "in-progress"}
        )
        self.assertEqual(client.assignee_set(), {"contributor"})
        self.assertEqual(client.fetched, [7])

    def test_assign_on_a_later_comment_line_is_reconciled(self) -> None:
        client = FakeAssignmentApi(
            [
                issue(
                    labels=labels("accepted", "ready-for-dev", "wg/mom-routing"),
                    assignees=assignees("contributor"),
                )
            ]
        )

        self.sync(client, "/cc\n/assign")

        self.assertEqual(
            client.label_set(), {"accepted", "wg/mom-routing", "in-progress"}
        )

    def test_unassign_on_a_later_comment_line_is_reconciled(self) -> None:
        client = FakeAssignmentApi(
            [issue(labels=labels("accepted", "in-progress", "wg/mom-routing"))]
        )

        self.sync(client, "/cc\n/unassign")

        self.assertEqual(client.label_set(), {"accepted", "wg/mom-routing"})

    def test_stale_event_payload_does_not_decide_the_delivery_state(self) -> None:
        client = FakeAssignmentApi(
            [
                issue(
                    labels=labels("accepted", "ready-for-dev", "wg/mom-routing"),
                    assignees=assignees("contributor"),
                )
            ]
        )
        event = self.event()
        # The issue_comment payload predates Prow's assignment write.
        event["issue"]["assignees"] = []

        community_lifecycle_github.sync_issue_assignment_event(client, event)

        self.assertEqual(
            client.label_set(), {"accepted", "wg/mom-routing", "in-progress"}
        )

    def test_unassign_clears_in_progress_after_the_last_assignee(self) -> None:
        client = FakeAssignmentApi(
            [issue(labels=labels("accepted", "in-progress", "wg/mom-routing"))]
        )

        self.sync(client, "/unassign")

        self.assertEqual(client.label_set(), {"accepted", "wg/mom-routing"})
        self.assertNotIn("ready-for-dev", client.label_set())

    def test_unassign_keeps_in_progress_while_an_assignee_remains(self) -> None:
        client = FakeAssignmentApi(
            [
                issue(
                    labels=labels("accepted", "in-progress", "wg/mom-routing"),
                    assignees=assignees("alice"),
                )
            ]
        )

        self.sync(client, "/unassign")

        self.assertEqual(
            client.label_set(), {"accepted", "in-progress", "wg/mom-routing"}
        )
        self.assertEqual(client.assignee_set(), {"alice"})

    def test_rejected_assign_leaves_ready_for_dev_unchanged(self) -> None:
        client = FakeAssignmentApi(
            [issue(labels=labels("accepted", "ready-for-dev", "wg/mom-routing"))]
        )

        self.sync(client)

        self.assertEqual(
            client.label_set(), {"accepted", "ready-for-dev", "wg/mom-routing"}
        )
        self.assertNotIn("in-progress", client.label_set())
        self.assertEqual(client.added, {})
        self.assertEqual(client.removed, {})

    def test_repeated_assign_is_idempotent(self) -> None:
        client = FakeAssignmentApi(
            [
                issue(
                    labels=labels("accepted", "in-progress", "wg/mom-routing"),
                    assignees=assignees("contributor"),
                )
            ]
        )

        self.sync(client)

        self.assertEqual(
            client.label_set(), {"accepted", "in-progress", "wg/mom-routing"}
        )
        self.assertEqual(client.added, {})
        self.assertEqual(client.removed, {})
        self.assertEqual(client.removed_assignees, {})

    def test_repeated_unassign_is_idempotent(self) -> None:
        client = FakeAssignmentApi([issue(labels=labels("accepted", "wg/mom-routing"))])

        self.sync(client, "/unassign")

        self.assertEqual(client.label_set(), {"accepted", "wg/mom-routing"})
        self.assertEqual(client.added, {})
        self.assertEqual(client.removed, {})

    def test_serialized_assign_then_unassign_leaves_no_stale_in_progress(self) -> None:
        client = FakeAssignmentApi(
            [issue(labels=labels("accepted", "ready-for-dev", "wg/mom-routing"))]
        )

        # The /assign run reads the assignee Prow just wrote.
        client.issues[7]["assignees"] = assignees("contributor")
        self.sync(client, "/assign")
        self.assertIn("in-progress", client.label_set())

        # The queued /unassign run reads the issue after the removal.
        client.issues[7]["assignees"] = assignees()
        self.sync(client, "/unassign")

        self.assertEqual(client.label_set(), {"accepted", "wg/mom-routing"})
        self.assertEqual(client.assignee_set(), set())

    def test_serialized_unassign_then_assign_keeps_the_new_assignee_in_progress(
        self,
    ) -> None:
        client = FakeAssignmentApi(
            [
                issue(
                    labels=labels("accepted", "in-progress", "wg/mom-routing"),
                    assignees=assignees("contributor"),
                )
            ]
        )

        client.issues[7]["assignees"] = assignees()
        self.sync(client, "/unassign")
        self.assertNotIn("in-progress", client.label_set())

        client.issues[7]["assignees"] = assignees("other")
        self.sync(client, "/assign")

        self.assertEqual(
            client.label_set(), {"accepted", "wg/mom-routing", "in-progress"}
        )
        self.assertEqual(client.assignee_set(), {"other"})

    def test_assignment_before_acceptance_is_removed_without_re_seeding_the_form(
        self,
    ) -> None:
        client = FakeAssignmentApi(
            [
                issue(
                    body="### Proposed Workgroup\n\nEnterprise & Environment\n",
                    labels=labels("needs-acceptance"),
                    assignees=assignees("contributor"),
                )
            ]
        )

        self.sync(client)

        self.assertEqual(client.label_set(), {"needs-acceptance"})
        self.assertEqual(client.assignee_set(), set())
        self.assertEqual(client.removed_assignees, {7: {"contributor"}})
        self.assertNotIn("wg/enterprise-environment", client.added.get(7, set()))

    def test_manual_assignment_keeps_the_issues_event_sync(self) -> None:
        client = FakeAssignmentApi(
            [
                issue(
                    labels=labels("accepted", "ready-for-dev", "wg/mom-routing"),
                    assignees=assignees("contributor"),
                )
            ],
            permissions={"maintainer": "write"},
        )

        community_lifecycle_github.sync_issue_event(
            client,
            {
                "repository": {"full_name": REPO},
                "issue": {"number": 7},
                "action": "assigned",
                "sender": {"login": "maintainer"},
            },
        )

        self.assertEqual(
            client.label_set(), {"accepted", "wg/mom-routing", "in-progress"}
        )
        self.assertEqual(client.fetched, [7])

    def test_issue_events_skip_unneeded_permission_checks(self) -> None:
        for action, label, state in (
            ("labeled", "bug", "open"),
            ("unlabeled", "bug", "open"),
            ("assigned", None, "open"),
            ("unassigned", None, "open"),
            ("closed", None, "closed"),
        ):
            with self.subTest(action=action, label=label):
                client = FakeAssignmentApi([issue(state=state)])
                community_lifecycle_github.sync_issue_event(
                    client,
                    {
                        "repository": {"full_name": REPO},
                        "issue": {"number": 7},
                        "action": action,
                        "label": {"name": label},
                        "sender": {"login": "contributor"},
                    },
                )

                reads = [path for method, path in client.requests if method == "GET"]
                self.assertEqual(reads, [f"repos/{REPO}/issues/7"])

    def test_protected_label_events_keep_permission_checks_and_enforcement(
        self,
    ) -> None:
        for action, label, permission, expected_label in (
            ("labeled", "priority/P1", "read", False),
            ("labeled", "priority/P1", "write", True),
            ("unlabeled", "wg/mom-routing", "read", True),
            ("unlabeled", "wg/mom-routing", "write", False),
        ):
            with self.subTest(action=action, label=label, permission=permission):
                current_labels = (
                    labels("accepted", "wg/mom-routing", label)
                    if action == "labeled"
                    else labels("accepted")
                )
                client = FakeAssignmentApi(
                    [issue(labels=current_labels)],
                    permissions={"contributor": permission},
                )
                community_lifecycle_github.sync_issue_event(
                    client,
                    {
                        "repository": {"full_name": REPO},
                        "issue": {"number": 7},
                        "action": action,
                        "label": {"name": label},
                        "sender": {"login": "contributor"},
                    },
                )

                permission_read = (
                    "GET",
                    f"repos/{REPO}/collaborators/contributor/permission",
                )
                self.assertEqual(client.requests.count(permission_read), 1)
                self.assertEqual(label in client.label_set(), expected_label)

    def test_manual_assignment_then_unassign_of_another_user_keeps_in_progress(
        self,
    ) -> None:
        client = FakeAssignmentApi(
            [
                issue(
                    labels=labels("accepted", "in-progress", "wg/mom-routing"),
                    assignees=assignees("alice", "bob"),
                )
            ],
            permissions={"maintainer": "write"},
        )

        # The manual assignment sync runs first, then the queued /unassign.
        community_lifecycle_github.sync_issue_event(
            client,
            {
                "repository": {"full_name": REPO},
                "issue": {"number": 7},
                "action": "assigned",
                "sender": {"login": "maintainer"},
            },
        )
        self.assertIn("in-progress", client.label_set())

        client.issues[7]["assignees"] = assignees("bob")
        self.sync(client, "/cc\n/unassign")

        self.assertEqual(client.assignee_set(), {"bob"})
        self.assertIn("in-progress", client.label_set())

    def test_pull_request_comments_are_not_issue_claims(self) -> None:
        client = FakeAssignmentApi([issue(labels=labels("accepted", "wg/mom-routing"))])

        self.sync(client, pull_request={})

        self.assertEqual(client.requests, [])
        self.assertEqual(client.label_set(), {"accepted", "wg/mom-routing"})

    def test_a_fetched_pull_request_is_left_alone(self) -> None:
        client = FakeAssignmentApi(
            [
                issue(
                    labels=labels("accepted", "ready-for-dev", "wg/mom-routing"),
                    assignees=assignees("contributor"),
                    pull_request={},
                )
            ]
        )

        self.sync(client)

        self.assertEqual(client.removed, {})
        self.assertEqual(client.added, {})

    def test_other_comments_do_not_reconcile(self) -> None:
        client = FakeAssignmentApi(
            [issue(labels=labels("accepted", "ready-for-dev", "wg/mom-routing"))]
        )

        self.sync(client, "/assignment")

        self.assertEqual(client.requests, [])


if __name__ == "__main__":
    unittest.main()
