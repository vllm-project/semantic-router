"""record-draft, the run report table and the provenance manifest."""

from __future__ import annotations

import json

import pytest
from recipe_lab.cli import main
from recipe_lab.ledger import Ledger
from recipe_lab.provenance import write_run_manifest
from recipe_lab.report import render_promotion_draft, render_run_report
from tests.test_ledger import base_record, live_record


def _candidate(ref: str) -> dict:
    return {"ref": ref, "kind": "config-revision", "provenance": {"proposer": "p"}}


def test_record_draft_skips_a_pass_its_final_verdict_failed(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    ledger.append(live_record(candidate=_candidate("good"), split="dev", round=1))
    ledger.append(live_record(candidate=_candidate("bad"), split="dev", round=2))
    ledger.append(
        live_record(
            candidate=_candidate("bad"), split="frozen_test", verdict="FAIL", round=3
        )
    )
    output = tmp_path / "draft.md"
    assert (
        main(["record-draft", "--ledger", str(ledger.path), "--output", str(output)])
        == 0
    )
    draft = output.read_text(encoding="utf-8")
    assert "`good`" in draft and "split=dev" in draft


def test_record_draft_refuses_when_every_pass_was_withdrawn(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    ledger.append(live_record(candidate=_candidate("bad"), split="dev", round=1))
    ledger.append(
        live_record(
            candidate=_candidate("bad"), split="frozen_test", verdict="FAIL", round=2
        )
    )
    with pytest.raises(SystemExit):
        main(
            [
                "record-draft",
                "--ledger",
                str(ledger.path),
                "--output",
                str(tmp_path / "d.md"),
            ]
        )


def test_promotion_draft_says_when_no_gates_were_declared():
    assert "guard gates: none declared" in render_promotion_draft(live_record(gates={}))


def test_coverage_note_row_fills_every_column():
    report = render_run_report([live_record(coverage_warning=True)])
    rows = [line for line in report.splitlines() if line.startswith("|")]
    assert len({row.count("|") for row in rows if "---" not in row}) == 1


def test_manifest_reads_record_ids_the_ledger_fills_in(tmp_path):
    path = tmp_path / "ledger.jsonl"
    path.write_text(json.dumps(base_record()) + "\n", encoding="utf-8")
    manifest = write_run_manifest(str(path), str(tmp_path / "manifest.json"))
    expected = [Ledger(path).read()[0]["record_id"]]
    assert manifest["evidence"]["ledger"]["record_ids"] == expected


def test_manifest_refuses_a_missing_ledger(tmp_path):
    with pytest.raises(FileNotFoundError):
        write_run_manifest(str(tmp_path / "missing.jsonl"), str(tmp_path / "m.json"))
