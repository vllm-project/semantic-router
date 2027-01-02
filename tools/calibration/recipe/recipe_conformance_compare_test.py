import copy
import importlib
import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any
from unittest import mock

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

recipe_bundles = importlib.import_module("recipe_bundle_testing")
recipe_compare = importlib.import_module("recipe_conformance_compare")
recipe_conformance = importlib.import_module("recipe_conformance")
router_eval = importlib.import_module("router_calibration_evaluation")
router_manifest = importlib.import_module("router_calibration_manifest")
router_probe = importlib.import_module("router_calibration_probe")

REPO_ROOT = Path(__file__).resolve().parents[3]
PROMPT_CANARY = "probe-prompt-do-not-copy"
BASELINE_MODEL = "vllm-sr/d3-mini"
BASELINE_REV = "a475367de0d8133a3c1a2a0dc12303d89cfa2ab4"
CANDIDATE_MODEL = "vllm-sr/vela3.1-fast"
CANDIDATE_REV = "0ed6ed301fbbf0c312f11a13ad17e3a6f8887262"
SE_PROBE_IDS = (
    "titles:titles_auxiliary",
    "code:review_helper",
    "architecture:system_design",
    "security:audit_deep",
)


def _sample_config(
    recipe_id: str,
    decision_model: str,
    *,
    decision_revision: str | None = None,
    capable_target: str = "open-capable",
    secret_token: str = "sk-live-do-not-record",
    inline_api_key: str = "sk-inline-secret",
) -> dict[str, Any]:
    dm_dep = {"artifact": decision_model}
    if decision_revision is not None:
        dm_dep["revision"] = decision_revision
    fast_ref = {
        "name": "primary-fast",
        "provider": "openai",
        "endpoint": "https://api.example.invalid/v1",
        "api_key": inline_api_key,
        "auth": {"api_key_env": "OPENAI_API_KEY", "token": secret_token},
    }
    decs = [
        {"name": n, "modelRefs": [{"model": t}]}
        for n, t in (
            ("titles_auxiliary", "open-fast"),
            ("code_fast", "open-fast"),
            ("code_review_fast", "open-fast"),
            ("architecture_deep", capable_target),
            ("security_audit", capable_target),
        )
    ]
    return {
        "version": "v0.5",
        "global": {
            "model_catalog": {
                "system": {"decision_model": {"deployment": "dm_primary"}},
                "deployments": {"dm_primary": dm_dep},
            }
        },
        "providers": {
            "defaults": {"model": "open-fast"},
            "models": [
                {
                    "name": "open-fast",
                    "catalog": "qwen3-8b",
                    "backend_refs": [fast_ref],
                },
                {"name": "open-capable", "catalog": "qwen3-32b"},
            ],
        },
        "entrypoints": [{"model_names": ["MoM"], "recipe": recipe_id, "default": True}],
        "recipes": [{"name": recipe_id, "decisions": decs}],
    }


def _make_probe(
    recipe_id: str,
    probe_id: str,
    suffix: str = "",
    *,
    display_prompt: str | None = None,
) -> Any:
    return router_probe.Probe(
        probe_id=probe_id,
        decision_id="titles_auxiliary",
        variant_id="0",
        expected_decision="titles_auxiliary",
        expected_recipe=recipe_id,
        model="MoM",
        query=f"{PROMPT_CANARY}::{recipe_id}::{probe_id}{suffix}",
        display_prompt=(
            display_prompt
            if display_prompt is not None
            else f"{PROMPT_CANARY} display {probe_id}{suffix}"
        ),
    )


def _make_row(
    probe: Any,
    *,
    actual_decision: str = "code_fast",
    selection_status: str = "selected",
    selected_model: str = "open-fast",
    matched_signals: dict[str, list[str]] | None = None,
    actual_recipe: str | None = None,
    recommended_models: list[str] | None = None,
    error: str | None = None,
    config_hash: str | None = None,
    matched: bool | None = None,
) -> dict[str, Any]:
    ok = (error is None) if matched is None else matched
    row: dict[str, Any] = {
        "id": probe.probe_id,
        "decision_id": probe.decision_id,
        "variant_id": probe.variant_id,
        "expected_decision": probe.expected_decision,
        "expected_recipe": probe.expected_recipe,
        "actual_recipe": actual_recipe or probe.expected_recipe,
        "model": probe.model,
        "actual_model": probe.model,
        "query": probe.query,
        "display_prompt": probe.display_prompt,
        "messages": [],
        "tools": [],
        "actual_decision": actual_decision,
        "selection_status": selection_status,
        "selected_model": selected_model,
        "recommended_models": list(
            recommended_models
            if recommended_models is not None
            else ([selected_model] if selected_model else [])
        ),
        "matched_signals": copy.deepcopy(
            {"domain": ["cs"]} if matched_signals is None else matched_signals
        ),
        "signal_errors": {},
        "tags": [],
        "matched": ok,
        "policy_matched": ok,
        "deployment_matched": ok,
    }
    if error is not None:
        row["error"] = error
    if config_hash is not None:
        row["raw_response"] = {"config_hash": config_hash}
    return row


def _make_inv(
    recipe_id: str, *, style: str = "open-weights", version: str = "1.0.0"
) -> dict[str, Any]:
    bundle = f"{recipe_id}-{style}" if style else recipe_id
    title = f"{recipe_id.title()} ({style})" if style else recipe_id.title()
    return {
        "name": bundle,
        "identity": {
            "id": bundle,
            "name": title,
            "version": version,
            "links": {
                "source": f"https://github.com/vllm-project/semantic-router/tree/main/recipes/routing/{recipe_id}"
            },
        },
    }


def _make_report(
    recipe_id: str,
    *,
    decision_model: str,
    decision_revision: str | None,
    probes: list[Any],
    rows: list[dict[str, Any]],
    version: str = "1.0.0",
    style: str = "open-weights",
    config: dict[str, Any] | None = None,
    capable_target: str = "open-capable",
) -> dict[str, Any]:
    inv = _make_inv(recipe_id, style=style, version=version)
    cfg = config or _sample_config(
        recipe_id, decision_model, capable_target=capable_target
    )
    prov = recipe_compare.build_report_provenance(
        inv,
        cfg,
        probes,
        decision_model=decision_model,
        decision_model_revision=decision_revision,
        style=style,
    )
    return {
        "inventory": inv,
        "provenance": prov,
        "evaluation": {
            "evaluation_scope": "policy",
            "passed": True,
            "matched": len(rows),
            "total": len(rows),
            "results": rows,
        },
    }


def _compare_single(
    probe: Any,
    base_row: dict[str, Any],
    cand_row: dict[str, Any],
    *,
    cand_probe: Any | None = None,
    base_cfg: dict[str, Any] | None = None,
    cand_cfg: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], str]:
    rid = probe.expected_recipe
    base_rep = _make_report(
        rid,
        decision_model=BASELINE_MODEL,
        decision_revision=BASELINE_REV,
        probes=[probe],
        rows=[base_row],
        config=base_cfg,
    )
    cand_rep = _make_report(
        rid,
        decision_model=CANDIDATE_MODEL,
        decision_revision=CANDIDATE_REV,
        probes=[cand_probe or probe],
        rows=[cand_row],
        config=cand_cfg,
    )
    payload = recipe_compare.compare_evaluation_reports(base_rep, cand_rep)
    return payload, recipe_compare.render_comparison_markdown(payload)


def _eval_preview_row(probe: Any, **overrides: Any) -> dict[str, Any]:
    decision = overrides.pop("decision", "titles_auxiliary")
    signals = overrides.pop("signals", {"structure": ["titles_auxiliary"]})
    body: dict[str, Any] = {
        "routing_decision": decision,
        "requested_model": "MoM",
        "recipe": probe.expected_recipe,
        "selection_status": "selected",
        "selected_model": "open-fast",
        "selection_method": "static",
        "recommended_models": ["open-fast"],
        "decision_result": {"decision_name": decision, "matched_signals": signals},
        **overrides,
    }
    return router_eval.evaluate_probe(
        "http://127.0.0.1:18080",
        probe,
        http_client=lambda *_a, **_kw: (200, body),
        scope="policy",
    )


def _run_cli(argv: list[str]) -> tuple[int, str]:
    args = recipe_conformance.build_parser().parse_args(argv)
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = args.func(args)
    return rc, buf.getvalue()


def _build_completion_fixture() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    se_probes = [_make_probe("software-engineering", pid) for pid in SE_PROBE_IDS]
    biz_probes = [
        _make_probe("business", "titles:titles_auxiliary"),
        _make_probe("business", "finance:forecast_unavailable"),
    ]
    se_base = [
        _make_row(
            se_probes[0],
            actual_decision="titles_auxiliary",
            matched_signals={"structure": ["titles_auxiliary"]},
            config_hash="cfg-base",
        ),
        *[_make_row(p, config_hash="cfg-base") for p in se_probes[1:]],
    ]
    se_cand_specs: list[dict[str, Any]] = [
        {
            "actual_decision": "titles_auxiliary",
            "matched_signals": {
                "structure": ["titles_auxiliary"],
                "intent": ["summarize"],
            },
        },
        {
            "actual_decision": "code_review_fast",
            "matched_signals": {"domain": ["cs"], "intent": ["code_review"]},
            "matched": False,
        },
        {
            "actual_decision": "architecture_deep",
            "selected_model": "open-capable",
            "matched_signals": {"domain": ["cs"], "complexity": ["high"]},
            "matched": False,
        },
        {
            "actual_decision": "security_audit",
            "selection_status": "unavailable",
            "selected_model": "",
            "recommended_models": ["open-capable"],
            "matched_signals": {"domain": ["security"]},
            "matched": False,
        },
    ]
    se_cand = [
        _make_row(p, config_hash="cfg-cand", **spec)
        for p, spec in zip(se_probes, se_cand_specs, strict=True)
    ]
    biz_rows = [
        _make_row(
            biz_probes[0],
            actual_decision="titles_auxiliary",
            matched_signals={"structure": ["titles_auxiliary"]},
        ),
        _make_row(
            biz_probes[1],
            actual_decision="security_audit",
            selection_status="unavailable",
            selected_model="",
            recommended_models=["open-capable"],
            matched_signals={"domain": ["finance"]},
        ),
    ]
    return (
        [
            _make_report(
                "software-engineering",
                decision_model=BASELINE_MODEL,
                decision_revision=BASELINE_REV,
                probes=se_probes,
                rows=se_base,
            ),
            _make_report(
                "business",
                decision_model=BASELINE_MODEL,
                decision_revision=BASELINE_REV,
                probes=biz_probes,
                rows=biz_rows,
            ),
        ],
        [
            _make_report(
                "software-engineering",
                decision_model=CANDIDATE_MODEL,
                decision_revision=CANDIDATE_REV,
                probes=se_probes,
                rows=se_cand,
            ),
            _make_report(
                "business",
                decision_model=CANDIDATE_MODEL,
                decision_revision=CANDIDATE_REV,
                probes=biz_probes,
                rows=copy.deepcopy(biz_rows),
            ),
        ],
    )


class RecipeConformanceCompareTest(unittest.TestCase):
    def _assert_summary(self, payload: dict[str, Any], **expected: Any) -> None:
        self.assertEqual({k: payload["summary"][k] for k in expected}, expected)

    def _assert_no_secrets(
        self, payload: dict[str, Any], md: str = "", *tokens: str
    ) -> None:
        encoded = json.dumps(payload, ensure_ascii=False)
        for token in (PROMPT_CANARY, *tokens):
            self.assertNotIn(token, encoded)
            if md:
                self.assertNotIn(token, md)

    def test_completion_fixture_and_reordering_invariance(self) -> None:
        baseline, candidate = _build_completion_fixture()
        payload = recipe_compare.compare_evaluation_reports(baseline, candidate)
        md = recipe_compare.render_comparison_markdown(payload)

        self.assertTrue(payload["compatible"])
        self._assert_no_secrets(
            payload, md, "sk-live-do-not-record", "sk-inline-secret"
        )
        self.assertNotIn("sk-live-do-not-record", json.dumps(baseline))
        self._assert_summary(
            payload,
            compared_recipes=2,
            compared_probes=6,
            excluded_probes=0,
            exact_agreement_count=2,
            same_route_count=3,
            same_backend_count=3,
            signal_difference_count=4,
            signal_changes_same_route_count=1,
            decision_transition_count=3,
            decision_changes_same_backend_count=1,
            selection_status_change_count=1,
            unavailable_selection_count=2,
            backend_change_count=1,
        )
        self.assertEqual(
            payload["summary"]["decision_changes_same_backend_count"],
            sum(
                t["same_backend_count"]
                for t in payload["decision_transitions"]["transitions"]
            ),
        )

        rev_cand = list(reversed(copy.deepcopy(candidate)))
        for rep in rev_cand:
            rep["evaluation"]["results"].reverse()
        reordered = recipe_compare.compare_evaluation_reports(baseline, rev_cand)
        self.assertEqual(payload, reordered)
        self.assertEqual(md, recipe_compare.render_comparison_markdown(reordered))

    def test_selection_statuses_invalid_rows_errors_and_no_text_echo(self) -> None:
        probe = _make_probe("software-engineering", "code:selection_cases")
        for status, exp_be, exp_pf in (
            ("selected", 1, 0),
            ("fallback", 1, 0),
            ("planned_final", 0, 1),
        ):
            payload, _ = _compare_single(
                probe,
                _make_row(probe, selection_status=status, selected_model="model-a"),
                _make_row(probe, selection_status=status, selected_model="model-b"),
            )
            self._assert_summary(
                payload,
                backend_change_count=exp_be,
                planned_final_change_count=exp_pf,
                same_route_count=0,
                exact_agreement_count=0,
            )

        mixed, _ = _compare_single(
            probe,
            _make_row(probe, actual_decision="code_fast", selection_status="selected"),
            _make_row(
                probe, actual_decision="code_review_fast", selection_status="fallback"
            ),
        )
        self._assert_summary(
            mixed,
            same_backend_count=1,
            decision_changes_same_backend_count=1,
            selection_status_change_count=1,
            same_route_count=0,
        )

        sig_err, sig_md = _compare_single(
            probe,
            _eval_preview_row(probe, signal_errors={}),
            _eval_preview_row(
                probe, signal_errors={"turn_relation:repeat": f"echo {probe.query}"}
            ),
        )
        self._assert_summary(
            sig_err,
            same_route_count=1,
            exact_agreement_count=0,
            signal_difference_count=1,
            signal_changes_same_route_count=1,
        )
        self._assert_no_secrets(sig_err, sig_md)
        self.assertIn("`turn_relation:repeat`", sig_md)

        invalid_cmp, invalid_md = _compare_single(
            probe,
            _eval_preview_row(probe, selected_model="unlisted"),
            _eval_preview_row(
                probe,
                decision="code_fast",
                selection_status=f"bogus {probe.query}",
                selected_model="unlisted",
            ),
        )
        self._assert_summary(
            invalid_cmp,
            invalid_selection_count=1,
            same_backend_count=0,
            exact_agreement_count=0,
            decision_transition_count=1,
        )
        self.assertEqual(
            invalid_cmp["selection_status_changes"]["probes"][0]["to_status"], "invalid"
        )
        self._assert_no_secrets(invalid_cmp, invalid_md)

        err_cmp, err_md = _compare_single(
            probe,
            _make_row(probe),
            _make_row(
                probe,
                actual_decision="",
                selection_status="",
                selected_model="",
                matched_signals={},
                error=f"HTTP 502 {PROMPT_CANARY}",
            ),
        )
        self._assert_summary(
            err_cmp,
            request_error_count=1,
            selection_status_change_count=1,
            signal_difference_count=0,
            decision_transition_count=0,
            exact_agreement_count=0,
        )
        self._assert_no_secrets(err_cmp, err_md)

        p2 = _make_probe(
            "software-engineering",
            probe.probe_id,
            display_prompt=f"{PROMPT_CANARY} edited display",
        )
        disp_cmp, _ = _compare_single(
            probe, _make_row(probe), _make_row(p2), cand_probe=p2
        )
        self.assertTrue(disp_cmp["compatible"])
        self._assert_summary(disp_cmp, changed_input_count=0, exact_agreement_count=1)

        rep_a = router_probe.Probe(
            probe_id="code:repeat_repr",
            decision_id="titles_auxiliary",
            variant_id="0",
            expected_decision="titles_auxiliary",
            expected_recipe="software-engineering",
            model="MoM",
            query="hello",
            repeat=2,
        )
        rep_b = router_probe.Probe(
            probe_id="code:repeat_repr",
            decision_id="titles_auxiliary",
            variant_id="0",
            expected_decision="titles_auxiliary",
            expected_recipe="software-engineering",
            model="MoM",
            query="hello\nhello",
            repeat=1,
        )
        rep_cmp, _ = _compare_single(
            rep_a, _make_row(rep_a), _make_row(rep_b), cand_probe=rep_b
        )
        self.assertTrue(rep_cmp["compatible"])
        self._assert_summary(rep_cmp, changed_input_count=0, exact_agreement_count=1)

        fb_row = _eval_preview_row(
            probe,
            decision="",
            selection_status="fallback",
            selected_model="open-fast",
        )
        fb_cmp, _ = _compare_single(probe, fb_row, copy.deepcopy(fb_row))
        self._assert_summary(
            fb_cmp, same_backend_count=1, same_route_count=1, exact_agreement_count=1
        )
        empty_sel = _make_row(probe, actual_decision="", selection_status="selected")
        sel_cmp, _ = _compare_single(probe, empty_sel, copy.deepcopy(empty_sel))
        self._assert_summary(sel_cmp, same_route_count=0, exact_agreement_count=0)

        p_a = _make_probe("software-engineering", "code:keep_a")
        p_b = _make_probe("software-engineering", "code:keep_b")
        unavail_a = _make_row(
            p_a,
            selection_status="unavailable",
            selected_model="",
            recommended_models=[],
        )
        unavail_b = _make_row(
            p_b,
            selection_status="unavailable",
            selected_model="",
            recommended_models=[],
        )
        run1 = recipe_compare.compare_evaluation_reports(
            _make_report(
                "software-engineering",
                decision_model=BASELINE_MODEL,
                decision_revision=BASELINE_REV,
                probes=[p_a, p_b],
                rows=[_make_row(p_a), unavail_b],
            ),
            _make_report(
                "software-engineering",
                decision_model=CANDIDATE_MODEL,
                decision_revision=CANDIDATE_REV,
                probes=[p_a, p_b],
                rows=[_make_row(p_a), copy.deepcopy(unavail_b)],
            ),
        )
        run2 = recipe_compare.compare_evaluation_reports(
            _make_report(
                "software-engineering",
                decision_model=BASELINE_MODEL,
                decision_revision=BASELINE_REV,
                probes=[p_a, p_b],
                rows=[unavail_a, _make_row(p_b)],
            ),
            _make_report(
                "software-engineering",
                decision_model=CANDIDATE_MODEL,
                decision_revision=CANDIDATE_REV,
                probes=[p_a, p_b],
                rows=[copy.deepcopy(unavail_a), _make_row(p_b)],
            ),
        )
        self.assertEqual(
            run1["same_backend_probes"], {"software-engineering": ["code:keep_a"]}
        )
        self.assertEqual(
            run2["same_backend_probes"], {"software-engineering": ["code:keep_b"]}
        )

        rec_cmp, rec_md = _compare_single(
            probe,
            _make_row(
                probe,
                actual_recipe="software-engineering",
                matched_signals={"domain": ["cs"]},
            ),
            _make_row(
                probe,
                actual_recipe="business",
                matched_signals={"domain": ["cs"], "intent": ["summarize"]},
            ),
        )
        self._assert_summary(
            rec_cmp,
            compared_probes=1,
            actual_recipe_change_count=1,
            same_route_count=0,
            exact_agreement_count=0,
        )
        self.assertEqual(
            rec_cmp["actual_recipe_changes"][0]["probe_id"], probe.probe_id
        )
        self.assertFalse(rec_cmp["signal_differences"][0]["same_decision"])
        self.assertIn("## Actual recipe changes", rec_md)
        self.assertIn(f"`{probe.probe_id}`", rec_md)

    def test_backend_bindings_and_provenance_resolution(self) -> None:
        bindings = recipe_compare.build_backend_bindings_provenance
        probe = _make_probe("software-engineering", "code:bindings")
        row = _make_row(probe)

        repo_cfg = yaml.safe_load(
            (REPO_ROOT / "config/config.yaml").read_text(encoding="utf-8")
        )
        mut_repo = copy.deepcopy(repo_cfg)
        for rec in mut_repo["recipes"]:
            for dec in rec.get("decisions") or []:
                if dec.get("name") == "static_business_route":
                    dec["candidateIterations"][0]["models"][0]["model"] = "qwen3-8b"
        self.assertNotEqual(bindings(repo_cfg), bindings(mut_repo))

        reordered_repo = copy.deepcopy(repo_cfg)
        ref_indices = [
            idx
            for idx, m in enumerate(reordered_repo["providers"]["models"])
            if m.get("backend_refs")
        ]
        i0, i1 = ref_indices[0], ref_indices[1]
        models_list = reordered_repo["providers"]["models"]
        models_list[i0], models_list[i1] = models_list[i1], models_list[i0]
        self.assertNotEqual(bindings(repo_cfg), bindings(reordered_repo))

        portable_cfg = copy.deepcopy(
            _sample_config("software-engineering", BASELINE_MODEL)
        )
        portable_cfg.pop("providers", None)
        portable_cand = copy.deepcopy(portable_cfg)
        portable_cmp, _ = _compare_single(
            probe,
            row,
            copy.deepcopy(row),
            base_cfg=portable_cfg,
            cand_cfg=portable_cand,
        )
        self.assertFalse(portable_cmp["compatible"])
        self._assert_summary(
            portable_cmp, missing_provenance_count=2, compared_probes=0
        )

        se_d3 = recipe_bundles.compose.compose(
            "software-engineering", decision_model="d3-mini", platform="cpu"
        )
        se_vela = recipe_bundles.compose.compose(
            "software-engineering", decision_model="vela3.1-fast", platform="cpu"
        )
        se_vela["listeners"][0]["port"] = 8900
        self.assertEqual(bindings(se_d3), bindings(se_vela))

        se_prio = copy.deepcopy(se_vela)
        se_prio["recipes"][0]["decisions"][0]["priority"] = 9999
        self.assertNotEqual(bindings(se_d3), bindings(se_prio))

        se_strip = copy.deepcopy(se_vela)
        ri = se_strip["global"]["router"].setdefault("routing_input", {})
        ri["strip_matching"] = [*list(ri.get("strip_matching") or []), "^Write a title"]
        strip_cmp, _ = _compare_single(
            probe, row, copy.deepcopy(row), base_cfg=se_d3, cand_cfg=se_strip
        )
        self.assertFalse(strip_cmp["compatible"])
        self.assertEqual(
            strip_cmp["incompatible_inputs"][0]["mismatched_binding_sections"],
            ["routing_input"],
        )

        base_cfg = _sample_config("software-engineering", BASELINE_MODEL)
        dep_cfg = _sample_config("software-engineering", CANDIDATE_MODEL)
        dep_cfg["global"]["model_catalog"]["deployments"]["local-cap"] = {
            "provider": "model_runtime",
            "artifact": "vllm-sr/capable-b",
            "auth": {"api_key_env": "K", "token": "sk-dep-secret"},
        }
        dep_cfg["providers"]["models"][1]["deployment"] = "local-cap"
        dep_cmp, _ = _compare_single(
            probe, row, copy.deepcopy(row), base_cfg=base_cfg, cand_cfg=dep_cfg
        )
        self.assertFalse(dep_cmp["compatible"])
        self._assert_no_secrets(dep_cmp, "", "sk-dep-secret")

        pinned = _sample_config(
            "software-engineering", BASELINE_MODEL, decision_revision=BASELINE_REV
        )
        inv = _make_inv("software-engineering")
        self.assertEqual(
            recipe_compare.build_report_provenance(
                inv, pinned, (), decision_model="vela3.1-fast"
            )["decision_model"],
            {"model_id": CANDIDATE_MODEL, "revision": CANDIDATE_REV},
        )
        self.assertEqual(
            recipe_compare.build_report_provenance(
                inv, pinned, (), decision_model="custom/unlisted"
            )["decision_model"],
            {"model_id": "custom/unlisted", "revision": ""},
        )

    def test_incompatibility_isolation_missing_pairs_and_report_containers(
        self,
    ) -> None:
        b1, c1 = _build_completion_fixture()
        for side in (b1, c1):
            side[0]["evaluation"]["results"] = [
                r
                for r in side[0]["evaluation"]["results"]
                if r["id"] != "security:audit_deep"
            ]
        both_miss = recipe_compare.compare_evaluation_reports(b1, c1)
        self.assertFalse(both_miss["compatible"])
        self.assertEqual(
            both_miss["missing_pairs"],
            [
                {
                    "recipe": "software-engineering",
                    "probe_id": "security:audit_deep",
                    "missing_from": "both",
                }
            ],
        )

        b2, c2 = _build_completion_fixture()
        drifted = c2[0]["evaluation"]["results"][1]
        drifted["raw_response"]["config_hash"] = "cfg-reloaded"
        drift = recipe_compare.compare_evaluation_reports(b2, c2)
        self.assertFalse(drift["compatible"])
        self._assert_summary(drift, compared_recipes=1, compared_probes=2)

        b3, c3 = _build_completion_fixture()
        c3[0]["provenance"]["schema_version"] = "v2"
        c3[0]["provenance"]["decision_model"]["revision"] = "v2-other-rev"
        v2_iso = recipe_compare.compare_evaluation_reports(b3, c3)
        self.assertFalse(v2_iso["compatible"])
        self._assert_summary(v2_iso, compared_recipes=1, compared_probes=2)
        self.assertFalse(
            any(
                i["kind"] == "inconsistent_decision_model"
                for i in v2_iso["incompatible_inputs"]
            )
        )

        b4, c4 = _build_completion_fixture()
        cand_only_se = [c4[0]]
        cand_only_se[0]["evaluation"]["results"] = [
            r
            for r in cand_only_se[0]["evaluation"]["results"]
            if r["id"] != "security:audit_deep"
        ]
        subset = recipe_compare.compare_evaluation_reports(b4, cand_only_se)
        self._assert_summary(
            subset,
            compared_recipes=1,
            compared_probes=3,
            missing_pair_count=1,
            excluded_probes=3,
        )

        b5, c5 = _build_completion_fixture()
        biz_alt = copy.deepcopy(c5[1])
        biz_alt["provenance"]["recipe"]["version"] = "2.0.0"
        dup_fwd = recipe_compare.compare_evaluation_reports(b5, [c5[0], c5[1], biz_alt])
        dup_bwd = recipe_compare.compare_evaluation_reports(b5, [biz_alt, c5[0], c5[1]])
        self.assertEqual(dup_fwd, dup_bwd)
        self._assert_summary(
            dup_fwd,
            compared_recipes=1,
            compared_probes=4,
            ambiguous_pair_count=0,
            excluded_probes=2,
        )

        b6, c6 = _build_completion_fixture()
        c6[1]["evaluation"]["results"].append(
            copy.deepcopy(c6[1]["evaluation"]["results"][1])
        )
        edited = _make_probe("business", "titles:titles_auxiliary", suffix="::edited")
        c6[1]["provenance"]["probe_inputs"]["business"]["titles:titles_auxiliary"] = (
            recipe_compare.probe_input_digest(edited)
        )
        c6[1]["evaluation"]["results"][0]["query"] = edited.query
        amb_and_chg = recipe_compare.compare_evaluation_reports(b6, c6)
        self.assertFalse(amb_and_chg["compatible"])
        self._assert_summary(
            amb_and_chg,
            compared_probes=4,
            ambiguous_pair_count=1,
            changed_input_count=1,
            excluded_probes=2,
        )
        self._assert_no_secrets(amb_and_chg)

        b7, c7 = _build_completion_fixture()
        target_id = SE_PROBE_IDS[0]
        old_dig = c7[0]["provenance"]["probe_inputs"]["software-engineering"][target_id]
        edited_se = _make_probe("software-engineering", target_id, suffix="::role")
        c7[0]["provenance"]["probe_inputs"]["software-engineering"][target_id] = (
            recipe_compare.probe_input_digest(edited_se)
        )
        c7[0]["evaluation"]["results"][0]["query"] = edited_se.query
        c7[1]["provenance"]["probe_inputs"].setdefault("software-engineering", {})[
            target_id
        ] = old_dig
        cross_ab = recipe_compare.compare_evaluation_reports(b7, [c7[0], c7[1]])
        cross_ba = recipe_compare.compare_evaluation_reports(b7, [c7[1], c7[0]])
        self.assertEqual(cross_ab, cross_ba)
        self.assertFalse(cross_ab["compatible"])
        self._assert_summary(
            cross_ab,
            compared_probes=5,
            ambiguous_pair_count=1,
            changed_input_count=0,
            excluded_probes=1,
        )

    def test_two_shard_eval_merge_directory_loading_and_cli_compare(self) -> None:
        def _fake_eval(*, switch_first: bool = False) -> Any:
            def _run(
                router_url: str,
                eval_probes: list[Any],
                eval_manifest: dict[str, Any],
                selected_probe_ids: list[str] | None = None,
                *,
                scope: str = "deployment",
            ) -> dict[str, Any]:
                sel = (
                    set(selected_probe_ids) if selected_probe_ids is not None else None
                )
                chosen = [p for p in eval_probes if sel is None or p.probe_id in sel]
                rows = [
                    _make_row(
                        p,
                        actual_decision=(
                            "architecture_deep"
                            if (switch_first and i == 0)
                            else p.expected_decision
                        ),
                        selected_model=(
                            "open-capable" if (switch_first and i == 0) else "open-fast"
                        ),
                    )
                    for i, p in enumerate(chosen)
                ]
                return recipe_conformance.summarize_evaluation(
                    rows, eval_manifest, router_url, scope=scope, wall_time_seconds=0.1
                )

            return _run

        with recipe_bundles.scratch_directory() as scratch:
            root = Path(scratch)
            bundle = recipe_bundles.write_bundle(root, "software-engineering")
            bpath = root / bundle
            probes_path = bpath / "probes.yaml"
            probes_doc = yaml.safe_load(probes_path.read_text(encoding="utf-8"))
            probes_doc.setdefault("evaluation", {})["shards"] = 2
            probes_path.write_text(
                yaml.safe_dump(probes_doc, sort_keys=False), encoding="utf-8"
            )
            cfg = recipe_conformance.load_yaml_mapping(bpath / "config.yaml")
            _, probes = router_manifest.load_probe_manifest(probes_path)
            bound = recipe_conformance.bind_default_entrypoints(cfg, probes)

            cand_cfg = copy.deepcopy(cfg)
            dm_cat = cand_cfg["global"]["model_catalog"]
            dm_cat["deployments"][dm_cat["system"]["decision_model"]["deployment"]][
                "artifact"
            ] = BASELINE_MODEL
            cand_cfg_path = root / "candidate-runtime.yaml"
            cand_cfg_path.write_text(
                yaml.safe_dump(cand_cfg, sort_keys=False), encoding="utf-8"
            )

            base_dir, cand_dir = root / "base", root / "nested/cand"
            with mock.patch.object(
                recipe_conformance, "evaluate_probes", side_effect=_fake_eval()
            ):
                for idx in range(2):
                    _run_cli(
                        [
                            "--recipes-root",
                            str(root),
                            "--output-dir",
                            str(base_dir),
                            "eval",
                            "--recipe",
                            bundle,
                            "--router-url",
                            "http://127.0.0.1:18080",
                            "--scope",
                            "policy",
                            "--probe-shard",
                            f"{idx}/2",
                        ]
                    )
            self.assertEqual(recipe_conformance.merge_probe_shards(base_dir), [bundle])

            with mock.patch.object(
                recipe_conformance,
                "evaluate_probes",
                side_effect=_fake_eval(switch_first=True),
            ):
                _run_cli(
                    [
                        "--recipes-root",
                        str(root),
                        "--output-dir",
                        str(cand_dir),
                        "eval",
                        "--recipe",
                        bundle,
                        "--router-url",
                        "http://127.0.0.1:18081",
                        "--scope",
                        "policy",
                        "--runtime-config",
                        str(cand_cfg_path),
                    ]
                )

            json_out, md_out = root / "compare.json", root / "compare.md"
            rc, stdout = _run_cli(
                [
                    "compare",
                    "--baseline",
                    str(base_dir),
                    "--candidate",
                    str(root / "nested"),
                    "--format",
                    "json",
                    "--json-output",
                    str(json_out),
                    "--markdown-output",
                    str(md_out),
                ]
            )
            self.assertEqual(rc, 0)
            cli_payload = json.loads(stdout)
            self.assertTrue(cli_payload["compatible"])
            self._assert_summary(
                cli_payload, compared_probes=len(bound), backend_change_count=1
            )
            self.assertTrue(json_out.is_file() and md_out.is_file())

            shard0 = base_dir / bundle / "shards/0/eval-report.json"
            shard1 = base_dir / bundle / "shards/1/eval-report.json"
            orig_s0 = json.loads(shard0.read_text(encoding="utf-8"))
            orig_s1 = json.loads(shard1.read_text(encoding="utf-8"))
            for s0_ver, s1_ver in (("v1", None), ("v1", "v2"), ("v2", "v1"), ("", "")):
                for path, orig, ver in (
                    (shard0, orig_s0, s0_ver),
                    (shard1, orig_s1, s1_ver),
                ):
                    doc = copy.deepcopy(orig)
                    if ver is None:
                        doc.pop("provenance", None)
                    elif ver == "":
                        doc["provenance"].pop("schema_version", None)
                    else:
                        doc["provenance"]["schema_version"] = ver
                    path.write_text(json.dumps(doc), encoding="utf-8")
                with redirect_stderr(io.StringIO()):
                    self.assertEqual(
                        recipe_conformance.merge_probe_shards(base_dir), [bundle]
                    )
                rc_bad, _ = _run_cli(
                    [
                        "compare",
                        "--baseline",
                        str(base_dir),
                        "--candidate",
                        str(cand_dir),
                    ]
                )
                self.assertEqual(rc_bad, 1)

            rc_allow, _ = _run_cli(
                [
                    "compare",
                    "--baseline",
                    str(base_dir),
                    "--candidate",
                    str(cand_dir),
                    "--allow-incompatible",
                ]
            )
            self.assertEqual(rc_allow, 0)


if __name__ == "__main__":
    unittest.main()
