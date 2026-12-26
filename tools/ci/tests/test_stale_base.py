"""A green PR Gate only vouches for the tree it ran on, not for later main commits."""

from __future__ import annotations

import base64
import contextlib
import io
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path, PurePosixPath
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/ci"))

import manual_ci  # noqa: E402
import stale_base  # noqa: E402
from stale_base import FRESH, PENDING, STALE, MainCommit  # noqa: E402

BASE = "c" * 40
HEAD = "h" * 40
TARGET = "t" * 40
PR = 7723
PULL_REQUEST = {
    "head": {"sha": HEAD, "ref": "feature", "repo": {"full_name": "fork/r"}},
    "base": {"ref": "main"},
}


def commit(sha: str, subject: str, *files: str) -> MainCommit:
    return MainCommit(sha, subject, tuple(files))


def qualification(
    state="success",
    run=111,
    attempt=1,
    updated="2026-12-03T20:15:37Z",
    context="PR Qualification",
    repo="o/r",
    target_url=None,
    creator=(41898282, "github-actions[bot]"),
) -> dict:
    """A PR Qualification commit status, as the publisher writes it."""
    return {
        "context": context,
        "state": state,
        "target_url": target_url
        or manual_ci.qualification_status_url(repo, run, attempt),
        "creator": {"id": creator[0], "login": creator[1]},
        "created_at": updated,
        "updated_at": updated,
    }


def workflow_run(
    event="pull_request",
    head=HEAD,
    pulls=(PR,),
    path=".github/workflows/pr.yml",
    source=("fork/r", "feature"),
) -> dict:
    """A workflow run read, with the pull requests GitHub lists for it."""
    return {
        "event": event,
        "path": path,
        "head_sha": head,
        "head_repository": {"full_name": source[0]},
        "head_branch": source[1],
        "pull_requests": [{"number": number} for number in pulls],
    }


def check(
    conclusion="success",
    run=111,
    attempt=1,
    completed="2026-12-03T20:15:37Z",
    pr=PR,
    name="PR Gate",
    external_id=None,
) -> dict:
    return {
        "name": name,
        "conclusion": conclusion,
        "external_id": external_id or f"semantic-router-ci:{pr}:{run}:{attempt}",
        "completed_at": completed,
    }


class UnitOfTests(unittest.TestCase):
    def test_go_file_overlaps_by_package(self) -> None:
        self.assertEqual(
            stale_base.unit_of("src/semantic-router/pkg/extproc/a.go"),
            "src/semantic-router/pkg/extproc/",
        )

    def test_other_file_overlaps_by_path(self) -> None:
        self.assertEqual(stale_base.unit_of("website/docs/a.md"), "website/docs/a.md")

    def test_go_file_at_the_root_keeps_its_path(self) -> None:
        self.assertEqual(stale_base.unit_of("main.go"), "main.go")

    def test_a_go_file_go_ignores_keeps_its_path(self) -> None:
        # It is in no package, so it overlaps by path like any other file.
        for path in ("pkg/p/_scratch.go", "pkg/p/.x.go", "pkg/p/testdata/x.go"):
            self.assertEqual(stale_base.unit_of(path), path)


REPO = Path("/repo")
MODULE = "example/router"


def record(name: str, *, root: Path = REPO, **fields) -> dict:
    """A go list -json record for the Router package at src/semantic-router/<name>."""
    return {
        "ImportPath": f"{MODULE}/{name}",
        "Dir": str(root / "src/semantic-router" / name),
        "Module": {"Path": MODULE, "Dir": str(root / "src/semantic-router")},
        **fields,
    }


def imports(*names: str) -> list[str]:
    return [f"{MODULE}/{name}" for name in names]


def unit(name: str) -> str:
    return f"src/semantic-router/{name}/"


def graph(*records: dict) -> stale_base.GoGraph:
    return stale_base.GoGraph.from_records(REPO, records)


def sources(imports_by_file: dict, embeds_by_file: dict | None = None) -> dict:
    """GoSources by file, from each file's import paths and embed patterns."""
    embeds = embeds_by_file or {}
    return {
        path: stale_base.GoSource(
            frozenset(imports_by_file.get(path, ())), tuple(embeds.get(path, ()))
        )
        for path in {*imports_by_file, *embeds}
    }


def with_imports(built: stale_base.GoGraph, imports_by_file: dict):
    """built plus the import edges of these files at the PR head."""
    return built.with_sources(sources(imports_by_file))


class GoGraphRecordTests(unittest.TestCase):
    def test_packages_are_named_by_their_unit(self) -> None:
        built = graph(record("pkg/config"), record("cmd"))
        self.assertEqual(built.packages, {unit("pkg/config"), unit("cmd")})
        self.assertEqual(
            stale_base.unit_of("src/semantic-router/pkg/config/a.go"),
            unit("pkg/config"),
        )

    def test_imports_and_test_imports_are_kept_apart(self) -> None:
        built = graph(
            record("pkg/d"),
            record("pkg/a", Imports=imports("pkg/d")),
            record("pkg/t", TestImports=imports("pkg/d")),
            record("pkg/x", XTestImports=imports("pkg/d")),
        )
        self.assertEqual(built.importers, {unit("pkg/d"): {unit("pkg/a")}})
        self.assertEqual(
            built.test_importers, {unit("pkg/d"): {unit("pkg/t"), unit("pkg/x")}}
        )

    def test_imports_from_outside_the_module_are_dropped(self) -> None:
        built = graph(record("pkg/a", Imports=["fmt", "github.com/other/lib"]))
        self.assertEqual(built.importers, {})

    def test_an_external_test_importing_its_own_package_is_not_an_edge(self) -> None:
        built = graph(record("pkg/a", XTestImports=imports("pkg/a")))
        self.assertEqual(built.test_importers, {})

    def test_embedded_files_are_repo_relative_and_test_embeds_are_kept_apart(
        self,
    ) -> None:
        # go list -json without -test names a test's patterns but never its
        # files (TestEmbedFiles), so tests are matched by their patterns.
        built = graph(
            record(
                "pkg/config",
                EmbedPatterns=["catalog.json", "schemas"],
                EmbedFiles=["catalog.json", "schemas/a.json"],
                TestEmbedPatterns=["golden"],
                XTestEmbedPatterns=["fixtures/*.json"],
            )
        )
        self.assertEqual(
            built.embedded,
            {
                "src/semantic-router/pkg/config/catalog.json": {unit("pkg/config")},
                "src/semantic-router/pkg/config/schemas/a.json": {unit("pkg/config")},
            },
        )
        self.assertEqual(list(built.embed_patterns), [unit("pkg/config")])
        self.assertEqual(len(built.embed_patterns[unit("pkg/config")]), 2)
        self.assertEqual(list(built.test_embed_patterns), [unit("pkg/config")])
        self.assertEqual(len(built.test_embed_patterns[unit("pkg/config")]), 2)
        for path in (
            router("pkg/config/golden/a.txt"),
            router("pkg/config/fixtures/b.json"),
        ):
            self.assertEqual(built.test_embedders(path), {unit("pkg/config")}, path)
            self.assertEqual(built.embedders(path), set(), path)

    def test_imports_of_files_go_list_left_out_join_the_graph(self) -> None:
        # Review on #8422: go list builds without the tags CI sets
        # (integration, dev, race), so it names such a file in IgnoredGoFiles
        # without its imports. A main change to a package only that file
        # imports reached nothing, and the PR was FRESH.
        built = stale_base.GoGraph.from_records(
            REPO,
            [
                record("pkg/d"),
                record("pkg/a", IgnoredGoFiles=["tagged.go"]),
                record("pkg/t", IgnoredGoFiles=["x_test.go"]),
            ],
            sources(
                {
                    router("pkg/a/tagged.go"): ["fmt", *imports("pkg/d")],
                    # An external test package: its import of pkg/t is no edge.
                    router("pkg/t/x_test.go"): imports("pkg/d", "pkg/t"),
                }
            ),
        )
        self.assertEqual(built.importers, {unit("pkg/d"): {unit("pkg/a")}})
        self.assertEqual(built.test_importers, {unit("pkg/d"): {unit("pkg/t")}})
        verdict = stale_base.evaluate(
            PR,
            [router("pkg/a/a.go")],
            BASE,
            [commit("1", "change d", router("pkg/d/d.go"))],
            graph=built,
        )
        self.assertEqual(
            verdict.overlaps[0].units,
            (f"{unit('pkg/a')} (depends on {unit('pkg/d')})",),
        )

    def tagged(self, left_out: dict) -> stale_base.GoGraph:
        """pkg/p, whose only import of pkg/t is in a file go list left out."""
        names = [PurePosixPath(p).name for p in left_out if "/pkg/p/" in p]
        return stale_base.GoGraph.from_records(
            REPO,
            [record("pkg/p", IgnoredGoFiles=names)],
            sources(left_out),
        )

    def test_an_import_only_a_build_tag_includes_is_followed(self) -> None:
        # Review on #8422: CI builds with tags go list does not set, and on
        # other platforms. Neither a //go:build line nor a file name like
        # _arm64.go may hide an edge, test files' included.
        for name in ("p_integration.go", "p_race.go", "p_arm64.go", "p_dev_test.go"):
            with self.subTest(name=name):
                built = self.tagged({router(f"pkg/p/{name}"): imports("pkg/t")})
                verdict = stale_base.evaluate(
                    PR,
                    [router("pkg/p/a.go")],
                    BASE,
                    [commit("1", "t", router("pkg/t/t.go"))],
                    graph=built,
                )
                self.assertEqual(
                    verdict.overlaps[0].units,
                    (f"{unit('pkg/p')} (depends on {unit('pkg/t')})",),
                )

    def test_a_package_only_a_build_tag_includes_joins_the_graph(self) -> None:
        # go list has no record for a directory whose files all need a tag;
        # its files are read like any other left out, and it is a package.
        built = self.tagged(
            {
                router("pkg/p/p_integration.go"): imports("pkg/t"),
                router("pkg/t/t.go"): imports("pkg/d"),
            }
        )
        self.assertIn(unit("pkg/t"), built.packages)
        self.assertEqual(built.inputs_of(router("pkg/t/t.go")).build, {unit("pkg/t")})
        verdict = stale_base.evaluate(
            PR,
            [router("pkg/p/a.go")],
            BASE,
            [commit("1", "d", router("pkg/d/d.go"))],
            graph=built,
        )
        self.assertEqual(verdict.state, STALE)

    def test_a_left_out_file_importing_only_the_standard_library_adds_nothing(
        self,
    ) -> None:
        built = self.tagged({router("pkg/p/p_integration.go"): ["fmt", "os"]})
        verdict = stale_base.evaluate(
            PR,
            [router("pkg/p/a.go")],
            BASE,
            [commit("1", "t", router("pkg/t/t.go"))],
            graph=built,
        )
        self.assertEqual(verdict.state, FRESH)

    def test_a_left_out_files_embeds_join_too(self) -> None:
        built = stale_base.GoGraph.from_records(
            REPO,
            [record("pkg/p", IgnoredGoFiles=["p_dev.go"])],
            sources({}, {router("pkg/p/p_dev.go"): ["dev.json"]}),
        )
        self.assertEqual(built.embedders(router("pkg/p/dev.json")), {unit("pkg/p")})

    def test_a_left_out_file_without_its_imports_raises(self) -> None:
        # A graph error, so a file left unread cannot make the result FRESH.
        with self.assertRaises(KeyError):
            graph(record("pkg/a", IgnoredGoFiles=["tagged.go"]))

    def test_a_pattern_go_would_reject_raises(self) -> None:
        # A graph error, so the result is never FRESH for want of a match.
        with self.assertRaises(ValueError):
            graph(record("pkg/config", EmbedPatterns=["data/[a-"]))

    def test_a_malformed_record_raises(self) -> None:
        with self.assertRaises(KeyError):
            graph({"Dir": str(REPO / "src/semantic-router/pkg/a")})
        with self.assertRaises(ValueError):
            stale_base.GoGraph.from_records(
                REPO, [{"ImportPath": "x", "Dir": str(Path("/elsewhere/pkg"))}]
            )

    def test_the_module_comes_from_the_records(self) -> None:
        built = graph(record("pkg/a"), record("cmd"))
        self.assertEqual(
            (built.module_path, built.module_unit), (MODULE, "src/semantic-router/")
        )

    def test_records_that_do_not_name_one_module_raise(self) -> None:
        bare = {k: v for k, v in record("pkg/a").items() if k != "Module"}
        with self.assertRaises(KeyError):
            graph(bare)
        other = record("pkg/b", Module={"Path": "other/mod", "Dir": str(REPO)})
        with self.assertRaises(ValueError):
            graph(record("pkg/a"), other)


def inputs(build=(), test=()) -> stale_base.Inputs:
    return stale_base.Inputs(frozenset(build), frozenset(test))


class GoGraphOwnershipTests(unittest.TestCase):
    """A file is an input of the packages that compile it, embed it, or whose
    tests read it, and of nothing else."""

    built = graph(
        record("pkg/config", EmbedFiles=["catalog.json"]),
        record("pkg/embedding/vecmath"),
        record("pkg/extproc"),
        record("pkg/protocolcodec"),
    )

    def test_a_go_file_is_an_input_of_its_own_package(self) -> None:
        self.assertEqual(
            self.built.inputs_of(router("pkg/config/a.go")),
            inputs(build=[unit("pkg/config")]),
        )
        # Only the package's own tests read a test file: no importer.
        self.assertEqual(
            self.built.inputs_of(router("pkg/config/a_test.go")),
            inputs(test=[unit("pkg/config")]),
        )

    def test_a_go_file_outside_any_package_is_an_input_of_nothing(self) -> None:
        # A deleted package's file is not pinned on the package above it.
        self.assertEqual(self.built.inputs_of(router("pkg/config/gone/a.go")), inputs())

    def test_compiled_and_embedded_files_are_build_inputs(self) -> None:
        for path, package in (
            (router("pkg/config/catalog.json"), "pkg/config"),
            # Built only on arm64; go list on amd64 does not list it.
            (router("pkg/embedding/vecmath/vecmath_arm64.s"), "pkg/embedding/vecmath"),
            (router("pkg/embedding/vecmath/helper.c"), "pkg/embedding/vecmath"),
        ):
            with self.subTest(path=path):
                self.assertEqual(
                    self.built.inputs_of(path), inputs(build=[unit(package)])
                )

    def test_testdata_at_any_depth_is_a_test_input_of_the_package_above(
        self,
    ) -> None:
        vecmath = unit("pkg/embedding/vecmath")
        for name in ("x.yaml", "deep/fixture.go", "stub.s", "deep/testdata/y.json"):
            with self.subTest(name=name):
                self.assertEqual(
                    self.built.inputs_of(f"{vecmath}testdata/{name}"),
                    inputs(test=[vecmath]),
                )
        # A directory with no package of its own belongs to the one above.
        self.assertEqual(
            self.built.inputs_of(f"{vecmath}fixtures/testdata/z.json"),
            inputs(test=[vecmath]),
        )

    def test_testdata_another_package_reads_is_a_test_input_of_it_too(
        self,
    ) -> None:
        # core_test_selection.INPUTS: pkg/extproc's tests read it by path.
        self.assertEqual(
            self.built.inputs_of(router("pkg/protocolcodec/testdata/x.json")),
            inputs(test=[unit("pkg/protocolcodec"), unit("pkg/extproc")]),
        )

    def test_a_file_only_tests_embed_is_a_test_input(self) -> None:
        built = graph(
            record(
                "pkg/p",
                TestEmbedPatterns=["child/fixture.json"],
                XTestEmbedPatterns=["golden"],
            ),
            record("pkg/p/child"),
        )
        for name in ("child/fixture.json", "golden/a.txt"):
            with self.subTest(name=name):
                self.assertEqual(
                    built.inputs_of(router(f"pkg/p/{name}")),
                    inputs(test=[unit("pkg/p")]),
                )
        self.assertEqual(built.inputs_of(router("pkg/p/child/other.json")), inputs())

    def test_a_file_a_package_builds_from_and_tests_is_a_build_input(self) -> None:
        built = graph(record("pkg/p", EmbedPatterns=["testdata/x.json"]))
        self.assertEqual(
            built.inputs_of(router("pkg/p/testdata/x.json")),
            inputs(build=[unit("pkg/p")]),
        )

    def test_files_no_build_or_test_reads_are_inputs_of_nothing(self) -> None:
        # Review on #8422: a README beside a Go file used to belong to the
        # package there, so main editing it made a PR in that package STALE.
        for path in (
            router("pkg/config/README.md"),
            router("pkg/config/AGENTS.md"),
            router("pkg/config/docs/notes.md"),
            router("pkg/config/sub/LICENSE"),
            router("pkg/config/oapi-codegen.yaml"),
            # Go compiles assembly only from a package directory.
            router("pkg/config/asm/x.s"),
            router("go.mod"),
            "website/docs/a.go",
            "README.md",
            # INPUTS entries outside the module wait for a backtest.
            "config/config.yaml",
        ):
            with self.subTest(path=path):
                self.assertEqual(self.built.inputs_of(path), inputs())


class GoGraphDependentsTests(unittest.TestCase):
    def test_the_import_closure_is_transitive_and_names_the_seed(self) -> None:
        built = graph(
            record("pkg/d"),
            record("pkg/c", Imports=imports("pkg/d")),
            record("pkg/b", Imports=imports("pkg/c")),
            record("pkg/unrelated"),
        )
        self.assertEqual(
            built.dependents([unit("pkg/d")]),
            {
                unit("pkg/d"): unit("pkg/d"),
                unit("pkg/c"): unit("pkg/d"),
                unit("pkg/b"): unit("pkg/d"),
            },
        )

    def test_a_test_edge_is_followed_one_step_only(self) -> None:
        built = graph(
            record("pkg/d"),
            record("pkg/a", TestImports=imports("pkg/d")),
            record("pkg/b", Imports=imports("pkg/a")),
        )
        reached = built.dependents([unit("pkg/d")])
        self.assertIn(unit("pkg/a"), reached)
        self.assertNotIn(unit("pkg/b"), reached)

    def test_a_package_reached_by_a_test_edge_still_spreads_through_its_imports(
        self,
    ) -> None:
        # pkg/a reaches pkg/d through its tests and through pkg/c. Visiting the
        # test edge first must not stop pkg/a's importers being walked.
        built = graph(
            record("pkg/d"),
            record("pkg/a", TestImports=imports("pkg/d"), Imports=imports("pkg/c")),
            record("pkg/c", Imports=imports("pkg/d")),
            record("pkg/b", Imports=imports("pkg/a")),
        )
        reached = built.dependents([unit("pkg/d")])
        self.assertEqual(reached[unit("pkg/b")], unit("pkg/d"))

    def test_test_importers_of_every_package_in_the_closure_are_added(self) -> None:
        built = graph(
            record("pkg/d"),
            record("pkg/c", Imports=imports("pkg/d")),
            record("pkg/t", XTestImports=imports("pkg/c")),
        )
        self.assertEqual(
            built.dependents([unit("pkg/d")])[unit("pkg/t")], unit("pkg/d")
        )

    def test_an_import_cycle_terminates(self) -> None:
        built = graph(
            record("pkg/a", Imports=imports("pkg/b")),
            record("pkg/b", Imports=imports("pkg/a")),
        )
        self.assertEqual(
            set(built.dependents([unit("pkg/a")])), {unit("pkg/a"), unit("pkg/b")}
        )

    def test_the_result_does_not_depend_on_seed_or_record_order(self) -> None:
        records = [
            record("pkg/x"),
            record("pkg/y"),
            record("pkg/top", Imports=imports("pkg/x", "pkg/y")),
        ]
        forward = graph(*records).dependents([unit("pkg/x"), unit("pkg/y")])
        backward = graph(*reversed(records)).dependents([unit("pkg/y"), unit("pkg/x")])
        self.assertEqual(forward, backward)
        self.assertEqual(forward[unit("pkg/top")], unit("pkg/x"))

    def test_no_seed_reaches_nothing(self) -> None:
        self.assertEqual(graph(record("pkg/a")).dependents([]), {})


def router(path: str) -> str:
    return f"src/semantic-router/{path}"


# A small Router: extproc imports config, cmd imports extproc, pkg/router's
# tests import a shared helper, and pkg/api imports pkg/router.
ROUTER = graph(
    record("pkg/config", EmbedFiles=["decision_catalog.generated.json"]),
    record("pkg/extproc", Imports=imports("pkg/config")),
    record("cmd", Imports=imports("pkg/extproc")),
    record("pkg/embedding/vecmath"),
    record("internal/testutil"),
    record("pkg/router", TestImports=imports("internal/testutil")),
    record("pkg/api", Imports=imports("pkg/router")),
    record("pkg/unrelated"),
)


class GoIgnoresTests(unittest.TestCase):
    """The go tool skips testdata and names starting with "_" or "."."""

    def test_ignored_paths(self) -> None:
        for path in (
            router("pkg/config/testdata/x.go"),
            router("pkg/config/_examples/x.go"),
            router("pkg/config/.cache/x.go"),
            router("pkg/config/_x.go"),
            router("pkg/config/.x.go"),
        ):
            self.assertTrue(stale_base._go_ignores(path), path)

    def test_built_paths(self) -> None:
        for path in (
            router("pkg/config/a.go"),
            router("pkg/config/a_test.go"),
            router("pkg/config/x_testdata.go"),
            router("pkg/testdatax/a.go"),
        ):
            self.assertFalse(stale_base._go_ignores(path), path)

    def test_an_ignored_go_file_is_an_input_of_nothing(self) -> None:
        # Review on #8422: such a file used to belong to the package beside
        # it, so a main change to a scratch file made a PR there STALE. Go
        # neither builds nor tests it, so it overlaps only by its own path.
        for path in (
            router("pkg/config/_x.go"),
            router("pkg/config/.x.go"),
            router("pkg/config/_examples/x.go"),
        ):
            with self.subTest(path=path):
                self.assertEqual(ROUTER.inputs_of(path), inputs())
                self.assertEqual(stale_base.unit_of(path), path)
                scratch = [commit("1", "scratch", path)]
                beside = stale_base.evaluate(
                    PR, [router("pkg/config/a.go")], BASE, scratch, graph=ROUTER
                )
                self.assertEqual(beside.state, FRESH)
                same = stale_base.evaluate(PR, [path], BASE, scratch, graph=ROUTER)
                self.assertEqual(same.state, STALE)

    def test_an_embedded_file_spreads_even_when_go_would_ignore_it(self) -> None:
        # go:embed can name such files outright, or match them with all:.
        names = ["_defaults.json", "testdata/x.txt", ".hidden.json"]
        built = graph(
            record("pkg/config", EmbedFiles=names),
            record("pkg/extproc", Imports=imports("pkg/config")),
        )
        for name in names:
            with self.subTest(name=name):
                self.assertEqual(
                    built.inputs_of(router(f"pkg/config/{name}")).build,
                    {unit("pkg/config")},
                )
                self.assertFalse(ROUTER.inputs_of(router(f"pkg/config/{name}")).build)
        verdict = stale_base.evaluate(
            PR,
            [router("pkg/extproc/a.go")],
            BASE,
            [commit("1", "defaults", router("pkg/config/_defaults.json"))],
            graph=built,
        )
        self.assertEqual(verdict.state, STALE)
        self.assertEqual(
            verdict.overlaps[0].units,
            (f"{unit('pkg/extproc')} (depends on {unit('pkg/config')})",),
        )

    def test_nothing_outside_the_router_module_spreads(self) -> None:
        for path in (
            "dashboard/backend/handlers/a.go",
            "deploy/operator/api/v1/types.go",
            "perf/cmd/main.go",
            "e2e/pkg/x.go",
            router("go.mod"),
        ):
            self.assertEqual(ROUTER.inputs_of(path), inputs(), path)


class EmbedPatternTests(unittest.TestCase):
    """go:embed patterns match as go list matches them, by path.Match."""

    def matches(self, pattern: str, *paths: str) -> set[str]:
        parsed = stale_base.EmbedPattern.parse(pattern)
        return {path for path in paths if parsed.matches(path)}

    def test_a_glob_matches_within_one_path_element(self) -> None:
        self.assertEqual(
            self.matches(
                "data/*.json",
                "data/a.json",
                "data/.a.json",  # named by the glob itself, so kept
                "data/sub/a.json",
                "data/a.txt",
                "a.json",
            ),
            {"data/a.json", "data/.a.json"},
        )

    def test_a_directory_keeps_hidden_files_below_it_only_with_all(self) -> None:
        paths = (
            "static/a.css",
            "static/deep/b.css",
            "static/_c.css",
            "static/_dir/d.css",
            "static/deep/.e.css",
        )
        self.assertEqual(
            self.matches("static", *paths), {"static/a.css", "static/deep/b.css"}
        )
        self.assertEqual(self.matches("all:static", *paths), set(paths))
        # static/* names _c.css and _dir itself, but not deep/.e.css.
        self.assertEqual(set(paths) - self.matches("static/*", *paths), {paths[-1]})

    def test_classes_ranges_and_escapes(self) -> None:
        names = ("v1.json", "vx.json", "v!.json", "v^.json", "v].json", "v*.json")
        for pattern, matched in (
            ("v[0-9].json", {"v1.json"}),
            ("v[^0-9].json", set(names) - {"v1.json"}),
            ("v[!x].json", {"v!.json", "vx.json"}),  # only ^ negates
            ("v[\\]^].json", {"v].json", "v^.json"}),
            ("v\\*.json", {"v*.json"}),
            ("v[9-0].json", set()),  # an empty range matches nothing
            ("v?.json", set(names)),
        ):
            with self.subTest(pattern=pattern):
                self.assertEqual(self.matches(pattern, *names), matched)

    def test_a_pattern_path_match_rejects_raises(self) -> None:
        for pattern in ("[", "x[", "[]", "[a", "[a-]", "[-a]", "[^]", "x\\"):
            with self.subTest(pattern=pattern), self.assertRaises(ValueError):
                stale_base.EmbedPattern.parse(pattern)


class EmbeddersTests(unittest.TestCase):
    """A file builds into the packages that embed it, even once main drops it."""

    built = graph(
        record(
            "pkg/config",
            EmbedPatterns=["data/*.json", "static"],
            EmbedFiles=["data/a.json", "static/inner/t.txt"],
        ),
        record("pkg/config/static/inner"),
    )

    def test_a_file_go_list_no_longer_names_still_matches_its_pattern(self) -> None:
        deleted = router("pkg/config/data/b.json")
        self.assertNotIn(deleted, self.built.embedded)
        self.assertEqual(self.built.inputs_of(deleted).build, {unit("pkg/config")})
        for path in (
            router("pkg/config/data/b.txt"),
            router("pkg/config/data/sub/b.json"),
            router("pkg/config/b.json"),
        ):
            self.assertEqual(self.built.inputs_of(path).build, set(), path)

    def test_a_file_under_another_package_builds_into_the_one_embedding_it(
        self,
    ) -> None:
        # The nearest package is static/inner, which does not embed it.
        for name in ("t.txt", "deleted.txt"):
            path = router(f"pkg/config/static/inner/{name}")
            self.assertEqual(self.built.inputs_of(path).build, {unit("pkg/config")})
        self.assertEqual(
            self.built.inputs_of(router("pkg/config/static/inner/q.go")).build,
            {unit("pkg/config"), unit("pkg/config/static/inner")},
        )


class InputOwnershipTests(unittest.TestCase):
    """Review on #8422: a non-Go file belongs to a package only if its build
    or its tests read it, on both sides of the comparison."""

    built = graph(
        record(
            "pkg/p",
            EmbedFiles=["data.json"],
            EmbedPatterns=["data.json"],
            TestEmbedPatterns=["child/fixture.json"],
        ),
        record("pkg/p/child"),
        record("pkg/d"),
        record("pkg/q", Imports=imports("pkg/p")),
        record("pkg/extproc", Imports=imports("pkg/d")),
        record("pkg/protocolcodec"),
        record("pkg/routing"),
        record("cmd", Imports=imports("pkg/extproc")),
    )

    def verdict(self, pr_file: str, main_file: str, built=None):
        return stale_base.evaluate(
            PR,
            [router(pr_file)],
            BASE,
            [commit("1", "main", router(main_file))],
            graph=built or self.built,
        )

    def test_a_file_no_build_or_test_reads_beside_the_prs_go_file_is_fresh(
        self,
    ) -> None:
        for main_file in (
            "pkg/p/README.md",
            "pkg/p/AGENTS.md",
            "pkg/p/docs/notes.md",
            "pkg/p/sub/LICENSE",
            "pkg/p/_scratch.go",
        ):
            with self.subTest(main_file=main_file):
                self.assertEqual(self.verdict("pkg/p/a.go", main_file).state, FRESH)

    def test_a_real_input_beside_the_prs_go_file_is_stale(self) -> None:
        for main_file in (
            "pkg/p/data.json",  # embedded
            "pkg/p/vecmath_amd64.s",  # compiled
            "pkg/p/testdata/x.json",
            "pkg/p/testdata/x.go",
            "pkg/p/child/fixture.json",  # embedded by pkg/p's tests
        ):
            with self.subTest(main_file=main_file):
                verdict = self.verdict("pkg/p/a.go", main_file)
                self.assertEqual(verdict.state, STALE)
                self.assertEqual(verdict.overlaps[0].units, (unit("pkg/p"),))

    def test_an_embedded_readme_is_an_input(self) -> None:
        built = graph(record("pkg/p", EmbedPatterns=["README.md"]))
        verdict = self.verdict("pkg/p/a.go", "pkg/p/README.md", built)
        self.assertEqual(verdict.state, STALE)

    def test_the_same_file_on_both_sides_still_overlaps(self) -> None:
        verdict = self.verdict("pkg/p/README.md", "pkg/p/README.md")
        self.assertEqual(verdict.overlaps[0].units, (router("pkg/p/README.md"),))

    def test_testdata_another_package_reads_reaches_only_that_package(
        self,
    ) -> None:
        # core_test_selection.INPUTS: pkg/extproc's tests read
        # pkg/protocolcodec's testdata by path, which no import shows.
        fixture = "pkg/protocolcodec/testdata/x.json"
        verdict = self.verdict("pkg/extproc/a.go", fixture)
        self.assertEqual(
            verdict.overlaps[0].units,
            (f"{unit('pkg/extproc')} (tests read {router(fixture)})",),
        )
        # Other packages, importers of the reader included, do not read it.
        for pr_file in ("pkg/routing/a.go", "cmd/main.go"):
            with self.subTest(pr_file=pr_file):
                self.assertEqual(self.verdict(pr_file, fixture).state, FRESH)
        # The PR side alike: a PR changing the fixture overlaps main's change
        # to the reader, or to a package the reader's tests run on.
        for main_file in ("pkg/extproc/b.go", "pkg/d/d.go"):
            with self.subTest(main_file=main_file):
                self.assertEqual(self.verdict(fixture, main_file).state, STALE)

    def test_a_test_input_reaches_no_importer(self) -> None:
        # pkg/q imports pkg/p, whose tests alone embed the fixture.
        verdict = self.verdict("pkg/q/a.go", "pkg/p/child/fixture.json")
        self.assertEqual(verdict.state, FRESH)

    def test_a_pr_file_belongs_to_the_package_embedding_it(self) -> None:
        # The PR side goes through the same ownership as main's: an edit to
        # a file pkg/p embeds overlaps main's change to pkg/p or to what it
        # imports, but not to a package that imports pkg/p.
        built = graph(
            record(
                "pkg/p",
                Imports=imports("pkg/d"),
                EmbedFiles=["child/r.json"],
                EmbedPatterns=["child/r.json"],
            ),
            record("pkg/p/child"),
            record("pkg/d"),
            record("pkg/q", Imports=imports("pkg/p")),
        )
        for main_file, state in (
            ("pkg/p/b.go", STALE),
            ("pkg/d/d.go", STALE),
            ("pkg/q/a.go", FRESH),
        ):
            with self.subTest(main_file=main_file):
                verdict = self.verdict("pkg/p/child/r.json", main_file, built)
                self.assertEqual(verdict.state, state)


# Router files that no Go build or test reads: documentation, by name
# anywhere in the module, and contracts or generated references that other
# tools read, by path below the module.
DOC_NAMES = frozenset({"AGENTS.md", "README.md", "LICENSE", "OWNER", "OWNERS"})
DOC_PATHS = frozenset(
    {
        "pkg/headers/reference.generated.json",
        "pkg/modelservice/api/oapi-codegen.yaml",
        "pkg/trainingcontract/training-v2.openapi.yaml",
        "pkg/trainingcontract/training-v2.schema.json",
    }
)


def tree_graph(root: Path, tracked: list[str]) -> stale_base.GoGraph:
    """A graph of the Router's packages and their go:embed patterns, read
    from the tracked files with go_embed_patterns: each directory with a Go
    file Go builds is a package, and each //go:embed line adds patterns to
    its code or its tests."""
    module = root / stale_base.MODULE_PATH
    module_path = re.search(
        r"^module\s+(\S+)", (module / "go.mod").read_text(encoding="utf-8"), re.M
    )[1]
    records: dict[str, dict] = {}
    for path in tracked:
        if not path.endswith(".go") or stale_base._go_ignores(path):
            continue
        directory = (root / path).parent
        relative = directory.relative_to(module).as_posix()
        entry = records.setdefault(
            relative,
            {
                "ImportPath": (
                    module_path if relative == "." else f"{module_path}/{relative}"
                ),
                "Dir": str(directory),
                "Module": {"Path": module_path, "Dir": str(module)},
                "EmbedPatterns": [],
                "TestEmbedPatterns": [],
            },
        )
        field = "TestEmbedPatterns" if path.endswith("_test.go") else "EmbedPatterns"
        source = (root / path).read_text(encoding="utf-8", errors="replace")
        entry[field] += stale_base.go_embed_patterns(source)
    return stale_base.GoGraph.from_records(root, records.values())


def unclassified_router_files(root: Path, tracked: list[str]) -> list[str]:
    """Tracked Router files outside testdata, other than Go files, go.mod and
    go.sum, that are an input of no package and not documentation."""
    built = tree_graph(root, tracked)
    prefix = f"{stale_base.MODULE_PATH}/"
    found = []
    for path in tracked:
        name = PurePosixPath(path).name
        if (
            path.endswith(".go")
            or "testdata" in PurePosixPath(path).parts[:-1]
            or name in stale_base.GO_MODULE_FILES
            or name in DOC_NAMES
            or path.removeprefix(prefix) in DOC_PATHS
        ):
            continue
        found_inputs = built.inputs_of(path)
        if not (found_inputs.build or found_inputs.test):
            found.append(path)
    return found


class RouterAssetGuardTests(unittest.TestCase):
    """Narrowing a non-Go file to the packages that read it is the one change
    that removes hits on purpose. A new file some package reads, in a way the
    graph cannot see, would leave scope silently, so it fails here instead."""

    def test_every_router_file_is_an_input_or_documentation(self) -> None:
        tracked = subprocess.run(
            ["git", "-C", str(ROOT), "ls-files", "-z", "--", stale_base.MODULE_PATH],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split("\0")
        tracked = [path for path in tracked if path]
        self.assertIn(f"{stale_base.MODULE_PATH}/go.mod", tracked)
        self.assertEqual(
            unclassified_router_files(ROOT, tracked),
            [],
            "Each of these must be compiled, embedded, read by tests from "
            "testdata or through core_test_selection.INPUTS, or listed as "
            "documentation in DOC_NAMES or DOC_PATHS.",
        )
        for path in sorted(DOC_PATHS):
            self.assertIn(f"{stale_base.MODULE_PATH}/{path}", tracked, path)

    def test_the_guard_catches_an_unclassified_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {
                "go.mod": "module example/router\n",
                "pkg/p/p.go": (
                    "package p\n\n//go:embed data.json\nvar data string\n\n"
                    'var (\n\t//go:embed "table.bin.gz"\n\ttable []byte\n)\n'
                ),
                "pkg/p/p_test.go": "package p\n\n//go:embed `golden`\nvar g string\n",
                "pkg/p/data.json": "{}",
                "pkg/p/table.bin.gz": "",
                "pkg/p/golden/a.txt": "",
                "pkg/p/testdata/x.json": "{}",
                "pkg/p/README.md": "",
                "pkg/p/rules.yaml": "",
            }
            tracked = []
            for name, text in files.items():
                path = Path(tmp, stale_base.MODULE_PATH, name)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
                tracked.append(f"{stale_base.MODULE_PATH}/{name}")
            self.assertEqual(
                unclassified_router_files(root, tracked),
                [f"{stale_base.MODULE_PATH}/pkg/p/rules.yaml"],
            )


def diff(*lines: str) -> str:
    """A unified diff hunk, as GitHub returns it in a pull request's file list."""
    return "\n".join(["@@ -1,4 +1,9 @@ package x", *lines])


def go_file(*header: str) -> str:
    """Go source for package api whose header, after the package clause, is
    these lines, followed by a body."""
    return "\n".join(["package api", "", *header, "", "func f() {}", ""])


BLOB = "b" * 40


def listed_file(path: str, patch: str | None = None, **fields) -> dict:
    """One entry of GitHub's file list for a comparison or pull request: a
    modified file whose blob at the head is BLOB, without a patch unless one
    is given."""
    item = {"filename": path, "status": "modified", "sha": BLOB, **fields}
    if patch is not None:
        item["patch"] = patch
    return item


def compared_files(listed: list):
    """fetch_pr_files for BASE...HEAD, whose comparison lists these files."""
    with mock.patch.object(
        stale_base,
        "gh_json",
        return_value={"status": "ahead", "files": listed},
    ):
        return stale_base.fetch_pr_files("o/r", BASE, HEAD)


def blob(source: str) -> dict:
    """A blob as the API returns it, base64 split over lines."""
    return {
        "content": base64.encodebytes(source.encode()).decode(),
        "encoding": "base64",
    }


class GoImportsTests(unittest.TestCase):
    """Imports are read from a whole Go file, as the compiler reads them."""

    CONFIG = "example/router/pkg/config"

    def imports(self, *header: str) -> frozenset[str]:
        return stale_base.go_imports(go_file(*header))

    def test_every_import_spec_form_is_read(self) -> None:
        found = self.imports(
            'import "example/router/pkg/single"',
            'import x "example/router/pkg/single_alias";',
            "import (",
            '\t"example/router/pkg/block"',
            '\tcfg "example/router/pkg/alias"',
            '\t_ "example/router/pkg/blank"',
            '\t. "example/router/pkg/dot"',
            "\t`example/router/pkg/raw`",
            '\t"example/router/pkg/commented" // why',
            '\tΔ "example/router/pkg/unicode"',
            ")",
        )
        self.assertEqual(
            found,
            {
                f"example/router/pkg/{name}"
                for name in (
                    "single",
                    "single_alias",
                    "block",
                    "alias",
                    "blank",
                    "dot",
                    "raw",
                    "commented",
                    "unicode",
                )
            },
        )

    def test_only_the_declarations_after_the_package_clause_count(self) -> None:
        source = "\n".join(
            [
                "package api",
                'import "fmt"',
                "var names = []string{",
                '\t"example/router/pkg/element",',
                "}",
                "func f() {",
                '\tname := "example/router/pkg/assigned"',
                '\tfmt.Println("example/router/pkg/argument", name)',
                "}",
            ]
        )
        self.assertEqual(stale_base.go_imports(source), {"fmt"})

    def test_crlf_a_byte_order_mark_and_a_build_constraint(self) -> None:
        source = (
            "\ufeff//go:build ignore\r\n\r\npackage api\r\n\r\n"
            'import (\r\n\t"fmt"\r\n\t"example/router/pkg/config"\r\n)\r\n'
        )
        # A constraint excludes the file on some platforms, not on all.
        self.assertEqual(stale_base.go_imports(source), {"fmt", self.CONFIG})

    def test_comments_anywhere_whitespace_may_appear(self) -> None:
        # Go treats a comment as whitespace, and gofmt keeps these as written.
        for header in (
            ['import /* comment */ _ "example/router/pkg/config"'],
            ['/* lead */ import "example/router/pkg/config"'],
            ['import /* a */ cfg /* b */ "example/router/pkg/config" /* c */'],
            ["import (", '\t_ /* why */ "example/router/pkg/config"', ")"],
            ["import (", '\t/* x */ "example/router/pkg/config"', ")"],
            [
                "import (",
                '\tcfg /* a */ /* b */ "example/router/pkg/config" /* c */ // d',
                ")",
            ],
            [
                "import (",
                '\t"example/router/pkg/config" /* opens a longer comment',
                "\t*/",
                ")",
            ],
            ['import"example/router/pkg/config"'],  # tokens may touch
        ):
            with self.subTest(header=header):
                self.assertEqual(self.imports(*header), {self.CONFIG})

    def test_a_quote_in_a_comment_over_several_lines(self) -> None:
        # A quote or backtick in a comment's text starts no string.
        for header in (
            [
                "import (",
                '\t/* the old path was "example/router/pkg/',
                '\t   settings" */ "example/router/pkg/config"',
                ")",
            ],
            [
                "import (",
                "\t/* see `go doc",
                '\t   */ _ "example/router/pkg/config"',
                ")",
            ],
            ['/* "a" and', '   "b */ import "example/router/pkg/config"'],
        ):
            with self.subTest(header=header):
                self.assertEqual(self.imports(*header), {self.CONFIG})

    def test_a_group_paren_on_a_spec_line(self) -> None:
        # gofmt and gofumpt keep a group's ( or ) on a spec's line.
        for header in (
            ["import (", '\t_ "example/router/pkg/config" /* why */)'],
            ["import (", '\t"example/router/pkg/config")'],
            ['import ("example/router/pkg/config")'],
            ['import ( cfg "example/router/pkg/config"', ")"],
            ['import (\t"example/router/pkg/config" ) ;'],
        ):
            with self.subTest(header=header):
                self.assertEqual(self.imports(*header), {self.CONFIG})

    def test_specs_a_semicolon_separates(self) -> None:
        for header in (
            ['import ("fmt"; "example/router/pkg/config")'],
            ['import "fmt"; import "example/router/pkg/config"'],
            ["import (", '\t"fmt"; _ "example/router/pkg/config" /* ; */;', ")"],
        ):
            with self.subTest(header=header):
                self.assertEqual(self.imports(*header), {"fmt", self.CONFIG})

    def test_comments_neither_create_nor_hide_an_import(self) -> None:
        for header, expected in (
            (['// import "example/router/pkg/config"'], set()),
            (['/* import "example/router/pkg/config" */'], set()),
            (
                [
                    "import (",
                    '\t"fmt"',
                    "\t/*",
                    '\t"example/router/pkg/config"',
                    "\t*/",
                    ")",
                ],
                {"fmt"},
            ),
            # Comment markers inside a string are part of the string.
            (['import "example/router/pkg/a/*b*/c"'], {"example/router/pkg/a/*b*/c"}),
            (["import `example/router/pkg//raw`"], {"example/router/pkg//raw"}),
        ):
            with self.subTest(header=header):
                self.assertEqual(self.imports(*header), expected)

    def test_escapes_are_read_as_go_reads_them(self) -> None:
        for literal in (
            r'"example/router/pkg/con\x66ig"',
            r'"example/router/pkg/con\146ig"',
            r'"example/router/pkg/\u0063onfig"',
            r'"example/router/pkg/\U00000063onfig"',
            "`example/router/pkg/config\r`",  # a raw string drops \r
        ):
            with self.subTest(literal=literal):
                self.assertEqual(self.imports(f"import {literal}"), {self.CONFIG})
        # \x escapes are bytes, read together as UTF-8.
        self.assertEqual(
            self.imports(r'import "example/router/pkg/\xe4\xb8\xad"'),
            {"example/router/pkg/中"},
        )

    def test_source_without_a_package_clause_declares_nothing(self) -> None:
        for source in (
            'import "fmt"\n',
            "",
            "package\n",
            '/* never closed\npackage api\nimport "fmt"\n',
        ):
            with self.subTest(source=source):
                self.assertEqual(stale_base.go_imports(source), frozenset())


class GoEmbedPatternsTests(unittest.TestCase):
    """//go:embed directives are read from a Go file's text, as go list does."""

    def test_patterns_are_bare_or_quoted_and_space_separated(self) -> None:
        source = "\n".join(
            [
                "package p",
                "",
                "//go:embed a.json static/*.css",
                "var a string",
                "",
                "var (",
                '\t//go:embed "with space.txt" `raw dir` all:hidden',
                "\tb embed.FS",
                ")",
                '//go:embed "esc\\u0061ped.json"\r',
            ]
        )
        self.assertEqual(
            stale_base.go_embed_patterns(source),
            (
                "a.json",
                "static/*.css",
                "with space.txt",
                "raw dir",
                "all:hidden",
                "escaped.json",
            ),
        )

    def test_only_a_go_embed_line_comment_is_a_directive(self) -> None:
        for line in (
            "// go:embed a.json",
            "//go:embedded a.json",
            "/* //go:embed */ var x string",
            "x := 1 //go:embed a.json",
            "//go:embed",
        ):
            with self.subTest(line=line):
                self.assertEqual(
                    stale_base.go_embed_patterns(f"package p\n{line}\n"), ()
                )

    def test_a_source_reads_imports_and_embeds_apart(self) -> None:
        source = stale_base.GoSource.parse(
            go_file(
                f'import "{MODULE}/pkg/d"', "", "//go:embed data.json", "var d []byte"
            )
        )
        self.assertEqual(source.imports, {f"{MODULE}/pkg/d"})
        self.assertEqual(source.embeds, ("data.json",))


class HeadEmbedTests(unittest.TestCase):
    """Review on #8422: go:embed directives at the PR head were never read, so
    an embed the PR adds had no owner."""

    built = graph(
        record("pkg/p", Imports=imports("pkg/d")),
        record("pkg/p/child"),
        record("pkg/d"),
        record("pkg/q", Imports=imports("pkg/p")),
    )

    def verdict(self, pr_files, main_file, embeds, built=None):
        return stale_base.evaluate(
            PR,
            [router(path) for path in pr_files],
            BASE,
            [commit("1", "main", router(main_file))],
            graph=built or self.built,
            pr_sources=sources({}, {router(k): v for k, v in embeds.items()}),
        )

    def test_an_embed_the_pr_adds_owns_the_file_main_changed(self) -> None:
        for pattern in ("child/r.json", "child/*.json", "all:child", "child"):
            with self.subTest(pattern=pattern):
                verdict = self.verdict(
                    ["pkg/p/a.go"], "pkg/p/child/r.json", {"pkg/p/a.go": [pattern]}
                )
                self.assertEqual(verdict.state, STALE)
                self.assertEqual(verdict.overlaps[0].units, (unit("pkg/p"),))

    def test_an_embed_of_another_file_is_fresh(self) -> None:
        verdict = self.verdict(
            ["pkg/p/a.go"], "pkg/p/child/r.json", {"pkg/p/a.go": ["child/other.json"]}
        )
        self.assertEqual(verdict.state, FRESH)

    def test_a_pr_adding_a_file_and_its_embed_meets_mains_dependency(self) -> None:
        verdict = self.verdict(
            ["pkg/p/a.go", "pkg/p/child/r.json"],
            "pkg/d/d.go",
            {"pkg/p/a.go": ["child/r.json"]},
        )
        self.assertEqual(verdict.state, STALE)

    def test_a_test_embed_the_pr_adds_reaches_no_importer(self) -> None:
        embeds = {"pkg/p/a_test.go": ["child/fixture.json"]}
        verdict = self.verdict(["pkg/p/a_test.go"], "pkg/p/child/fixture.json", embeds)
        self.assertEqual(verdict.state, STALE)
        added = self.built.with_sources(
            sources({}, {router(k): v for k, v in embeds.items()})
        )
        self.assertEqual(
            added.inputs_of(router("pkg/p/child/fixture.json")),
            inputs(test=[unit("pkg/p")]),
        )

    def test_head_patterns_join_mains_and_a_bad_one_is_dropped(self) -> None:
        main = graph(record("pkg/p", EmbedPatterns=["old.json"]))
        added = main.with_sources(
            sources({}, {router("pkg/p/a.go"): ["new.json", "[bad"]})
        )
        # A directive the PR removes keeps main's pattern: it can only add.
        for name in ("old.json", "new.json"):
            self.assertEqual(added.embedders(router(f"pkg/p/{name}")), {unit("pkg/p")})
        self.assertEqual(len(added.embed_patterns[unit("pkg/p")]), 2)
        self.assertEqual(main.embedders(router("pkg/p/new.json")), set())


class WithImportsTests(unittest.TestCase):
    """Edges of a PR's files at its head join main's graph without changing it."""

    CONFIG = f"{MODULE}/pkg/config"

    def test_a_non_test_file_adds_an_edge_that_spreads(self) -> None:
        # pkg/router imports nothing on main; the PR makes it import config,
        # and pkg/api imports pkg/router on main.
        added = with_imports(ROUTER, {router("pkg/router/r.go"): [self.CONFIG]})
        reached = added.dependents([unit("pkg/config")])
        self.assertEqual(reached[unit("pkg/router")], unit("pkg/config"))
        self.assertEqual(reached[unit("pkg/api")], unit("pkg/config"))

    def test_a_test_file_adds_a_one_step_test_edge(self) -> None:
        added = with_imports(ROUTER, {router("pkg/router/r_test.go"): [self.CONFIG]})
        reached = added.dependents([unit("pkg/config")])
        self.assertIn(unit("pkg/router"), reached)
        self.assertNotIn(unit("pkg/api"), reached)

    def test_a_package_the_pr_creates_becomes_an_importer(self) -> None:
        added = with_imports(ROUTER, {router("pkg/brandnew/a.go"): [self.CONFIG]})
        self.assertIn(unit("pkg/brandnew"), added.dependents([unit("pkg/config")]))

    def test_paths_outside_the_module_are_dropped(self) -> None:
        added = with_imports(
            ROUTER,
            {
                router("pkg/api/a.go"): [
                    "fmt",
                    "github.com/other/lib",
                    "example/routerx/pkg/a",  # shares the module path's prefix
                ]
            },
        )
        self.assertEqual(added.packages, ROUTER.packages)
        self.assertEqual(added.importers, ROUTER.importers)
        self.assertEqual(added.test_importers, ROUTER.test_importers)

    def test_a_module_path_main_has_no_package_for_joins_at_its_directory(
        self,
    ) -> None:
        # main deleted or moved pkg/old after the Gate's base, or the PR
        # creates it: either way go list on main has no package there.
        added = with_imports(ROUTER, {router("pkg/api/a.go"): [f"{MODULE}/pkg/old"]})
        self.assertIn(unit("pkg/old"), added.packages)
        self.assertEqual(added.importers[unit("pkg/old")], {unit("pkg/api")})
        # Deleting the package's files changes what pkg/api builds against.
        self.assertEqual(
            added.inputs_of(router("pkg/old/a.go")), inputs(build=[unit("pkg/old")])
        )
        self.assertEqual(
            added.inputs_of(router("pkg/old/a_test.go")), inputs(test=[unit("pkg/old")])
        )
        self.assertIn(unit("pkg/api"), added.dependents([unit("pkg/old")]))
        self.assertNotIn(unit("pkg/old"), ROUTER.packages)

    def test_self_imports_and_files_go_ignores_add_nothing(self) -> None:
        added = with_imports(
            ROUTER,
            {
                router("pkg/config/a.go"): [self.CONFIG],
                router("pkg/api/testdata/a.go"): [self.CONFIG],
                router("pkg/api/_tools/a.go"): [self.CONFIG],
                router("pkg/api/.gen/a.go"): [self.CONFIG],
                router("pkg/api/_x.go"): [self.CONFIG],
                router("pkg/api/README.md"): [self.CONFIG],
            },
        )
        self.assertEqual(added.importers, ROUTER.importers)
        self.assertEqual(added.test_importers, ROUTER.test_importers)

    def test_the_original_graph_is_unchanged(self) -> None:
        before = (dict(ROUTER.importers), dict(ROUTER.test_importers))
        with_imports(
            ROUTER,
            {
                router("pkg/api/a.go"): [self.CONFIG],
                router("pkg/api/a_test.go"): [self.CONFIG],
            },
        )
        self.assertEqual((dict(ROUTER.importers), dict(ROUTER.test_importers)), before)
        self.assertNotIn(unit("pkg/api"), ROUTER.dependents([unit("pkg/config")]))

    def test_import_paths_map_to_packages(self) -> None:
        self.assertEqual(ROUTER.import_units[self.CONFIG], unit("pkg/config"))
        self.assertEqual(len(ROUTER.import_units), len(ROUTER.packages))

    def test_import_paths_map_to_units(self) -> None:
        self.assertEqual(ROUTER.unit_of_import(self.CONFIG), unit("pkg/config"))
        self.assertEqual(ROUTER.unit_of_import(f"{MODULE}/pkg/old"), unit("pkg/old"))
        self.assertEqual(ROUTER.unit_of_import(MODULE), "src/semantic-router/")
        for external in ("fmt", "example/routerx/pkg/a"):
            self.assertIsNone(ROUTER.unit_of_import(external), external)


def added(path: str, package: str) -> dict[str, stale_base.GoSource]:
    """The source of one Router file whose copy at the PR head imports package."""
    return sources({router(path): [f"{MODULE}/{package}"]})


class PrAddedImportTests(unittest.TestCase):
    """Review on #8422: an import the PR adds is not in main's graph."""

    def verdict(self, pr_files, *main_files, pr_sources=None):
        return stale_base.evaluate(
            PR,
            list(pr_files),
            BASE,
            [commit("1", "main", *main_files)],
            graph=ROUTER,
            pr_sources=pr_sources,
        )

    def test_main_changing_a_package_the_pr_starts_importing_is_stale(self) -> None:
        # pkg/api does not import pkg/config on main; the PR's diff adds it.
        pr = [router("pkg/api/a.go")]
        main = router("pkg/config/a.go")
        self.assertEqual(self.verdict(pr, main).state, FRESH)  # main's graph alone
        verdict = self.verdict(pr, main, pr_sources=added("pkg/api/a.go", "pkg/config"))
        self.assertEqual(verdict.state, STALE)
        self.assertEqual(
            verdict.overlaps[0].units,
            (f"{unit('pkg/api')} (depends on {unit('pkg/config')})",),
        )

    def test_a_package_the_pr_creates_is_covered(self) -> None:
        verdict = self.verdict(
            [router("pkg/brandnew/a.go")],
            router("pkg/config/a.go"),
            pr_sources=added("pkg/brandnew/a.go", "pkg/config"),
        )
        self.assertEqual(
            verdict.overlaps[0].units,
            (f"{unit('pkg/brandnew')} (depends on {unit('pkg/config')})",),
        )

    def test_a_new_import_reaches_through_mains_own_edges(self) -> None:
        # The PR makes pkg/api import pkg/extproc, which imports pkg/config.
        verdict = self.verdict(
            [router("pkg/api/a.go")],
            router("pkg/config/a.go"),
            pr_sources=added("pkg/api/a.go", "pkg/extproc"),
        )
        self.assertEqual(
            verdict.overlaps[0].units,
            (f"{unit('pkg/api')} (depends on {unit('pkg/config')})",),
        )

    def test_an_import_a_test_file_adds_counts_for_its_package(self) -> None:
        verdict = self.verdict(
            [router("pkg/api/a_test.go")],
            router("pkg/config/a.go"),
            pr_sources=added("pkg/api/a_test.go", "pkg/config"),
        )
        self.assertEqual(verdict.state, STALE)

    def test_an_external_import_changes_nothing(self) -> None:
        imports = sources({router("pkg/api/a.go"): ["fmt"]})
        verdict = self.verdict(
            [router("pkg/api/a.go")], router("pkg/config/a.go"), pr_sources=imports
        )
        self.assertEqual(verdict.state, FRESH)

    def test_main_deleting_a_package_the_pr_imports_is_stale(self) -> None:
        # Review on #8422: main deleted pkg/old after the Gate's base, so go
        # list on main has no package there and the import was dropped.
        verdict = self.verdict(
            [router("pkg/api/a.go")],
            router("pkg/old/a.go"),
            router("pkg/old/a_test.go"),
            pr_sources=added("pkg/api/a.go", "pkg/old"),
        )
        self.assertEqual(verdict.state, STALE)
        self.assertEqual(
            verdict.overlaps[0].units,
            (f"{unit('pkg/api')} (depends on {unit('pkg/old')})",),
        )

    def test_main_deleting_a_package_the_pr_does_not_import_is_fresh(self) -> None:
        verdict = self.verdict(
            [router("pkg/api/a.go")],
            router("pkg/old/a.go"),
            pr_sources=added("pkg/api/a.go", "pkg/unrelated"),
        )
        self.assertEqual(verdict.state, FRESH)

    def test_a_package_the_pr_creates_and_imports_is_fresh_while_main_leaves_it(
        self,
    ) -> None:
        verdict = self.verdict(
            [router("pkg/api/a.go"), router("pkg/brandnew/b.go")],
            router("pkg/config/a.go"),
            pr_sources=added("pkg/api/a.go", "pkg/brandnew"),
        )
        self.assertEqual(verdict.state, FRESH)


class EvaluateWithGraphTests(unittest.TestCase):
    """A main change reaches the PR through the packages the PR imports."""

    def verdict(self, pr_files, *main_files, graph=ROUTER):
        return stale_base.evaluate(
            PR, list(pr_files), BASE, [commit("1", "main", *main_files)], graph=graph
        )

    def assert_hit(self, verdict, *units) -> None:
        self.assertEqual(verdict.state, STALE)
        self.assertEqual(verdict.overlaps[0].units, units)

    def test_a_change_to_an_imported_package_is_stale(self) -> None:
        # The issue's first repro, FRESH before the graph was consulted.
        pr = [router("pkg/extproc/req_filter_x.go")]
        main = router("pkg/config/canonical_config.go")
        self.assert_hit(
            self.verdict(pr, main),
            f"{unit('pkg/extproc')} (depends on {unit('pkg/config')})",
        )
        self.assertEqual(self.verdict(pr, main, graph=None).state, FRESH)

    def test_a_transitive_import_is_stale(self) -> None:
        self.assert_hit(
            self.verdict([router("cmd/main.go")], router("pkg/config/a.go")),
            f"{unit('cmd')} (depends on {unit('pkg/config')})",
        )

    def test_a_shared_test_helper_reaches_the_tests_that_import_it(self) -> None:
        helper = router("internal/testutil/fake.go")
        self.assert_hit(
            self.verdict([router("pkg/router/r.go")], helper),
            f"{unit('pkg/router')} (depends on {unit('internal/testutil')})",
        )
        # pkg/router's tests import the helper; pkg/router's importers do not.
        self.assertEqual(self.verdict([router("pkg/api/a.go")], helper).state, FRESH)

    def test_a_test_only_change_does_not_reach_importers(self) -> None:
        main = router("pkg/config/loader_test.go")
        self.assertEqual(self.verdict([router("pkg/extproc/a.go")], main).state, FRESH)
        self.assert_hit(
            self.verdict([router("pkg/config/a.go")], main), unit("pkg/config")
        )

    def test_an_embedded_file_reaches_importers(self) -> None:
        main = router("pkg/config/decision_catalog.generated.json")
        self.assert_hit(
            self.verdict([router("pkg/extproc/a.go")], main),
            f"{unit('pkg/extproc')} (depends on {unit('pkg/config')})",
        )
        self.assert_hit(
            self.verdict([router("pkg/config/a.go")], main), unit("pkg/config")
        )

    def test_an_assembly_file_overlaps_its_own_package(self) -> None:
        pr = [router("pkg/embedding/vecmath/vecmath.go")]
        main = router("pkg/embedding/vecmath/vecmath_arm64.s")
        self.assert_hit(self.verdict(pr, main), unit("pkg/embedding/vecmath"))
        # By path alone, a .s file never matched the package's directory.
        self.assertEqual(self.verdict(pr, main, graph=None).state, FRESH)

    def test_testdata_overlaps_its_own_package_but_not_importers(self) -> None:
        fixture = router("pkg/config/testdata/x.yaml")
        self.assert_hit(
            self.verdict([fixture], router("pkg/config/a.go")), unit("pkg/config")
        )
        self.assertEqual(
            self.verdict([router("pkg/extproc/a.go")], fixture).state, FRESH
        )

    def test_unrelated_packages_and_the_reverse_direction_are_fresh(self) -> None:
        self.assertEqual(
            self.verdict(
                [router("pkg/unrelated/a.go")], router("pkg/config/a.go")
            ).state,
            FRESH,
        )
        # Only a main change reaching the PR counts, not the PR reaching main.
        self.assertEqual(
            self.verdict([router("pkg/config/a.go")], router("pkg/extproc/a.go")).state,
            FRESH,
        )

    def test_each_pr_unit_is_named_once_by_its_closest_link(self) -> None:
        verdict = self.verdict(
            [router("pkg/config/a.go"), router("pkg/extproc/b.go")],
            router("pkg/config/c.go"),
            router("go.mod"),
        )
        self.assert_hit(
            verdict,
            unit("pkg/config"),
            f"{unit('pkg/extproc')} (depends on {unit('pkg/config')})",
        )

    def test_the_prs_own_squash_commit_is_still_ignored(self) -> None:
        verdict = stale_base.evaluate(
            PR,
            [router("pkg/extproc/a.go")],
            BASE,
            [commit("1", f"this PR (#{PR})", router("pkg/config/a.go"))],
            graph=ROUTER,
        )
        self.assertEqual(verdict.state, FRESH)


class ModuleFileTests(unittest.TestCase):
    """A go.mod or go.sum change counts against every file of its module that
    Go compiles, a package embeds, or tests read from testdata."""

    def states(self, pr_file: str, module_file: str) -> set[str]:
        """The verdict with and without a graph; the rule needs no graph."""
        return {
            stale_base.evaluate(
                PR, [pr_file], BASE, [commit("1", "bump", module_file)], graph=g
            ).state
            for g in (ROUTER, None)
        }

    def test_go_mod_or_go_sum_alone_is_stale_for_the_modules_go_files(self) -> None:
        # The issue's second repro.
        for module_file in (router("go.mod"), router("go.sum")):
            for pr_file in (
                router("pkg/extproc/a.go"),
                router("pkg/extproc/a_test.go"),
                router("pkg/brandnew/a.go"),  # a package main's graph lacks
                router("pkg/embedding/vecmath/dot_arm64.s"),
            ):
                with self.subTest(module_file=module_file, pr_file=pr_file):
                    self.assertEqual(self.states(pr_file, module_file), {STALE})

    def test_go_mod_or_go_sum_is_stale_for_testdata_and_embedded_files(self) -> None:
        # Review on #8422: a PR that only edited testdata, or a file its
        # package embeds, was FRESH when main bumped go.mod, since the rule
        # read only .go files.
        testdata = router("pkg/config/testdata/case.yaml")
        embedded = router("pkg/config/decision_catalog.generated.json")
        for module_file in (router("go.mod"), router("go.sum")):
            with self.subTest(module_file=module_file):
                self.assertEqual(self.states(testdata, module_file), {STALE})
                # Only the graph knows that pkg/config embeds it.
                verdict = stale_base.evaluate(
                    PR,
                    [embedded],
                    BASE,
                    [commit("1", "bump", module_file)],
                    graph=ROUTER,
                )
                self.assertEqual(
                    verdict.overlaps[0].units, (f"{embedded} ({module_file} changed)",)
                )

    def test_the_hit_names_the_module_file(self) -> None:
        verdict = stale_base.evaluate(
            PR,
            [router("pkg/extproc/a.go")],
            BASE,
            [commit("1", "bump", router("go.mod"), router("go.sum"))],
        )
        self.assertEqual(
            verdict.overlaps[0].units,
            (f"{unit('pkg/extproc')} ({router('go.mod')} changed)",),
        )

    def test_a_go_mod_fixture_under_testdata_makes_no_module(self) -> None:
        # Review on #8422: a PR that also added a go.mod fixture next to the
        # testdata file it edits made that directory its own module, and the
        # file left the Router's scope: FRESH. A fixture is an input like any
        # other testdata file.
        fixture = router("pkg/config/testdata/mod/x.txt")
        fixture_mod = router("pkg/config/testdata/mod/go.mod")
        self.assertFalse(stale_base._is_module_file(fixture_mod))
        for pr_files in ([fixture], [fixture, fixture_mod]):
            for g in (ROUTER, None):
                with self.subTest(pr_files=pr_files, graph=g is not None):
                    verdict = stale_base.evaluate(
                        PR,
                        pr_files,
                        BASE,
                        [commit("1", "bump", router("go.mod"))],
                        graph=g,
                    )
                    self.assertEqual(verdict.state, STALE)

    def test_another_modules_files_and_non_go_files_are_not_affected(self) -> None:
        for pr_file in ("dashboard/backend/handlers/a.go", router("README.md")):
            with self.subTest(pr_file=pr_file):
                self.assertEqual(self.states(pr_file, router("go.mod")), {FRESH})

    def test_every_module_follows_the_rule(self) -> None:
        self.assertEqual(
            self.states("dashboard/backend/handlers/a.go", "dashboard/backend/go.sum"),
            {STALE},
        )
        self.assertEqual(
            self.states(router("pkg/extproc/a.go"), "dashboard/backend/go.mod"),
            {FRESH},
        )

    # Review on #8422: the rule asked whether a PR file was a Go file, not
    # whether a package of the module reads it, and ran one way only.
    TEST_EMBEDS = graph(
        record("pkg/p", TestEmbedPatterns=["child/fixture.json"]),
        record("pkg/p/child"),
        record("pkg/d"),
    )

    def verdict(self, pr_files, main_files, built=ROUTER, **options):
        return stale_base.evaluate(
            PR,
            list(pr_files),
            BASE,
            [commit("1", "main", *main_files)],
            graph=built,
            **options,
        )

    def test_a_go_mod_bump_reaches_a_file_only_tests_embed(self) -> None:
        verdict = self.verdict(
            [router("pkg/p/child/fixture.json")], [router("go.mod")], self.TEST_EMBEDS
        )
        self.assertEqual(verdict.state, STALE)

    def test_a_pr_bumping_only_go_mod_meets_mains_module_changes(self) -> None:
        # Both ways: a PR changing only go.mod was FRESH against main's go.sum
        # or Go changes in the same module.
        for main_file in (router("go.sum"), router("pkg/d/d.go"), router("go.mod")):
            for built in (ROUTER, None):
                with self.subTest(main_file=main_file, graph=built is not None):
                    verdict = self.verdict([router("go.mod")], [main_file], built)
                    self.assertEqual(verdict.state, STALE)
        verdict = self.verdict([router("go.mod")], [router("pkg/d/d.go")])
        self.assertEqual(
            verdict.overlaps[0].units,
            (f"{router('go.mod')} ({router('pkg/d/d.go')} changed)",),
        )

    def test_a_pr_bumping_go_mod_misses_what_no_package_reads(self) -> None:
        for main_file in (
            router("pkg/config/README.md"),
            router("pkg/config/_scratch.go"),
            "dashboard/backend/handlers/a.go",
            "website/docs/a.md",
        ):
            with self.subTest(main_file=main_file):
                verdict = self.verdict([router("go.mod")], [main_file])
                self.assertEqual(verdict.state, FRESH)

    def test_without_the_graph_any_file_but_documentation_counts(self) -> None:
        # The Router graph failed to load: an embedded file still overlaps,
        # so the result is STALE rather than PENDING.
        verdict = self.verdict(
            [router("pkg/config/decision_catalog.generated.json")],
            [router("go.mod")],
            None,
            pending_reason=stale_base.NO_GRAPH,
        )
        self.assertEqual(verdict.state, STALE)
        # A module with no graph, as perf, the same way.
        for pr_file, state in (
            ("perf/x/data.json", STALE),
            ("perf/cmd/rules.yaml", STALE),
            ("perf/README.md", FRESH),
            ("perf/docs/LICENSE.txt", FRESH),
        ):
            with self.subTest(pr_file=pr_file):
                verdict = self.verdict([pr_file], ["perf/go.mod"], None)
                self.assertEqual(verdict.state, state)

    def test_another_modules_go_mod_does_not_reach_the_router(self) -> None:
        verdict = self.verdict(
            [router("pkg/config/decision_catalog.generated.json")],
            ["dashboard/backend/go.mod"],
        )
        self.assertEqual(verdict.state, FRESH)

    def test_a_file_belongs_to_the_nearest_module(self) -> None:
        # A nested module's files are not the Router's, though they share
        # its prefix. Unknown to the check, it counts as the Router's.
        nested = router("tools/gen/x.json")
        roots = {"src/semantic-router/", router("tools/gen/")}
        verdict = self.verdict([nested], [router("go.mod")], None, modules=roots)
        self.assertEqual(verdict.state, FRESH)
        verdict = self.verdict([nested], [router("go.mod")], None)
        self.assertEqual(verdict.state, STALE)

    def test_a_workspace_file_reaches_every_module_below_it(self) -> None:
        roots = {"src/semantic-router/", "perf/"}
        for pr_file, state in (
            (router("pkg/extproc/a.go"), STALE),
            ("perf/x/data.json", STALE),
            ("website/x.json", FRESH),  # in no module
        ):
            with self.subTest(pr_file=pr_file):
                verdict = self.verdict([pr_file], ["go.work"], modules=roots)
                self.assertEqual(verdict.state, state)

    def test_module_roots_come_from_the_checkouts_tracked_go_mod_files(self) -> None:
        listed = "\0".join(
            [
                "go.mod",
                "perf/go.mod",
                router("go.mod"),
                router("pkg/x/testdata/mod/go.mod"),  # a fixture, not a module
                "",
            ]
        )
        with mock.patch.object(
            stale_base.subprocess,
            "run",
            return_value=subprocess.CompletedProcess([], 0, stdout=listed),
        ) as run:
            roots = stale_base.go_module_roots(Path("/repo"))
        self.assertEqual(roots, {"", "perf/", "src/semantic-router/"})
        self.assertEqual(
            run.call_args.kwargs["timeout"], stale_base.GIT_TIMEOUT_SECONDS
        )
        # A failed listing gives none: the changed module files still count.
        with (
            mock.patch.object(
                stale_base.subprocess, "run", side_effect=FileNotFoundError("git")
            ),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(stale_base.go_module_roots(Path("/repo")), frozenset())


class PendingReasonTests(unittest.TestCase):
    """What could not be loaded or read never lets the result read FRESH."""

    REASONS = (stale_base.NO_GRAPH, stale_base.NO_HEAD_READ, stale_base.NO_HEAD_TIME)

    def verdict(self, pr_files, *commits, reason):
        return stale_base.evaluate(
            PR, pr_files, BASE, list(commits), pending_reason=reason
        )

    def test_no_overlap_found_is_pending_with_the_reason(self) -> None:
        for reason in self.REASONS:
            with self.subTest(reason=reason):
                verdict = self.verdict(
                    [router("pkg/extproc/a.go")],
                    commit("1", "c", router("pkg/config/a.go")),
                    reason=reason,
                )
                self.assertEqual(
                    (verdict.state, verdict.reason, verdict.base_sha),
                    (PENDING, reason, BASE),
                )

    def test_an_overlap_found_anyway_is_still_stale(self) -> None:
        pr = [router("pkg/extproc/a.go")]
        for main in (
            commit("1", "same package", router("pkg/extproc/b.go")),
            commit("2", "bump", router("go.sum")),
            MainCommit("3", "sweep", ("x.md",), truncated=True),
        ):
            for reason in self.REASONS:
                with self.subTest(main=main.subject, reason=reason):
                    self.assertEqual(self.verdict(pr, main, reason=reason).state, STALE)


class EvaluateTests(unittest.TestCase):
    def test_no_gate_base_is_pending(self) -> None:
        verdict = stale_base.evaluate(
            PR, ["a/b.go"], None, [commit("1", "x", "a/b.go")]
        )
        self.assertEqual(verdict.state, PENDING)

    def test_main_commit_in_other_paths_is_fresh(self) -> None:
        verdict = stale_base.evaluate(
            PR, ["a/b.go"], BASE, [commit("1", "docs", "website/x.md")]
        )
        self.assertEqual(verdict.state, FRESH)
        self.assertEqual(verdict.base_sha, BASE)

    def test_no_main_commit_is_fresh(self) -> None:
        self.assertEqual(stale_base.evaluate(PR, ["a/b.go"], BASE, []).state, FRESH)

    def test_sibling_go_file_in_the_same_package_is_stale(self) -> None:
        verdict = stale_base.evaluate(
            PR, ["pkg/extproc/a.go"], BASE, [commit("1", "fix", "pkg/extproc/b.go")]
        )
        self.assertEqual(verdict.state, STALE)
        self.assertEqual(verdict.overlaps[0].units, ("pkg/extproc/",))

    def test_same_non_go_path_is_stale_but_a_sibling_is_not(self) -> None:
        same = stale_base.evaluate(
            PR, ["config/x.yaml"], BASE, [commit("1", "c", "config/x.yaml")]
        )
        sibling = stale_base.evaluate(
            PR, ["config/x.yaml"], BASE, [commit("1", "c", "config/y.yaml")]
        )
        self.assertEqual((same.state, sibling.state), (STALE, FRESH))

    def test_the_prs_own_squash_commit_is_ignored(self) -> None:
        verdict = stale_base.evaluate(
            PR, ["a/b.go"], BASE, [commit("1", f"[Feature] this PR (#{PR})", "a/b.go")]
        )
        self.assertEqual(verdict.state, FRESH)

    def test_another_pr_number_is_not_ignored(self) -> None:
        verdict = stale_base.evaluate(
            PR, ["a/b.go"], BASE, [commit("1", "other (#77230)", "a/b.go")]
        )
        self.assertEqual(verdict.state, STALE)

    def test_every_overlapping_commit_is_listed(self) -> None:
        verdict = stale_base.evaluate(
            PR,
            ["a/b.go", "c/d.go"],
            BASE,
            [
                commit("1", "one", "a/z.go"),
                commit("2", "two", "c/d.go"),
                commit("3", "no", "q.md"),
            ],
        )
        self.assertEqual([o.sha for o in verdict.overlaps], ["1", "2"])


class PassingGateTests(unittest.TestCase):
    """Only the Gate that passed says what main it tested."""

    def test_the_passing_gate_names_its_run(self) -> None:
        self.assertEqual(stale_base.passing_gate_run([check(run=41)], PR), 41)

    def test_a_newer_failed_gate_does_not_hide_the_earlier_pass(self) -> None:
        checks = [
            check(run=41, completed="2026-12-03T20:15:37Z"),
            check("failure", run=42, completed="2026-12-04T09:00:00Z"),
        ]
        self.assertEqual(stale_base.passing_gate_run(checks, PR), 41)

    def test_a_newer_neutral_or_pending_gate_does_not_hide_the_pass(self) -> None:
        checks = [
            check(run=41, completed="2026-12-03T20:15:37Z"),
            check("neutral", run=42, completed="2026-12-04T09:00:00Z"),
            check(None, run=43, completed=""),
        ]
        self.assertEqual(stale_base.passing_gate_run(checks, PR), 41)

    def test_the_latest_pass_wins(self) -> None:
        checks = [
            check(run=41, completed="2026-12-03T20:15:37Z"),
            check(run=42, completed="2026-12-04T09:00:00Z"),
        ]
        self.assertEqual(stale_base.passing_gate_run(checks, PR), 42)

    def test_another_pull_request_or_check_name_does_not_count(self) -> None:
        checks = [check(pr=1), check(name="CI / Gate"), check(external_id="other:1")]
        self.assertIsNone(stale_base.passing_gate_run(checks, PR))

    def test_no_passing_gate_gives_none(self) -> None:
        self.assertIsNone(stale_base.passing_gate_run([], PR))
        self.assertIsNone(stale_base.passing_gate_run([check("failure")], PR))


class PassingQualificationTests(unittest.TestCase):
    """After the ruleset switch, the PR Qualification status names the run (#9969)."""

    def test_the_passing_status_names_its_run(self) -> None:
        self.assertEqual(
            stale_base.passing_qualification([qualification(run=41)], "o/r"),
            ("2026-12-03T20:15:37Z", 41),
        )

    def test_a_newer_failed_or_pending_status_does_not_hide_the_pass(self) -> None:
        statuses = [
            qualification("pending", run=43, updated="2026-12-05T09:00:00Z"),
            qualification("failure", run=42, updated="2026-12-04T09:00:00Z"),
            qualification(run=41, updated="2026-12-03T20:15:37Z"),
        ]
        self.assertEqual(stale_base.passing_qualification(statuses, "o/r")[1], 41)

    def test_the_latest_pass_wins(self) -> None:
        statuses = [
            qualification(run=42, updated="2026-12-04T09:00:00Z"),
            qualification(run=41, updated="2026-12-03T20:15:37Z"),
        ]
        self.assertEqual(stale_base.passing_qualification(statuses, "o/r")[1], 42)

    def test_another_context_repository_url_or_author_does_not_count(self) -> None:
        statuses = [
            qualification(context="Stale Base"),
            # Anyone with status access can post one under the same name.
            qualification(creator=(1, "someone")),
            qualification(creator=(41898282, "someone")),
            qualification(repo="fork/r"),
            qualification(target_url="https://github.com/o/r/actions/runs/41"),
            qualification(
                target_url="https://example.com/o/r/actions/runs/41/attempts/1"
            ),
            qualification(target_url=None) | {"target_url": None},
        ]
        self.assertIsNone(stale_base.passing_qualification(statuses, "o/r"))

    def test_the_run_must_be_a_pull_request_run_of_this_head_and_pr(self) -> None:
        def qualifies(run):
            return stale_base.run_qualifies_head(run, PR, HEAD, PULL_REQUEST)

        self.assertTrue(qualifies(workflow_run()))
        # GitHub lists no pull request for a fork's run.
        self.assertTrue(qualifies(workflow_run(pulls=())))
        self.assertTrue(qualifies(workflow_run(pulls=(1, PR))))
        self.assertFalse(qualifies(workflow_run(pulls=(1,))))
        self.assertFalse(qualifies(workflow_run(head="f" * 40)))
        self.assertFalse(qualifies(workflow_run(event="workflow_dispatch")))
        # Another workflow's run, even one that uploads a ci-plan artifact.
        self.assertFalse(qualifies(workflow_run(path=".github/workflows/x.yml")))
        # The same head pushed to another branch or repository.
        self.assertFalse(qualifies(workflow_run(pulls=(), source=("fork/r", "other"))))
        self.assertFalse(qualifies(workflow_run(pulls=(), source=("o/r", "feature"))))
        self.assertFalse(qualifies({"pull_requests": None}))


class GatePlanTests(unittest.TestCase):
    def test_a_full_sha_base_is_used(self) -> None:
        self.assertEqual(stale_base.gate_base({"base_sha": BASE}), BASE)

    def test_a_missing_short_or_wrong_type_base_is_not_used(self) -> None:
        for plan in (
            None,
            {},
            {"base_sha": ""},
            {"base_sha": "abc123"},
            {"base_sha": 7},
        ):
            self.assertIsNone(stale_base.gate_base(plan), plan)

    def run_download(self, plan_text: str | None, returncode: int = 0):
        def fake(cmd, **kwargs):
            if plan_text is not None:
                (Path(cmd[cmd.index("-D") + 1]) / "plan.json").write_text(plan_text)
            return subprocess.CompletedProcess(cmd, returncode, "", "")

        with (
            mock.patch.object(stale_base.subprocess, "run", side_effect=fake),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            return stale_base.read_plan("o/r", 41)

    def test_a_download_that_hangs_or_cannot_start_gives_none(self) -> None:
        # Review on #8422: check=False does not stop the timeout raising, so
        # a hung download crashed the run instead of giving PENDING.
        for error in (
            subprocess.TimeoutExpired("gh", stale_base.GH_TIMEOUT_SECONDS),
            FileNotFoundError("gh"),
        ):
            log = io.StringIO()
            with (
                self.subTest(error=error),
                mock.patch.object(stale_base.subprocess, "run", side_effect=error),
                contextlib.redirect_stderr(log),
            ):
                self.assertIsNone(stale_base.read_plan("o/r", 41))
                self.assertIn("ci-plan artifact of run 41", log.getvalue())

    def test_the_plan_artifact_is_read(self) -> None:
        self.assertEqual(
            self.run_download(json.dumps({"base_sha": BASE})), {"base_sha": BASE}
        )

    def test_an_expired_artifact_gives_none(self) -> None:
        self.assertIsNone(self.run_download(None, returncode=1))

    def test_a_broken_or_wrong_shaped_plan_gives_none(self) -> None:
        self.assertIsNone(self.run_download("{not json"))
        self.assertIsNone(self.run_download("[1, 2]"))


class CommitsAfterTests(unittest.TestCase):
    def commits_after(self, pages: list):
        with mock.patch.object(stale_base, "gh_pages", return_value=pages):
            return stale_base.commits_after("o/r", BASE, "main")

    def test_an_ahead_comparison_lists_every_page(self) -> None:
        pages = [
            {"status": "ahead", "commits": [{"sha": "1"}, {"sha": "2"}]},
            {"status": "ahead", "commits": [{"sha": "3"}]},
        ]
        self.assertEqual([c["sha"] for c in self.commits_after(pages)], ["1", "2", "3"])

    def test_an_identical_comparison_has_no_commits(self) -> None:
        self.assertEqual(
            self.commits_after([{"status": "identical", "commits": []}]), []
        )

    def test_a_base_that_is_not_an_ancestor_cannot_be_decided(self) -> None:
        for status in ("diverged", "behind"):
            self.assertIsNone(self.commits_after([{"status": status, "commits": []}]))
        self.assertIsNone(self.commits_after([]))


class CollectTests(unittest.TestCase):
    """The base comes from the passing Gate, however many newer runs there are."""

    def collect(
        self,
        checks,
        plan=None,
        listed=None,
        commit_files=(),
        pr_files=(["a/b.go"], False),
        compare_error=False,
        load_graph=None,
        pr_listing=None,
        blobs=None,
        pr_heads=(HEAD,),
        listings=None,
        target_ref_error=False,
        pr_files_error=False,
        commit_read_errors=(),
        graph_revision=BASE,
        check_runs_error=None,
        module_roots=(),
        commit_go_files=None,
        statuses=(),
        runs=None,
        statuses_error=None,
    ):
        """Run collect against mocked GitHub reads.

        commit_go_files maps a main commit's sha to its Router Go files and
        their blob shas (MainCommit.go_files); blobs gives those blobs too.

        pr_files is (paths, truncated) for a PR with no Router Go file to read.
        pr_listing, when given, is GitHub's raw file list for HEAD instead,
        read by the real fetch_pr_files, and blobs maps a blob sha to the
        source of that file at the PR head, or to the error reading it
        raises. pr_heads is the commit the PR points at on each read of it
        or of its own file list, the last one staying, and listings maps
        those other than HEAD to their file lists. commit_files is every
        main commit's files, or a map from a commit's sha to its files.
        load_graph replaces load_router_graph. target_ref_error fails the
        target branch tip read, pr_files_error fails the PR's file list
        read, commit_read_errors are commit shas whose file list cannot be
        read, and check_runs_error is an error the check-runs read raises,
        or a reply it gives instead. statuses are the head commit's commit
        statuses, statuses_error is an error their read raises or a reply it
        gives instead, and runs maps a run id to the workflow run read for it
        (a missing one fails the test). graph_revision is the commit the graph
        checkout is at (None when git cannot name it), or a mock to stand
        in for read_graph_revision. module_roots are the checkout's module
        roots, or a mock to stand in for go_module_roots.
        By default both a graph load and any blob read fail the test, so
        every case that passes neither also proves nothing was loaded or
        read.
        """
        if pr_listing is None:
            pull_files = stale_base.PullFiles(list(pr_files[0]), pr_files[1], {})
            pr_read = mock.patch.object(
                stale_base, "fetch_pr_files", return_value=pull_files
            )
        else:
            pr_read = contextlib.nullcontext()
        sources = blobs or {}
        files_of = {HEAD: pr_listing, **(listings or {})}
        timeline = list(pr_heads)

        def pr_head():
            return timeline.pop(0) if len(timeline) > 1 else timeline[0]

        def gh_json(endpoint, *args, timeout=stale_base.GH_TIMEOUT_SECONDS):
            if "/git/blobs/" in endpoint:
                sha = endpoint.rsplit("/", 1)[1]
                if sha not in sources:
                    raise AssertionError(f"blob {sha} read")
                if isinstance(sources[sha], BaseException):
                    raise sources[sha]
                return blob(sources[sha])
            if "/compare/" in endpoint:
                if isinstance(pr_files_error, BaseException):
                    raise pr_files_error
                if pr_files_error:
                    raise server_error(503)
                base, head = endpoint.rsplit("/", 1)[1].split("...")
                self.assertEqual(base, BASE)
                return {"status": "ahead", "files": files_of[head]}
            if endpoint == f"repos/o/r/pulls/{PR}":
                return {
                    **PULL_REQUEST,
                    "head": {**PULL_REQUEST["head"], "sha": pr_head()},
                }
            if endpoint.startswith("repos/o/r/git/ref/heads/"):
                if target_ref_error:
                    raise subprocess.CalledProcessError(1, "gh")
                return {"object": {"sha": TARGET}}
            if endpoint == f"repos/o/r/commits/{HEAD}/statuses?per_page=100":
                if isinstance(statuses_error, BaseException):
                    raise statuses_error
                if statuses_error is not None:
                    return statuses_error
                return list(statuses)
            if endpoint.startswith("repos/o/r/actions/runs/"):
                run_id = int(endpoint.rsplit("/", 1)[1])
                if run_id not in (runs or {}):
                    raise AssertionError(f"run {run_id} read")
                return runs[run_id]
            self.assertIn(f"repos/o/r/commits/{HEAD}/check-runs", endpoint)
            if isinstance(check_runs_error, BaseException):
                raise check_runs_error
            if check_runs_error is not None:
                return check_runs_error
            return {"check_runs": checks}

        def gh_pages(endpoint):
            # The PR's own file list is of the commit it points at when read.
            if endpoint.startswith(f"repos/o/r/pulls/{PR}/files"):
                return files_of[pr_head()]
            raise AssertionError(f"{endpoint} read")

        read_plan = mock.Mock(return_value=plan)
        compare = mock.Mock(
            side_effect=(stale_base.GitReadError if compare_error else None),
            return_value=listed,
        )

        def fetch_commit(repo, item):
            if item["sha"] in commit_read_errors:
                raise stale_base.GitReadError
            files = (
                commit_files.get(item["sha"], ())
                if isinstance(commit_files, dict)
                else commit_files
            )
            return MainCommit(
                item["sha"],
                "subject",
                tuple(files),
                go_files=(commit_go_files or {}).get(item["sha"], {}),
            )

        revision_patch = mock.patch.object(
            stale_base,
            "read_graph_revision",
            (
                graph_revision
                if isinstance(graph_revision, mock.Mock)
                else mock.Mock(return_value=graph_revision)
            ),
        )
        with (
            mock.patch.object(stale_base, "gh_json", side_effect=gh_json),
            mock.patch.object(stale_base, "gh_pages", side_effect=gh_pages),
            mock.patch.object(stale_base, "read_plan", read_plan),
            mock.patch.object(stale_base, "commits_after", compare),
            pr_read,
            mock.patch.object(stale_base, "fetch_commit", side_effect=fetch_commit),
            mock.patch.object(
                stale_base,
                "load_router_graph",
                load_graph or mock.Mock(side_effect=AssertionError("graph loaded")),
            ),
            revision_patch,
            # A server error is retried; each run gets its own budget.
            mock.patch.object(
                stale_base, "RETRIES", stale_base.RetryBudget(stale_base.RETRY_BUDGET)
            ),
            mock.patch.object(stale_base.time, "sleep"),
            mock.patch.object(
                stale_base,
                "go_module_roots",
                (
                    module_roots
                    if isinstance(module_roots, mock.Mock)
                    else mock.Mock(return_value=frozenset(module_roots))
                ),
            ),
        ):
            head, verdict = stale_base.collect("o/r", PR)
        return head, verdict, read_plan, compare

    def collect_router(self, load_graph, commit_files, pr_file=None):
        """collect for a one-file Router PR (pkg/extproc by default) with one
        main commit after it."""
        return self.collect(
            [check()],
            plan={"base_sha": BASE},
            listed=[{"sha": "1" * 40}],
            commit_files=commit_files,
            pr_files=([pr_file or router("pkg/extproc/a.go")], False),
            load_graph=load_graph,
        )[1]

    DEPENDS_ON_CONFIG = (f"{unit('pkg/api')} (depends on {unit('pkg/config')})",)
    CONFIG_CHANGE = (router("pkg/config/a.go"),)

    def collect_head(
        self, head_source, patch=None, commit_files=CONFIG_CHANGE, sha=BLOB
    ):
        """collect for a PR whose only file is pkg/api/a.go, read from GitHub's
        raw file list with this patch (none by default) and blob sha, and
        this copy at the PR head, or the error reading it raises. pkg/api
        does not import pkg/config on main, and main changes pkg/config after
        the Gate's base unless commit_files says otherwise."""
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            verdict = self.collect(
                [check()],
                plan={"base_sha": BASE},
                listed=[{"sha": "1" * 40}],
                commit_files=commit_files,
                load_graph=mock.Mock(return_value=ROUTER),
                pr_listing=[listed_file(router("pkg/api/a.go"), patch, sha=sha)],
                blobs={BLOB: head_source},
            )[1]
        self.log = stderr.getvalue()
        return verdict

    def test_an_import_whose_comment_markers_the_pr_removes_is_stale(self) -> None:
        # Review on #8422: removing only the /* and */ around an import left
        # its line unchanged in the diff, so a parser of the lines the diff
        # adds missed it, and the result was FRESH. Removing a build
        # constraint that kept the file out of main's graph did the same.
        config = f"{MODULE}/pkg/config"
        uncommented = (
            diff(" import (", ' \t"fmt"', "-\t/*", f' \t"{config}"', "-\t*/", " )"),
            go_file("import (", '\t"fmt"', f'\t"{config}"', ")"),
        )
        unconstrained = (
            "\n".join(
                [
                    "@@ -1,5 +1,3 @@",
                    "-//go:build ignore",
                    "-",
                    " package api",
                    " ",
                    f' import "{config}"',
                ]
            ),
            go_file(f'import "{config}"'),
        )
        for patch, head_source in (uncommented, unconstrained):
            with self.subTest(patch=patch):
                verdict = self.collect_head(head_source, patch)
                self.assertEqual(verdict.state, STALE)
                self.assertEqual(verdict.overlaps[0].units, self.DEPENDS_ON_CONFIG)

    def test_an_import_still_commented_at_the_head_is_fresh(self) -> None:
        # Control: the STALE above comes from the head's copy, not the setup.
        head_source = go_file(
            "import (", '\t"fmt"', "\t/*", f'\t"{MODULE}/pkg/config"', "\t*/", ")"
        )
        self.assertEqual(self.collect_head(head_source).state, FRESH)

    def test_imports_in_forms_a_line_parser_missed_are_stale(self) -> None:
        # Review on #8422, earlier rounds: a comment between `import` and the
        # name, a quote in a block comment closing on the import's line, and a
        # ) closing the group after the spec each hid the import, and the
        # result was FRESH.
        config = f"{MODULE}/pkg/config"
        for header in (
            [f'import /* comment */ _ "{config}"'],
            [
                "import (",
                f'\t/* the old path was "{MODULE}/pkg/',
                f'\t   settings" */ "{config}"',
                ")",
            ],
            ["import (", f'\t_ "{config}" /* why */)'],
        ):
            with self.subTest(header=header):
                verdict = self.collect_head(go_file(*header))
                self.assertEqual(verdict.state, STALE)
                self.assertEqual(verdict.overlaps[0].units, self.DEPENDS_ON_CONFIG)

    def test_an_embed_directive_at_the_head_is_read_with_the_imports(self) -> None:
        # Review on #8422: the same blob read for imports carries the PR's
        # go:embed lines, so a file it starts embedding is the PR's input.
        static = [router("pkg/api/static/x.json")]
        embeds = go_file("", "//go:embed static", "var static embed.FS")
        self.assertEqual(self.collect_head(embeds, commit_files=static).state, STALE)
        self.assertEqual(self.collect_head(go_file(), commit_files=static).state, FRESH)

    def test_without_that_import_the_same_pr_is_fresh(self) -> None:
        verdict = self.collect_head(go_file(f'// import _ "{MODULE}/pkg/config"'))
        self.assertEqual(verdict.state, FRESH)

    def test_a_file_github_sent_without_a_diff_is_still_read(self) -> None:
        # GitHub omits the patch of a large diff; the blob at the head has it all.
        verdict = self.collect_head(go_file(f'import "{MODULE}/pkg/config"'))
        self.assertEqual(verdict.state, STALE)
        self.assertEqual(verdict.overlaps[0].units, self.DEPENDS_ON_CONFIG)
        # The read time is logged against the limit, as the graph's load time is.
        self.assertRegex(
            self.log,
            r"Read 1 changed Router Go file\(s\) at the PR head in \d+\.\ds "
            rf"of {stale_base.HEAD_READ_SECONDS}s",
        )

    def test_an_import_of_a_package_main_deleted_after_the_base_is_stale(
        self,
    ) -> None:
        # Review on #8422: main deleted pkg/old after the Gate's base. go list
        # on main has no package there, so the import was dropped, the deleted
        # files reached no importer, and the result was FRESH.
        deleted = (
            router("pkg/old/a.go"),
            router("pkg/old/doc.go"),
            router("pkg/old/a_test.go"),
        )
        verdict = self.collect_head(
            go_file(f'import "{MODULE}/pkg/old"'), commit_files=deleted
        )
        self.assertEqual(verdict.state, STALE)
        self.assertEqual(
            verdict.overlaps[0].units,
            (f"{unit('pkg/api')} (depends on {unit('pkg/old')})",),
        )
        # Control: the same deletion is FRESH for a PR that does not import it.
        verdict = self.collect_head(go_file('import "fmt"'), commit_files=deleted)
        self.assertEqual(verdict.state, FRESH)

    def test_a_file_main_deletes_from_an_embed_glob_is_stale(self) -> None:
        # Review on #8422: main deleted one of the files a go:embed glob in
        # pkg/config matches. Others still match, so go list succeeded and
        # left the deleted file out of EmbedFiles. Nothing tied it to
        # pkg/config, and a PR in pkg/extproc, which imports it, was FRESH.
        main = graph(
            record(
                "pkg/config", EmbedPatterns=["data/*.json"], EmbedFiles=["data/a.json"]
            ),
            record("pkg/extproc", Imports=imports("pkg/config")),
        )

        def collect(deleted):
            with contextlib.redirect_stderr(io.StringIO()):
                return self.collect_router(
                    mock.Mock(return_value=main), [router(f"pkg/config/{deleted}")]
                )

        verdict = collect("data/b.json")
        self.assertEqual(verdict.state, STALE)
        self.assertEqual(
            verdict.overlaps[0].units,
            (f"{unit('pkg/extproc')} (depends on {unit('pkg/config')})",),
        )
        # Control: deleting a file the glob does not match is FRESH.
        self.assertEqual(collect("data/notes.txt").state, FRESH)

    def test_a_go_mod_bump_is_stale_for_a_pr_editing_an_embedded_file(self) -> None:
        # The graph loads for a Router PR file and a Router go.mod change, so
        # the embed is known when the module rule needs it.
        def collect(pr_file):
            with contextlib.redirect_stderr(io.StringIO()):
                return self.collect_router(
                    mock.Mock(return_value=ROUTER), [router("go.mod")], pr_file
                )

        embedded = router("pkg/config/decision_catalog.generated.json")
        verdict = collect(embedded)
        self.assertEqual(verdict.state, STALE)
        self.assertEqual(
            verdict.overlaps[0].units, (f"{embedded} ({router('go.mod')} changed)",)
        )
        # Control: a file nothing builds from is FRESH.
        self.assertEqual(collect(router("pkg/config/README.md")).state, FRESH)

    def test_head_files_are_read_only_once_the_graph_loads(self) -> None:
        # No blobs are given, so any read fails the test.
        listing = [listed_file(router("pkg/api/a.go"))]
        for main_file, loader, state in (
            # The graph is not needed, and the default loader fails if called.
            ("website/docs/a.md", None, FRESH),
            (
                router("pkg/config/a.go"),
                mock.Mock(side_effect=ValueError("x")),
                PENDING,
            ),
        ):
            with self.subTest(main_file=main_file):
                with contextlib.redirect_stderr(io.StringIO()):
                    verdict = self.collect(
                        [check()],
                        plan={"base_sha": BASE},
                        listed=[{"sha": "1" * 40}],
                        commit_files=[main_file],
                        load_graph=loader,
                        pr_listing=listing,
                    )[1]
                self.assertEqual(verdict.state, state)

    def test_a_file_that_cannot_be_read_at_the_head_is_pending(self) -> None:
        # A failed read used to end the run with no status posted.
        head_source = go_file(f'import "{MODULE}/pkg/config"')
        for name, error, sha in (
            (
                "API error",
                subprocess.CalledProcessError(1, "gh", stderr="gh: HTTP 502"),
                BLOB,
            ),
            ("gh missing", FileNotFoundError("gh"), BLOB),
            ("no sha listed", head_source, ""),
        ):
            with self.subTest(name):
                verdict = self.collect_head(error, sha=sha)
                self.assertEqual(
                    (verdict.state, verdict.reason, verdict.base_sha),
                    (PENDING, stale_base.NO_HEAD_READ, BASE),
                )
                self.assertIn("could not be read after", self.log)

    def test_the_read_error_is_logged(self) -> None:
        error = subprocess.CalledProcessError(1, "gh", stderr="gh: HTTP 502")
        self.collect_head(error)
        self.assertIn("CalledProcessError", self.log)
        self.assertIn("gh: HTTP 502", self.log)

    def test_reads_past_the_time_limit_are_pending(self) -> None:
        # A large PR or a slow API used to run on toward the job's limit.
        head_source = go_file(f'import "{MODULE}/pkg/config"')
        for name, limit, source in (
            ("no time left to start", 0, head_source),
            ("a read cut off", 5, subprocess.TimeoutExpired("gh", 5)),
        ):
            with (
                self.subTest(name),
                mock.patch.object(stale_base, "HEAD_READ_SECONDS", limit),
            ):
                verdict = self.collect_head(source)
                self.assertEqual(
                    (verdict.state, verdict.reason), (PENDING, stale_base.NO_HEAD_TIME)
                )
                self.assertIn(f"were read within {limit}s", self.log)

    def test_an_overlap_found_without_the_head_imports_is_still_stale(self) -> None:
        # pkg/api imports pkg/router on main, so main's graph alone finds it.
        error = subprocess.CalledProcessError(1, "gh")
        for commit_files in ((router("pkg/api/b.go"),), (router("pkg/router/r.go"),)):
            with self.subTest(commit_files=commit_files):
                verdict = self.collect_head(error, commit_files=commit_files)
                self.assertEqual(verdict.state, STALE)

    def test_the_graph_finds_a_change_to_an_imported_package(self) -> None:
        loader = mock.Mock(return_value=ROUTER)
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            verdict = self.collect_router(loader, [router("pkg/config/a.go")])
        loader.assert_called_once_with()
        # The load time is logged against the limit, to tune it from real runs.
        self.assertRegex(
            stderr.getvalue(),
            rf"Go package graph loaded in \d+\.\ds of "
            rf"{stale_base.GRAPH_TIMEOUT_SECONDS}s",
        )
        self.assertEqual(verdict.state, STALE)
        self.assertEqual(
            verdict.overlaps[0].units,
            (f"{unit('pkg/extproc')} (depends on {unit('pkg/config')})",),
        )

    def test_a_graph_that_cannot_be_loaded_is_pending_never_fresh(self) -> None:
        for error in (
            FileNotFoundError("go"),
            subprocess.CalledProcessError(1, "go", stderr="go: missing module"),
            subprocess.TimeoutExpired("go", stale_base.GRAPH_TIMEOUT_SECONDS),
            ValueError("empty or incomplete go list graph"),
            KeyError("Dir"),
        ):
            with self.subTest(error=type(error).__name__):
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    verdict = self.collect_router(
                        mock.Mock(side_effect=error), [router("pkg/config/a.go")]
                    )
                self.assertEqual(
                    (verdict.state, verdict.reason), (PENDING, stale_base.NO_GRAPH)
                )
                self.assertIn(type(error).__name__, stderr.getvalue())

    def test_the_go_list_error_is_logged(self) -> None:
        stderr = io.StringIO()
        error = subprocess.CalledProcessError(1, "go", stderr="go: missing module")
        with contextlib.redirect_stderr(stderr):
            self.collect_router(
                mock.Mock(side_effect=error), [router("pkg/config/a.go")]
            )
        self.assertIn("go: missing module", stderr.getvalue())
        self.assertRegex(
            stderr.getvalue(),
            rf"unavailable after \d+\.\ds of {stale_base.GRAPH_TIMEOUT_SECONDS}s",
        )

    def test_the_timeouts_fit_inside_the_workflow_limit(self) -> None:
        # Both workflows stop after 10 minutes. The graph load and the PR head
        # reads after it leave the rest for the job's setup, the other API
        # reads and the status, so a slow run still posts a result.
        bounded = stale_base.GRAPH_TIMEOUT_SECONDS + stale_base.HEAD_READ_SECONDS
        for name in ("stale-base.yml", "dequeue-report.yml"):
            text = (ROOT / ".github/workflows" / name).read_text(encoding="utf-8")
            limit = int(re.search(r"timeout-minutes: (\d+)", text).group(1)) * 60
            with self.subTest(workflow=name):
                self.assertLessEqual(bounded, limit - 90)

    def test_an_overlap_found_without_the_graph_survives_a_load_failure(
        self,
    ) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            verdict = self.collect_router(
                mock.Mock(side_effect=ValueError("broken")),
                [router("pkg/extproc/b.go")],
            )
        self.assertEqual(verdict.state, STALE)

    def test_the_graph_is_not_loaded_when_main_changes_nothing_in_the_router(
        self,
    ) -> None:
        # The default loader fails the test if called.
        verdict = self.collect_router(None, ["website/docs/a.md"])
        self.assertEqual(verdict.state, FRESH)

    def test_no_passing_gate_is_pending_without_reading_a_plan(self) -> None:
        _, verdict, read_plan, _ = self.collect([check("failure")])
        self.assertEqual((verdict.state, verdict.reason), (PENDING, stale_base.NO_GATE))
        read_plan.assert_not_called()

    def test_a_head_with_only_a_passing_qualification_uses_its_run(self) -> None:
        # After the ruleset switch the head has no PR Gate check (#9969).
        _, verdict, read_plan, _ = self.collect(
            [],
            plan={"base_sha": BASE},
            listed=[],
            statuses=[qualification(run=51)],
            runs={51: workflow_run()},
        )
        self.assertEqual(verdict.state, FRESH)
        read_plan.assert_called_once_with("o/r", 51)

    def test_a_head_with_only_an_old_gate_still_uses_it(self) -> None:
        _, verdict, read_plan, _ = self.collect(
            [check(run=41)], plan={"base_sha": BASE}, listed=[]
        )
        self.assertEqual(verdict.state, FRESH)
        read_plan.assert_called_once_with("o/r", 41)

    def test_the_later_of_gate_and_qualification_wins(self) -> None:
        for gate_time, status_time, want in (
            ("2026-12-04T09:00:00Z", "2026-12-03T20:15:37Z", 41),
            ("2026-12-03T20:15:37Z", "2026-12-04T09:00:00Z", 51),
        ):
            with self.subTest(want=want):
                _, _, read_plan, _ = self.collect(
                    [check(run=41, completed=gate_time)],
                    plan={"base_sha": BASE},
                    listed=[],
                    statuses=[qualification(run=51, updated=status_time)],
                    runs={51: workflow_run()},
                )
                read_plan.assert_called_once_with("o/r", want)

    def test_a_qualification_from_another_run_kind_is_refused(self) -> None:
        for run in (
            workflow_run(pulls=(1,)),
            workflow_run(head="f" * 40),
            workflow_run(event="push"),
            workflow_run(path=".github/workflows/other.yml"),
            workflow_run(pulls=(), source=("fork/r", "other")),
        ):
            with self.subTest(run=run):
                _, verdict, read_plan, _ = self.collect(
                    [], statuses=[qualification(run=51)], runs={51: run}
                )
                self.assertEqual(
                    (verdict.state, verdict.reason), (PENDING, stale_base.NO_GATE)
                )
                read_plan.assert_not_called()

    def test_a_failed_or_pending_qualification_is_ignored(self) -> None:
        _, verdict, read_plan, _ = self.collect(
            [], statuses=[qualification("failure"), qualification("pending", run=52)]
        )
        self.assertEqual((verdict.state, verdict.reason), (PENDING, stale_base.NO_GATE))
        read_plan.assert_not_called()

    def test_a_failed_status_or_run_read_is_pending(self) -> None:
        for kwargs in (
            {"statuses_error": subprocess.CalledProcessError(1, "gh")},
            {"statuses_error": {"not": "a list"}},
            {"statuses": [qualification(run=51)], "runs": {51: ["not", "a run"]}},
        ):
            with self.subTest(kwargs=kwargs):
                with contextlib.redirect_stderr(io.StringIO()):
                    _, verdict, read_plan, _ = self.collect(
                        [check(run=41)], plan={"base_sha": BASE}, listed=[], **kwargs
                    )
                self.assertEqual(
                    (verdict.state, verdict.reason),
                    (PENDING, stale_base.NO_CHECKS_READ),
                )
                read_plan.assert_not_called()

    def test_an_unavailable_plan_is_pending(self) -> None:
        _, verdict, _, _ = self.collect([check()], plan=None)
        self.assertEqual((verdict.state, verdict.reason), (PENDING, stale_base.NO_PLAN))

    def test_a_plan_without_a_usable_base_is_pending(self) -> None:
        _, verdict, _, _ = self.collect([check()], plan={"base_sha": "short"})
        self.assertEqual((verdict.state, verdict.reason), (PENDING, stale_base.NO_PLAN))

    def test_a_base_that_cannot_be_compared_is_pending(self) -> None:
        _, verdict, _, _ = self.collect([check()], plan={"base_sha": BASE}, listed=None)
        self.assertEqual((verdict.state, verdict.reason), (PENDING, stale_base.NO_BASE))
        # A failed comparison read is NO_COMPARE, not NO_BASE.
        _, verdict, _, _ = self.collect(
            [check()], plan={"base_sha": BASE}, compare_error=True
        )
        self.assertEqual(
            (verdict.state, verdict.reason), (PENDING, stale_base.NO_COMPARE)
        )

    def test_a_failed_target_ref_read_is_pending(self) -> None:
        _, verdict, _, _ = self.collect(
            [check()], plan={"base_sha": BASE}, target_ref_error=True
        )
        self.assertEqual(
            (verdict.state, verdict.reason), (PENDING, stale_base.NO_TARGET)
        )

    def test_a_failed_pr_files_compare_read_is_pending(self) -> None:
        _, verdict, _, _ = self.collect(
            [check()],
            plan={"base_sha": BASE},
            listed=[{"sha": "1" * 40}],
            pr_files=([], False),
            pr_listing=[],
            pr_files_error=True,
        )
        self.assertEqual(
            (verdict.state, verdict.reason),
            (PENDING, stale_base.NO_PR_FILES_READ),
        )

    def test_a_timed_out_pr_files_compare_read_is_pending(self) -> None:
        _, verdict, _, _ = self.collect(
            [check()],
            plan={"base_sha": BASE},
            listed=[{"sha": "1" * 40}],
            pr_files=([], False),
            pr_listing=[],
            pr_files_error=subprocess.TimeoutExpired("gh", 60),
        )
        self.assertEqual(
            (verdict.state, verdict.reason),
            (PENDING, stale_base.NO_PR_FILES_READ),
        )

    def test_a_pr_files_response_without_file_names_is_pending(self) -> None:
        _, verdict, _, _ = self.collect(
            [check()],
            plan={"base_sha": BASE},
            listed=[{"sha": "1" * 40}],
            pr_listing=[{}],
        )
        self.assertEqual(
            (verdict.state, verdict.reason),
            (PENDING, stale_base.NO_PR_FILES_READ),
        )

    def test_one_unreadable_commit_and_one_overlapping_is_stale(self) -> None:
        _, verdict, _, _ = self.collect(
            [check()],
            plan={"base_sha": BASE},
            listed=[{"sha": "1" * 40}, {"sha": "2" * 40}],
            commit_files=["a/c.go"],
            commit_read_errors=("2" * 40,),
        )
        self.assertEqual(verdict.state, STALE)

    def test_one_unreadable_commit_with_no_overlap_is_pending(self) -> None:
        _, verdict, _, _ = self.collect(
            [check()],
            plan={"base_sha": BASE},
            listed=[{"sha": "1" * 40}, {"sha": "2" * 40}],
            commit_read_errors=("1" * 40, "2" * 40),
        )
        self.assertEqual(
            (verdict.state, verdict.reason),
            (PENDING, stale_base.NO_COMMIT_READ),
        )

    def test_a_graph_read_from_before_the_base_is_pending(self) -> None:
        # Review on #8422: the checkout predates the Gate's base, whose new
        # import of pkg/d the graph lacks, and T1 then changed pkg/d. That
        # graph said FRESH; it is left out (the default load_graph fails the
        # test if called), and the summary names all four commits.
        old = "0" * 40
        _, verdict, _, _ = self.collect(
            [check()],
            plan={"base_sha": BASE},
            listed=[{"sha": "1" * 40}],
            commit_files=[router("pkg/d/x.go")],
            pr_files=([router("pkg/p/a.go")], False),
            graph_revision=old,
        )
        self.assertEqual(
            (verdict.state, verdict.reason), (PENDING, stale_base.NO_GRAPH_REV)
        )
        self.assertEqual(
            (verdict.base_sha, verdict.target_sha, verdict.graph_revision),
            (BASE, TARGET, old),
        )
        text = stale_base.summary_markdown(PR, HEAD, verdict)
        for sha in (HEAD, BASE, TARGET, old):
            self.assertIn(f"`{sha[:9]}`", text)

    def test_a_graph_checkout_outside_the_range_is_still_stale_by_path(self) -> None:
        # Leaving the graph out only loses dependency hits; a commit that
        # changes the PR's own package still overlaps.
        _, verdict, _, _ = self.collect(
            [check()],
            plan={"base_sha": BASE},
            listed=[{"sha": "1" * 40}],
            commit_files=[router("pkg/p/b.go")],
            pr_files=([router("pkg/p/a.go")], False),
            graph_revision="0" * 40,
        )
        self.assertEqual(verdict.state, STALE)
        self.assertEqual(verdict.overlaps[0].units, (unit("pkg/p"),))

    def test_a_graph_checkout_git_cannot_name_is_pending(self) -> None:
        _, verdict, _, _ = self.collect(
            [check()],
            plan={"base_sha": BASE},
            listed=[{"sha": "1" * 40}],
            commit_files=[router("pkg/d/x.go")],
            pr_files=([router("pkg/p/a.go")], False),
            graph_revision=None,
        )
        self.assertEqual(
            (verdict.state, verdict.reason), (PENDING, stale_base.NO_GRAPH_REV)
        )
        self.assertIsNone(verdict.graph_revision)

    def test_an_edge_added_after_the_checkout_is_found_through_its_commit(
        self,
    ) -> None:
        # The checkout X is inside the range but before X2, which adds
        # pkg/p's import of pkg/d by editing pkg/p/b.go; T1 then changes
        # pkg/d. The graph from X lacks the edge, so T1 alone is no overlap,
        # but X2 changes the PR's own package: an edge the graph is missing
        # is always added by a compared commit, which overlaps.
        x, x2, t1 = "1" * 40, "2" * 40, "3" * 40
        _, verdict, _, _ = self.collect(
            [check()],
            plan={"base_sha": BASE},
            listed=[{"sha": x}, {"sha": x2}, {"sha": t1}],
            commit_files={
                x: ["docs/x.md"],
                x2: [router("pkg/p/b.go")],
                t1: [router("pkg/d/d.go")],
            },
            pr_files=([router("pkg/p/a.go")], False),
            load_graph=mock.Mock(return_value=graph(record("pkg/p"), record("pkg/d"))),
            graph_revision=x,
        )
        self.assertEqual(verdict.state, STALE)
        self.assertEqual([o.sha for o in verdict.overlaps], [x2])
        self.assertEqual(verdict.graph_revision, x)

    EMBEDDED = router("pkg/p/child/r.json")
    EMBED_BLOB = "e" * 40

    def collect_embed_after_checkout(
        self, embedder, directive, *, revision="1" * 40, at_checkout=(), blob=None
    ):
        """collect for a PR that edits pkg/p/child/r.json. The graph's
        checkout X is after the Gate's base; T, after it, is the target and
        changes embedder, a file of pkg/p, whose copy at T has this
        go:embed directive (or blob, the error its read raises). The graph
        read at revision gives pkg/p the patterns at_checkout. Returns the
        verdict, and the log in self.log."""
        x, t = "1" * 40, "2" * 40
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            verdict = self.collect(
                [check()],
                plan={"base_sha": BASE},
                listed=[{"sha": x}, {"sha": t}],
                commit_files={x: ["docs/x.md"], t: [embedder]},
                commit_go_files={t: {embedder: self.EMBED_BLOB}},
                blobs={
                    self.EMBED_BLOB: (
                        blob
                        if blob is not None
                        else go_file("", directive, "var r []byte")
                    )
                },
                pr_files=([self.EMBEDDED], False),
                load_graph=mock.Mock(
                    return_value=graph(record("pkg/p", EmbedPatterns=list(at_checkout)))
                ),
                graph_revision=revision,
            )[1]
        self.log = stderr.getvalue()
        return verdict

    def test_an_embed_main_adds_after_the_checkout_is_stale(self) -> None:
        # Review on #8422: T adds //go:embed child/r.json to pkg/p, and the
        # PR edits child/r.json. The graph from X lacks the pattern, T edits
        # only pkg/p, and the PR's unit was only the file, so it was FRESH.
        # A test embed was missed the same way.
        for embedder in (router("pkg/p/a.go"), router("pkg/p/a_test.go")):
            with self.subTest(embedder=embedder):
                verdict = self.collect_embed_after_checkout(
                    embedder, "//go:embed child/r.json"
                )
                self.assertEqual(verdict.state, STALE)
                self.assertEqual(verdict.overlaps[0].sha, "2" * 40)
                self.assertEqual(verdict.overlaps[0].units, (unit("pkg/p"),))
                self.assertIn(
                    "Read 1 Router Go file(s) main changed after the graph's "
                    "checkout",
                    self.log,
                )

    def test_a_graph_read_at_the_target_has_the_embed_and_reads_nothing(
        self,
    ) -> None:
        # With the checkout at T no commit follows it; any blob read here
        # would come back as the embed of another file.
        verdict = self.collect_embed_after_checkout(
            router("pkg/p/a.go"),
            "//go:embed child/other.json",
            revision="2" * 40,
            at_checkout=["child/r.json"],
        )
        self.assertEqual(verdict.state, STALE)
        self.assertNotIn("main changed after the graph's checkout", self.log)

    def test_an_embed_of_another_file_after_the_checkout_is_fresh(self) -> None:
        verdict = self.collect_embed_after_checkout(
            router("pkg/p/a.go"), "//go:embed child/other.json"
        )
        self.assertEqual((verdict.state, verdict.reason), (FRESH, ""))

    def test_a_failed_read_of_mains_file_after_the_checkout_is_pending(
        self,
    ) -> None:
        for failure in (
            subprocess.CalledProcessError(1, "gh", stderr="gh: Not Found (HTTP 404)"),
            FileNotFoundError("gh"),
        ):
            with self.subTest(failure=failure):
                verdict = self.collect_embed_after_checkout(
                    router("pkg/p/a.go"), "", blob=failure
                )
                self.assertEqual(
                    (verdict.state, verdict.reason),
                    (PENDING, stale_base.NO_MAIN_READ),
                )
                self.assertIn(
                    "A Router Go file main changed after the graph's checkout "
                    "could not be read",
                    self.log,
                )

    def test_go_files_after_the_checkout_are_those_left_at_the_last_commit(
        self,
    ) -> None:
        a, b, c = router("pkg/p/a.go"), router("pkg/p/b.go"), router("pkg/p/c.go")
        t1, t2, t3 = "1" * 40, "2" * 40, "3" * 40
        listed = [{"sha": t1}, {"sha": t2}, {"sha": t3}]
        commits = [
            MainCommit(t1, "s", (a, b), go_files={a: "a1" * 20, b: "b1" * 20}),
            # b removed; c renamed to from a, so a is gone too
            MainCommit(t2, "s", (b, c, a), go_files={c: "c2" * 20}),
            MainCommit(t3, "s", (b,), go_files={b: "b3" * 20}),
        ]
        after = stale_base.go_files_after_checkout
        self.assertEqual(after(BASE, listed, commits), {b: "b3" * 20, c: "c2" * 20})
        self.assertEqual(after(t1, listed, commits), {b: "b3" * 20, c: "c2" * 20})
        self.assertEqual(after(t2, listed, commits), {b: "b3" * 20})
        self.assertEqual(after(t3, listed, commits), {})

    def test_a_pr_outside_the_router_never_reads_the_checkout(self) -> None:
        # No graph is needed, so an old checkout changes nothing.
        revision = mock.Mock(return_value="0" * 40)
        _, verdict, _, _ = self.collect(
            [check()],
            plan={"base_sha": BASE},
            listed=[{"sha": "1" * 40}],
            commit_files=[router("pkg/d/x.go")],
            pr_files=(["website/a.md"], False),
            graph_revision=revision,
        )
        self.assertEqual((verdict.state, verdict.reason), (FRESH, ""))
        self.assertIsNone(verdict.graph_revision)
        revision.assert_not_called()

    def test_a_failed_check_runs_read_is_pending(self) -> None:
        # Review on #8422: a failed read after the head must not leave an
        # old status in place; this one is the first read after it.
        failures = (
            subprocess.CalledProcessError(1, "gh", stderr="gh: Not Found (HTTP 404)"),
            subprocess.TimeoutExpired("gh", 60),
            {"message": "Server Error"},
            {"check_runs": None},
            {"check_runs": ["not a run"]},
        )
        for failure in failures:
            with self.subTest(failure=failure):
                _, verdict, read_plan, _ = self.collect(
                    [check()], plan={"base_sha": BASE}, check_runs_error=failure
                )
                self.assertEqual(
                    (verdict.state, verdict.reason),
                    (PENDING, stale_base.NO_CHECKS_READ),
                )
                read_plan.assert_not_called()

    def test_a_graph_read_from_a_commit_sha_is_accepted(self) -> None:
        sha = "1" * 40
        _, verdict, _, _ = self.collect(
            [check()],
            plan={"base_sha": BASE},
            listed=[{"sha": sha}],
            commit_files=[router("pkg/d/x.go")],
            pr_files=([router("pkg/p/a.go")], False),
            load_graph=mock.Mock(
                return_value=graph(
                    record("pkg/p", Imports=imports("pkg/d")),
                    record("pkg/d"),
                )
            ),
            graph_revision=sha,
        )
        self.assertEqual(verdict.state, STALE)
        self.assertEqual(verdict.target_sha, TARGET)
        self.assertEqual(verdict.graph_revision, sha)

    def test_a_graph_read_from_the_base_is_accepted(self) -> None:
        _, verdict, _, _ = self.collect(
            [check()],
            plan={"base_sha": BASE},
            listed=[{"sha": "1" * 40}],
            commit_files=[router("pkg/d/x.go")],
            pr_files=([router("pkg/p/a.go")], False),
            load_graph=mock.Mock(
                return_value=graph(
                    record("pkg/p", Imports=imports("pkg/d")),
                    record("pkg/d"),
                )
            ),
            graph_revision=BASE,
        )
        self.assertEqual(verdict.state, STALE)
        self.assertEqual(verdict.target_sha, TARGET)
        self.assertEqual(verdict.graph_revision, BASE)

    def test_pushes_while_the_files_are_read_leave_the_head_checked(self) -> None:
        # Review on #8422: the PR moved from H1 to H2 while its files were
        # listed, then back to H1 before its head was read again. GitHub had
        # listed H2's files, which main did not touch, and the head matched,
        # so H1 was reported FRESH although main changed a file H1 changes.
        h2 = "e" * 40
        for pr_heads in ((HEAD, h2, HEAD), (HEAD, h2), (HEAD,)):
            with self.subTest(pr_heads=pr_heads):
                head, verdict, _, _ = self.collect(
                    [check()],
                    plan={"base_sha": BASE},
                    listed=[{"sha": "1" * 40}],
                    commit_files=["docs/h1.md"],
                    pr_listing=[listed_file("docs/h1.md")],
                    pr_heads=pr_heads,
                    listings={h2: [listed_file("docs/h2.md")]},
                )
                self.assertEqual(head, HEAD)  # the status goes to H1
                self.assertEqual(verdict.state, STALE)
                self.assertEqual(verdict.overlaps[0].units, ("docs/h1.md",))
        # H2 itself is compared on its own files, which main did not touch.
        _, verdict, _, _ = self.collect(
            [check()],
            plan={"base_sha": BASE},
            listed=[{"sha": "1" * 40}],
            commit_files=["docs/h1.md"],
            pr_listing=[listed_file("docs/h2.md")],
        )
        self.assertEqual(verdict.state, FRESH)

    def test_a_newer_failed_run_does_not_change_the_base(self) -> None:
        checks = [
            check(run=41, completed="2026-12-03T20:15:37Z"),
            check("failure", run=42, completed="2026-12-04T09:00:00Z"),
        ]
        _, verdict, read_plan, compare = self.collect(
            checks, plan={"base_sha": BASE}, listed=[]
        )
        read_plan.assert_called_once_with("o/r", 41)
        compare.assert_called_once_with("o/r", BASE, TARGET)
        self.assertEqual((verdict.state, verdict.base_sha), (FRESH, BASE))

    def test_a_main_commit_after_the_base_that_overlaps_is_stale(self) -> None:
        _, verdict, _, _ = self.collect(
            [check()],
            plan={"base_sha": BASE},
            listed=[{"sha": "1" * 40}],
            commit_files=["a/c.go"],
        )
        self.assertEqual(verdict.state, STALE)
        self.assertEqual(verdict.overlaps[0].units, ("a/",))

    def test_an_incomplete_pr_file_list_without_an_overlap_is_pending(self) -> None:
        def collect(commit_files):
            return self.collect(
                [check()],
                plan={"base_sha": BASE},
                listed=[{"sha": "1" * 40}],
                commit_files=commit_files,
                pr_files=(["a/b.go"], True),
            )[1]

        verdict = collect(["w/x.md"])
        self.assertEqual(
            (verdict.state, verdict.reason), (PENDING, stale_base.NO_PR_FILES)
        )
        # A file that is listed still overlaps.
        verdict = collect(["a/c.go"])
        self.assertEqual((verdict.state, verdict.overlaps[0].units), (STALE, ("a/",)))


class NeedsGraphTests(unittest.TestCase):
    """The graph is read only when it can change the verdict."""

    ROUTER_FILE = router("pkg/extproc/a.go")

    def test_both_sides_changing_the_router_need_it(self) -> None:
        for main_file in (router("pkg/config/a.go"), router("pkg/config/x.json")):
            self.assertTrue(
                stale_base.needs_graph(
                    PR, [self.ROUTER_FILE], [commit("1", "c", main_file)]
                ),
                main_file,
            )

    def test_one_side_outside_the_router_does_not(self) -> None:
        cases = (
            (["dashboard/backend/a.go"], [commit("1", "c", router("pkg/a/a.go"))]),
            ([self.ROUTER_FILE], [commit("1", "c", "website/docs/a.md")]),
            ([self.ROUTER_FILE], []),
        )
        for pr_files, commits in cases:
            with self.subTest(pr_files=pr_files, commits=commits):
                self.assertFalse(stale_base.needs_graph(PR, pr_files, commits))

    def test_commits_compared_without_files_do_not(self) -> None:
        main = router("pkg/config/a.go")
        own = commit("1", f"this PR (#{PR})", main)
        big = MainCommit("2", "sweep", (main,), truncated=True)
        self.assertFalse(stale_base.needs_graph(PR, [self.ROUTER_FILE], [own, big]))


class LoadRouterGraphTests(unittest.TestCase):
    def test_go_list_reads_the_checkout_with_the_longer_timeout(self) -> None:
        module = stale_base.REPO_ROOT / "src/semantic-router"
        records = [
            {
                "ImportPath": "example/router/pkg/a",
                "Dir": str(module / "pkg/a"),
                "Module": {"Path": "example/router", "Dir": str(module)},
            }
        ]
        with (
            mock.patch.object(stale_base, "load_graph", return_value=records) as load,
            # The checkout's own files are read in the tests below.
            mock.patch.object(stale_base, "read_left_out_sources", return_value={}),
        ):
            built = stale_base.load_router_graph()
        self.assertEqual(load.call_args.args[0], stale_base.REPO_ROOT)
        self.assertEqual(
            load.call_args.kwargs["timeout"], stale_base.GRAPH_TIMEOUT_SECONDS
        )
        self.assertEqual(built.packages, {unit("pkg/a")})

    def test_a_package_outside_the_checkout_raises_a_graph_error(self) -> None:
        records = [{"ImportPath": "x", "Dir": str(Path("/elsewhere/pkg"))}]
        with (
            mock.patch.object(stale_base, "load_graph", return_value=records),
            mock.patch.object(stale_base, "read_left_out_sources", return_value={}),
            self.assertRaises(stale_base.GRAPH_ERRORS),
        ):
            stale_base.load_router_graph()

    def load_checkout(self, sources: dict[str, str], records: list[dict]):
        """load_router_graph over a checkout holding these Router files."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, source in sources.items():
                path = root / router(name)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(source, encoding="utf-8")
            with (
                mock.patch.object(stale_base, "REPO_ROOT", root),
                mock.patch.object(
                    stale_base,
                    "load_graph",
                    return_value=[record(**r, root=root) for r in records],
                ),
            ):
                return stale_base.load_router_graph()

    def test_the_files_go_list_left_out_are_read_from_the_checkout(self) -> None:
        built = self.load_checkout(
            {
                "pkg/a/tagged.go": (
                    "//go:build integration\n\npackage a\n\n"
                    f'import (\n\t"fmt"\n\n\t"{MODULE}/pkg/d"\n)\n'
                ),
                "pkg/t/x_test.go": (
                    f'//go:build dev\n\npackage t_test\n\nimport "{MODULE}/pkg/d"\n'
                ),
            },
            [
                {"name": "pkg/d"},
                {"name": "pkg/a", "IgnoredGoFiles": ["tagged.go"]},
                {"name": "pkg/t", "IgnoredGoFiles": ["x_test.go"]},
            ],
        )
        self.assertEqual(built.importers, {unit("pkg/d"): {unit("pkg/a")}})
        self.assertEqual(built.test_importers, {unit("pkg/d"): {unit("pkg/t")}})

    def test_a_package_go_list_has_no_record_for_is_found_and_read(self) -> None:
        # Review on #8422: go list skips a directory whose files a build tag
        # all excludes, so its importer named it only in IgnoredGoFiles.
        built = self.load_checkout(
            {
                "pkg/p/p_integration.go": (
                    f'//go:build integration\n\npackage p\n\nimport "{MODULE}/pkg/t"\n'
                ),
                "pkg/t/t.go": (
                    f'//go:build integration\n\npackage t\n\nimport "{MODULE}/pkg/d"\n'
                ),
                "pkg/t/t_test.go": "//go:build integration\n\npackage t\n",
                # Directories Go would skip are not walked into.
                "pkg/t/testdata/fixture.go": f'package x\n\nimport "{MODULE}/pkg/e"\n',
                "pkg/_tools/gen.go": f'package main\n\nimport "{MODULE}/pkg/e"\n',
                "pkg/.cache/x.go": f'package x\n\nimport "{MODULE}/pkg/e"\n',
                "pkg/nested/go.mod": "module example/nested\n",
                "pkg/nested/x.go": f'package nested\n\nimport "{MODULE}/pkg/e"\n',
                "pkg/t/_scratch.go": f'package t\n\nimport "{MODULE}/pkg/e"\n',
                # A file in a directory go list read is not read again.
                "pkg/d/d.go": "this is not Go",
            },
            [
                {"name": "pkg/d"},
                {"name": "pkg/e"},
                {"name": "pkg/p", "IgnoredGoFiles": ["p_integration.go"]},
            ],
        )
        self.assertEqual(
            built.importers,
            {unit("pkg/t"): {unit("pkg/p")}, unit("pkg/d"): {unit("pkg/t")}},
        )
        self.assertIn(unit("pkg/t"), built.packages)
        for skipped in ("pkg/_tools", "pkg/.cache", "pkg/nested", "pkg/t/testdata"):
            self.assertNotIn(unit(skipped), built.packages, skipped)

    def test_a_left_out_file_that_cannot_be_read_raises_a_graph_error(self) -> None:
        with self.assertRaises(stale_base.GRAPH_ERRORS):
            self.load_checkout({}, [{"name": "pkg/a", "IgnoredGoFiles": ["x.go"]}])


class TruncationTests(unittest.TestCase):
    """An incomplete file list must never read as no overlap."""

    def test_a_commit_with_more_files_than_the_api_lists_is_an_overlap(self) -> None:
        big = stale_base.MainCommit("1", "sweep", ("x/y.md",), truncated=True)
        verdict = stale_base.evaluate(PR, ["a/b.go"], BASE, [big])
        self.assertEqual(verdict.state, STALE)
        self.assertEqual(verdict.overlaps[0].units, (stale_base.TOO_MANY_FILES,))

    def test_a_pr_with_more_files_than_the_api_lists_is_pending_without_overlap(
        self,
    ) -> None:
        docs = commit("1", "docs", "w/x.md")
        # A rerun meets the same limit, so its reason wins over one it may not.
        for pending_reason in ("", stale_base.NO_GRAPH):
            with self.subTest(pending_reason=pending_reason):
                verdict = stale_base.evaluate(
                    PR,
                    ["a/b.go"],
                    BASE,
                    [docs],
                    pr_files_truncated=True,
                    pending_reason=pending_reason,
                )
                self.assertEqual(
                    (verdict.state, verdict.reason), (PENDING, stale_base.NO_PR_FILES)
                )

    def test_a_pr_with_more_files_than_the_api_lists_overlaps_through_them(
        self,
    ) -> None:
        verdict = stale_base.evaluate(
            PR,
            [router("pkg/extproc/a.go")],
            BASE,
            [commit("1", "config", router("pkg/config/a.go"))],
            pr_files_truncated=True,
            graph=ROUTER,
        )
        self.assertEqual(verdict.state, STALE)
        self.assertEqual(
            verdict.overlaps[0].units,
            (f"{unit('pkg/extproc')} (depends on {unit('pkg/config')})",),
        )

    def test_a_truncated_pr_with_no_main_commit_is_still_fresh(self) -> None:
        own = commit("1", f"this PR (#{PR})", "w/x.md")
        for commits in ([], [own]):
            verdict = stale_base.evaluate(
                PR, ["a/b.go"], BASE, commits, pr_files_truncated=True
            )
            self.assertEqual(verdict.state, FRESH, commits)

    def test_the_prs_own_truncated_squash_commit_is_ignored(self) -> None:
        own = stale_base.MainCommit("1", f"this PR (#{PR})", (), truncated=True)
        self.assertEqual(stale_base.evaluate(PR, ["a/b.go"], BASE, [own]).state, FRESH)


class FetchTests(unittest.TestCase):
    def test_a_comparison_without_a_file_list_is_rejected(self) -> None:
        with self.assertRaises(stale_base.GitReadError):
            stale_base._checked(
                lambda: {"status": "ahead"}, stale_base._comparison_files
            )

    def test_a_comparison_with_a_null_file_list_is_rejected(self) -> None:
        with self.assertRaises(stale_base.GitReadError):
            stale_base._checked(
                lambda: {"status": "ahead", "files": None},
                stale_base._comparison_files,
            )

    def test_a_comparison_file_without_a_filename_is_rejected(self) -> None:
        with self.assertRaises(stale_base.GitReadError):
            stale_base._checked(
                lambda: {"status": "ahead", "files": [{"status": "modified"}]},
                stale_base._comparison_files,
            )

    def test_a_comparison_without_a_status_is_rejected(self) -> None:
        with self.assertRaises(stale_base.GitReadError):
            stale_base._checked(lambda: {"files": []}, stale_base._comparison_files)

    def test_a_compare_page_without_a_status_is_rejected(self) -> None:
        with self.assertRaises(stale_base.GitReadError):
            stale_base._checked(lambda: [{}], stale_base._comparison_pages)

    def test_a_compare_page_with_a_non_list_commits_is_rejected(self) -> None:
        with self.assertRaises(stale_base.GitReadError):
            stale_base._checked(
                lambda: [{"status": "ahead", "commits": {}}],
                stale_base._comparison_pages,
            )

    def test_a_compare_commit_without_a_sha_is_rejected(self) -> None:
        for commits in ([{"commit": {}}], [{"sha": None}], ["1" * 40]):
            with (
                self.subTest(commits=commits),
                self.assertRaises(stale_base.GitReadError),
            ):
                stale_base._checked(
                    lambda c=commits: [{"status": "ahead", "commits": c}],
                    stale_base._comparison_pages,
                )

    def test_a_listed_commit_without_a_message_still_counts(self) -> None:
        # An empty subject cannot pass as the PR's own squash commit.
        pages = [{"files": [{"filename": "a.md"}]}]
        with mock.patch.object(stale_base, "gh_pages", return_value=pages):
            fetched = stale_base.fetch_commit("o/r", {"sha": "s1"})
        self.assertEqual((fetched.subject, fetched.files), ("", ("a.md",)))
        verdict = stale_base.evaluate(PR, ["a.md"], BASE, [fetched])
        self.assertEqual(verdict.state, STALE)

    def test_every_page_of_a_commit_is_read(self) -> None:
        pages = [
            {"files": [{"filename": "a.md"}, {"filename": "b.md"}]},
            {"files": [{"filename": "c.md"}]},
        ]
        item = {"sha": "s1", "commit": {"message": "subject\n\nbody"}}
        with mock.patch.object(stale_base, "gh_pages", return_value=pages):
            fetched = stale_base.fetch_commit("o/r", item)
        self.assertEqual(fetched.files, ("a.md", "b.md", "c.md"))
        self.assertEqual(fetched.subject, "subject")
        self.assertFalse(fetched.truncated)

    def test_a_rename_on_main_is_stale_for_a_pr_editing_the_old_path(self) -> None:
        pages = [{"files": [{"filename": "new/a.md", "previous_filename": "old/a.md"}]}]
        item = {"sha": "s1", "commit": {"message": "move a.md"}}
        with mock.patch.object(stale_base, "gh_pages", return_value=pages):
            moved = stale_base.fetch_commit("o/r", item)
        self.assertEqual(moved.files, ("new/a.md", "old/a.md"))
        self.assertFalse(moved.truncated)
        verdict = stale_base.evaluate(PR, ["old/a.md"], BASE, [moved])
        self.assertEqual(verdict.state, STALE)

    def test_a_commits_router_go_files_keep_their_blob_sha(self) -> None:
        # Read when the commit follows the graph's checkout.
        a, b = "a" * 40, "c" * 40
        pages = [
            {
                "files": [
                    listed_file(router("pkg/p/a.go"), sha=a),
                    listed_file(router("pkg/p/new.go"), sha=b, status="added"),
                    listed_file(router("pkg/p/old.go"), status="removed"),
                    listed_file(router("pkg/p/README.md")),
                ]
            }
        ]
        with mock.patch.object(stale_base, "gh_pages", return_value=pages):
            fetched = stale_base.fetch_commit("o/r", {"sha": "s1"})
        self.assertEqual(
            fetched.go_files,
            {router("pkg/p/a.go"): a, router("pkg/p/new.go"): b},
        )

    def test_a_commit_at_the_api_cap_is_marked_truncated(self) -> None:
        page = {
            "files": [{"filename": f"f{i}"} for i in range(stale_base.API_FILE_CAP)]
        }
        item = {"sha": "s1", "commit": {"message": "big"}}
        with mock.patch.object(stale_base, "gh_pages", return_value=[page]):
            self.assertTrue(stale_base.fetch_commit("o/r", item).truncated)

    def test_the_pr_files_are_compared_between_the_two_commits(self) -> None:
        # Not the pull request's own file list, which is of whatever commit
        # it points at when read; no read of the pull request is needed.
        reads = mock.Mock()
        reads.gh_json.return_value = {
            "status": "ahead",
            "files": [{"filename": "a.md"}],
        }
        with (
            mock.patch.object(stale_base, "gh_pages", reads.gh_pages),
            mock.patch.object(stale_base, "gh_json", reads.gh_json),
        ):
            pull_files = stale_base.fetch_pr_files("o/r", BASE, HEAD)
        self.assertEqual(
            reads.mock_calls, [mock.call.gh_json(f"repos/o/r/compare/{BASE}...{HEAD}")]
        )
        self.assertEqual(pull_files.paths, ["a.md"])

    def test_a_rename_counts_the_path_it_left(self) -> None:
        listed = [
            {"filename": "new/a.md", "previous_filename": "old/a.md"},
            {"filename": "b.md"},
        ]
        pull_files = compared_files(listed)
        self.assertEqual(pull_files.paths, ["new/a.md", "old/a.md", "b.md"])
        self.assertFalse(pull_files.truncated)

    def test_a_comparison_at_the_api_cap_is_marked_truncated(self) -> None:
        # It lists no more files than the cap and gives no total, so a list
        # that long may be missing some.
        for count, truncated in (
            (stale_base.COMPARE_FILE_CAP, True),
            (stale_base.COMPARE_FILE_CAP - 1, False),
        ):
            listed = [{"filename": f"f{i}"} for i in range(count)]
            self.assertEqual(compared_files(listed).truncated, truncated, count)


class HeadFileTests(unittest.TestCase):
    """Which changed files are read at the PR head, and how."""

    SHA_A, SHA_C = "a" * 40, "c" * 40

    def test_changed_router_go_files_map_to_their_blob_at_the_head(self) -> None:
        listed = [
            listed_file(router("pkg/api/a.go"), diff('+\t"fmt"'), sha=self.SHA_A),
            # GitHub omits the patch of a large diff; the blob is read anyway.
            listed_file(router("pkg/b/b.go"), status="added", sha=self.SHA_C),
            # another module, a non-Go file, a removed file, files Go ignores
            listed_file("dashboard/backend/a.go"),
            listed_file(router("pkg/api/README.md")),
            listed_file(router("pkg/api/old.go"), status="removed"),
            listed_file(router("pkg/api/testdata/x.go")),
            listed_file(router("pkg/api/_x.go")),
        ]
        self.assertEqual(
            stale_base.router_go_files(listed),
            {router("pkg/api/a.go"): self.SHA_A, router("pkg/b/b.go"): self.SHA_C},
        )

    def test_a_blob_is_read_by_its_sha(self) -> None:
        source = go_file('import Δ "example/router/pkg/config"')
        with mock.patch.object(
            stale_base, "gh_json", return_value=blob(source)
        ) as read:
            self.assertEqual(stale_base.read_blob("o/r", self.SHA_A, 7), source)
        read.assert_called_once_with(f"repos/o/r/git/blobs/{self.SHA_A}", timeout=7)

    def test_a_reply_without_content_is_a_failed_read(self) -> None:
        for reply in (None, [], {}, {"content": None}):
            with (
                self.subTest(reply=reply),
                mock.patch.object(stale_base, "gh_json", return_value=reply),
                self.assertRaises(ValueError),
            ):
                stale_base.read_blob("o/r", self.SHA_A)

    def test_a_missing_or_malformed_sha_fails_only_when_read(self) -> None:
        listed = [{"filename": router("pkg/a/a.go"), "status": "modified"}]
        self.assertEqual(stale_base.router_go_files(listed), {router("pkg/a/a.go"): ""})
        for sha in ("", "abc", "A" * 40, f"{self.SHA_A}/../x"):
            with (
                self.subTest(sha=sha),
                mock.patch.object(stale_base, "gh_json") as read,
            ):
                with self.assertRaises(ValueError):
                    stale_base.read_blob("o/r", sha)
                read.assert_not_called()

    def read_head(self, reply, seconds=stale_base.HEAD_READ_SECONDS):
        """read_head_sources of two files, blobs SHA_A and SHA_C, with this
        time limit. reply is what gh_json returns or raises for a blob, given
        its sha and timeout."""
        go_files = {
            router("pkg/api/a.go"): self.SHA_A,
            router("pkg/b/b.go"): self.SHA_C,
        }
        with (
            mock.patch.object(stale_base, "HEAD_READ_SECONDS", seconds),
            mock.patch.object(
                stale_base,
                "gh_json",
                side_effect=lambda endpoint, timeout: reply(
                    endpoint.rsplit("/", 1)[1], timeout
                ),
            ) as read,
        ):
            return stale_base.read_head_sources("o/r", go_files), read

    def test_each_file_is_read_once_and_its_imports_parsed(self) -> None:
        sources = {
            self.SHA_A: go_file(f'import "{MODULE}/pkg/config"'),
            self.SHA_C: go_file('import "fmt"'),
        }
        read_sources, read = self.read_head(lambda sha, timeout: blob(sources[sha]))
        self.assertEqual(
            {path: source.imports for path, source in read_sources.items()},
            {
                router("pkg/api/a.go"): {f"{MODULE}/pkg/config"},
                router("pkg/b/b.go"): {"fmt"},
            },
        )
        self.assertEqual(read.call_count, 2)

    def test_each_read_gets_no_more_than_the_time_left(self) -> None:
        source = blob(go_file('import "fmt"'))
        for seconds, longest in (
            (5, 5),  # the limit is shorter than one call's own timeout
            (600, stale_base.GH_TIMEOUT_SECONDS),
        ):
            with self.subTest(seconds=seconds):
                timeouts: list[float] = []
                self.read_head(
                    lambda sha, timeout, seen=timeouts: seen.append(timeout) or source,
                    seconds,
                )
                self.assertEqual(len(timeouts), 2)
                for timeout in timeouts:
                    self.assertTrue(0 < timeout <= longest, timeout)

    def test_the_time_limit_ends_the_reads(self) -> None:
        def cut_off(sha, timeout):
            raise subprocess.TimeoutExpired("gh", timeout)

        # No time left to start one, or a read the limit cuts off.
        for seconds, reply in ((0, lambda sha, timeout: {}), (5, cut_off)):
            with (
                self.subTest(seconds=seconds),
                self.assertRaises(stale_base.HeadReadTimeoutError),
            ):
                self.read_head(reply, seconds)

    def test_a_read_that_hits_its_own_timeout_is_a_failed_read(self) -> None:
        # With more time left than one call may take, the call's own limit
        # cut it off: that is a failed read, not the time limit.
        def slow(sha, timeout):
            raise subprocess.TimeoutExpired("gh", timeout)

        with self.assertRaises(subprocess.TimeoutExpired):
            self.read_head(slow, seconds=600)

    def test_a_pure_rename_is_read_and_overlaps_through_the_package_it_left(
        self,
    ) -> None:
        listed = [
            listed_file(
                router("pkg/api/moved.go"),
                previous_filename=router("pkg/extproc/moved.go"),
                status="renamed",
                additions=0,
                deletions=0,
            ),
        ]
        pull_files = compared_files(listed)
        self.assertEqual(pull_files.go_files, {router("pkg/api/moved.go"): BLOB})
        # pkg/extproc imports pkg/config on main, and the file came from there.
        verdict = stale_base.evaluate(
            PR,
            pull_files.paths,
            BASE,
            [commit("1", "config", router("pkg/config/a.go"))],
            graph=ROUTER,
            pr_sources=sources({router("pkg/api/moved.go"): ["fmt"]}),
        )
        self.assertEqual(verdict.state, STALE)
        self.assertIn(
            f"{unit('pkg/extproc')} (depends on {unit('pkg/config')})",
            verdict.overlaps[0].units,
        )


class ReportTests(unittest.TestCase):
    def stale(self) -> stale_base.Verdict:
        return stale_base.evaluate(
            PR,
            ["pkg/extproc/a.go"],
            BASE,
            [
                stale_base.MainCommit(
                    "abcdef0123", "fix extproc (#1)", ("pkg/extproc/b.go",)
                )
            ],
        )

    def test_status_description_fits_the_github_limit(self) -> None:
        many = stale_base.evaluate(
            PR,
            [f"d{i}/f.md" for i in range(500)],
            BASE,
            [commit("1", "big", *(f"d{i}/f.md" for i in range(500)))],
        )
        pending = stale_base.Verdict(PENDING, reason="x" * 400)
        for verdict in (many, pending):
            self.assertLessEqual(
                len(verdict.description()), stale_base.STATUS_DESCRIPTION_LIMIT
            )

    def test_every_state_maps_to_a_commit_status_state(self) -> None:
        self.assertEqual(set(stale_base.STATE_TO_STATUS), {FRESH, STALE, PENDING})
        self.assertEqual(stale_base.STATE_TO_STATUS[STALE], "failure")

    def test_stale_summary_names_the_base_commit_path_and_the_way_out(self) -> None:
        text = stale_base.summary_markdown(PR, "f" * 40, self.stale())
        self.assertIn(f"`{BASE[:9]}`", text)
        self.assertIn("`abcdef012` fix extproc (#1)", text)
        self.assertIn("`pkg/extproc/`", text)
        self.assertIn("Local evidence", text)

    def test_the_summary_names_the_target_and_the_graph_checkout(self) -> None:
        verdict = stale_base.Verdict(
            stale_base.FRESH,
            target_sha=TARGET,
            graph_revision=BASE,
        )
        text = stale_base.summary_markdown(PR, "f" * 40, verdict)
        self.assertIn(f"Comparison target `{TARGET[:9]}`", text)
        self.assertIn(f"Go graph checkout `{BASE[:9]}`", text)

    def test_fresh_summary_has_no_commit_list(self) -> None:
        verdict = stale_base.evaluate(PR, ["a/b.go"], BASE, [])
        text = stale_base.summary_markdown(PR, "f" * 40, verdict)
        self.assertIn("FRESH", text)
        self.assertNotIn("main changed these paths", text)

    def test_pending_summary_says_why_it_cannot_decide(self) -> None:
        verdict = stale_base.Verdict(PENDING, reason=stale_base.NO_GATE)
        text = stale_base.summary_markdown(PR, "f" * 40, verdict)
        self.assertIn("PENDING", text)
        self.assertIn(stale_base.NO_GATE, text)
        self.assertIn(stale_base.RETRY_AFTER_GATE, text)

    def test_a_missing_plan_points_to_the_artifact_not_to_a_new_gate(self) -> None:
        # Review on #8422: a passing Gate exists, so asking for one was wrong
        # when its plan could not be downloaded.
        step = stale_base.pending_step(stale_base.NO_PLAN)
        self.assertIn("ci-plan artifact", step)
        self.assertIn("re-run CI", step)
        self.assertNotEqual(step, stale_base.RETRY_AFTER_GATE)

    def test_a_graph_failure_points_to_the_log_not_to_a_new_gate(self) -> None:
        verdict = stale_base.Verdict(PENDING, reason=stale_base.NO_GRAPH)
        text = stale_base.summary_markdown(PR, "f" * 40, verdict)
        self.assertIn(stale_base.NO_GRAPH, text)
        self.assertIn(stale_base.pending_step(stale_base.NO_GRAPH), text)
        self.assertNotIn("passing PR Gate", text)

    def test_each_pending_reason_has_a_next_step(self) -> None:
        for reason in (stale_base.NO_GATE, stale_base.NO_BASE):
            self.assertEqual(
                stale_base.pending_step(reason), stale_base.RETRY_AFTER_GATE
            )
        self.assertIn("Go package graph", stale_base.pending_step(stale_base.NO_GRAPH))
        # A failed read may pass on a rerun; the time limit is met again, and
        # a Gate on current main leaves nothing to read.
        self.assertIn(
            "Run Stale Base again", stale_base.pending_step(stale_base.NO_HEAD_READ)
        )
        # So is the API's cap on the PR's files.
        for reason in (stale_base.NO_HEAD_TIME, stale_base.NO_PR_FILES):
            self.assertIn("Update the branch", stale_base.pending_step(reason))
        # Every failed GitHub read has the same next step.
        for reason in (
            stale_base.NO_CHECKS_READ,
            stale_base.NO_TARGET,
            stale_base.NO_COMPARE,
            stale_base.NO_PR_FILES_READ,
            stale_base.NO_COMMIT_READ,
        ):
            self.assertIn(
                "Run Stale Base again; if it stays PENDING, its run log names "
                "the failed GitHub read.",
                stale_base.pending_step(reason),
            )
        # A graph read from an unaligned checkout needs a new run.
        self.assertIn(
            "Run Stale Base again as a new run",
            stale_base.pending_step(stale_base.NO_GRAPH_REV),
        )

    def test_a_pending_file_reason_is_named_within_the_limit(self) -> None:
        for reason in (
            stale_base.NO_HEAD_READ,
            stale_base.NO_HEAD_TIME,
            stale_base.NO_PR_FILES,
            stale_base.NO_CHECKS_READ,
            stale_base.NO_TARGET,
            stale_base.NO_COMPARE,
            stale_base.NO_PR_FILES_READ,
            stale_base.NO_COMMIT_READ,
            stale_base.NO_GRAPH_REV,
        ):
            with self.subTest(reason=reason):
                verdict = stale_base.Verdict(PENDING, base_sha=BASE, reason=reason)
                text = stale_base.summary_markdown(PR, "f" * 40, verdict)
                self.assertIn(reason, text)
                self.assertIn(stale_base.pending_step(reason), text)
                self.assertIn(reason, verdict.description())
                self.assertLessEqual(
                    len(verdict.description()), stale_base.STATUS_DESCRIPTION_LIMIT
                )

    def test_descriptions_name_the_go_dependencies(self) -> None:
        self.assertIn("Go packages", stale_base.Verdict(FRESH).description())

    def test_a_unit_reached_twice_is_counted_once(self) -> None:
        verdict = stale_base.evaluate(
            PR,
            [router("pkg/extproc/a.go"), "docs/x.md"],
            BASE,
            [
                commit("1", "config", router("pkg/config/a.go")),
                commit("2", "bump", router("go.sum")),
                commit("3", "docs", "docs/x.md"),
            ],
            graph=ROUTER,
        )
        self.assertEqual(len(verdict.overlaps), 3)
        self.assertIn("main changed 2 of this PR's", verdict.description())
        self.assertLessEqual(
            len(verdict.description()), stale_base.STATUS_DESCRIPTION_LIMIT
        )


def server_error(code: int = 503) -> subprocess.CalledProcessError:
    """What gh raises when GitHub answers with this HTTP status."""
    return subprocess.CalledProcessError(
        1, ["gh", "api", "x"], stderr=f"gh: Server Error (HTTP {code})\n"
    )


class ReadRetryTests(unittest.TestCase):
    """A GitHub read after the head fails into a PENDING reason, retrying
    only a server error, and the run log names the read."""

    def read(self, replies, budget=stale_base.RETRY_BUDGET):
        """Run _checked over replies, each an error to raise or a value to
        return. Returns the result (or the GitReadError), how many reads were
        made, the pauses slept and what was logged."""
        calls = []

        def read():
            reply = replies[len(calls)]
            calls.append(reply)
            if isinstance(reply, BaseException):
                raise reply
            return reply

        log = io.StringIO()
        with (
            mock.patch.object(stale_base, "RETRIES", stale_base.RetryBudget(budget)),
            mock.patch.object(stale_base.time, "sleep") as sleep,
            contextlib.redirect_stderr(log),
        ):
            try:
                result = stale_base._checked(
                    read, stale_base._target_ref, "the tip of main"
                )
            except stale_base.GitReadError as error:
                result = error
        pauses = [c.args[0] for c in sleep.call_args_list]
        return result, len(calls), pauses, log.getvalue()

    def test_a_server_error_is_read_again(self) -> None:
        result, reads, pauses, log = self.read(
            [server_error(503), {"object": {"sha": TARGET}}]
        )
        self.assertEqual((result, reads, pauses), (TARGET, 2, [2]))
        self.assertIn("GitHub read of the tip of main failed; trying again", log)

    def test_a_server_error_that_stays_is_pending_after_two_retries(self) -> None:
        result, reads, pauses, log = self.read([server_error(502)] * 3)
        self.assertIsInstance(result, stale_base.GitReadError)
        self.assertEqual((reads, pauses), (3, list(stale_base.RETRY_PAUSES_SECONDS)))
        self.assertIn("GitHub read of the tip of main failed: CalledProcessError", log)
        self.assertIn("(HTTP 502)", log)

    def test_a_server_error_without_a_json_message_is_read_again(self) -> None:
        # Review on #8422: for GitHub's HTML 502 and 503 pages gh prints
        # "gh: HTTP 502" with no parentheses, which was not retried.
        bare = subprocess.CalledProcessError(
            1, ["gh", "api", "x"], stderr="gh: HTTP 502\n"
        )
        result, reads, pauses, _ = self.read([bare, {"object": {"sha": TARGET}}])
        self.assertEqual((result, reads, pauses), (TARGET, 2, [2]))

    def test_other_failures_are_not_read_again(self) -> None:
        # A client error stays; a timeout already used its whole timeout; a
        # wrong shape is no transient failure.
        for reply in (
            server_error(404),
            subprocess.CalledProcessError(1, "gh", stderr="gh: HTTP 404\n"),
            subprocess.CalledProcessError(1, "gh", stderr="gh: HTTP 5030\n"),
            subprocess.CalledProcessError(1, "gh"),
            subprocess.TimeoutExpired("gh", 60),
            {"object": None},
        ):
            with self.subTest(reply=reply):
                result, reads, pauses, log = self.read([reply])
                self.assertIsInstance(result, stale_base.GitReadError)
                self.assertEqual((reads, pauses), (1, []))
                self.assertIn("GitHub read of the tip of main failed:", log)

    def test_the_retries_of_a_run_are_capped(self) -> None:
        # Once the run's budget is spent, a server error fails at once, so a
        # failing API cannot push the run past the job's time limit.
        result, reads, pauses, _ = self.read([server_error()] * 3, budget=1)
        self.assertIsInstance(result, stale_base.GitReadError)
        self.assertEqual((reads, pauses), (2, [2]))
        result, reads, pauses, _ = self.read([server_error()], budget=0)
        self.assertEqual((reads, pauses), (1, []))

    def test_the_retry_pauses_fit_the_runs_spare_time(self) -> None:
        # The graph and head read bounds leave about 90s of the 10 minutes.
        self.assertLessEqual(
            stale_base.RETRY_BUDGET * max(stale_base.RETRY_PAUSES_SECONDS), 30
        )


class GraphRevisionTests(unittest.TestCase):
    def run_git(self, outcome):
        """read_graph_revision with git returning outcome's stdout, or
        raising it."""
        effect = (
            {"side_effect": outcome}
            if isinstance(outcome, BaseException)
            else {"return_value": subprocess.CompletedProcess([], 0, stdout=outcome)}
        )
        with (
            mock.patch.object(stale_base.subprocess, "run", **effect) as run,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            return stale_base.read_graph_revision(), run

    def test_the_checkout_commit_is_read_within_a_timeout(self) -> None:
        revision, run = self.run_git(f"{BASE}\n")
        self.assertEqual(revision, BASE)
        self.assertEqual(run.call_args.args[0][-2:], ["rev-parse", "HEAD"])
        self.assertEqual(
            run.call_args.kwargs["timeout"], stale_base.GIT_TIMEOUT_SECONDS
        )
        self.assertTrue(run.call_args.kwargs["check"])

    def test_a_checkout_git_cannot_name_is_none(self) -> None:
        for outcome in (
            FileNotFoundError("git"),
            subprocess.TimeoutExpired("git", stale_base.GIT_TIMEOUT_SECONDS),
            subprocess.CalledProcessError(128, "git", stderr="not a git repository"),
            "",
            "HEAD\n",
        ):
            with self.subTest(outcome=outcome):
                self.assertIsNone(self.run_git(outcome)[0])

    def test_the_graph_is_used_only_from_the_base_up_to_the_target(self) -> None:
        listed = [{"sha": "1" * 40}, {"sha": "2" * 40}]
        for revision, aligned in (
            (BASE, True),
            ("1" * 40, True),
            ("2" * 40, True),
            ("0" * 40, False),
            (None, False),
        ):
            with self.subTest(revision=revision):
                self.assertEqual(
                    stale_base.graph_aligned(revision, BASE, listed), aligned
                )


class MainTests(unittest.TestCase):
    def test_the_checking_status_is_posted_before_the_check(self) -> None:
        head = "h" * 40
        pull = {"head": {"sha": head}, "base": {"ref": "main"}}
        verdict = stale_base.Verdict(stale_base.FRESH)
        order: list[str] = []

        def check_side_effect(*args, **kwargs):
            order.append("check")
            return head, verdict

        with (
            mock.patch.object(stale_base, "read_pull", return_value=(head, pull)),
            mock.patch.object(
                stale_base,
                "publish_checking",
                side_effect=lambda *args: order.append("checking"),
            ),
            mock.patch.object(stale_base, "check", side_effect=check_side_effect),
            mock.patch.object(stale_base, "summary_markdown", return_value=""),
            mock.patch.object(stale_base, "publish_status") as publish_status,
        ):
            code = stale_base.main(["--repo", "o/r", "--pr", str(PR), "--publish"])
        self.assertEqual(code, 0)
        self.assertEqual(order, ["checking", "check"])
        publish_status.assert_called_once()

    def test_an_unexpected_error_posts_stopped_and_reraises(self) -> None:
        head = "h" * 40
        pull = {"head": {"sha": head}, "base": {"ref": "main"}}
        with (
            mock.patch.object(stale_base, "read_pull", return_value=(head, pull)),
            mock.patch.object(
                stale_base,
                "publish_checking",
            ) as publish_checking,
            mock.patch.object(stale_base, "check", side_effect=RuntimeError("boom")),
            mock.patch.object(stale_base, "publish_stopped") as publish_stopped,
            self.assertRaises(RuntimeError),
        ):
            stale_base.main(["--repo", "o/r", "--pr", str(PR), "--publish"])
        publish_checking.assert_called_once_with("o/r", head)
        publish_stopped.assert_called_once_with("o/r", head)

    def test_without_publish_nothing_is_posted(self) -> None:
        head = "h" * 40
        pull = {"head": {"sha": head}, "base": {"ref": "main"}}
        with (
            mock.patch.object(stale_base, "read_pull", return_value=(head, pull)),
            mock.patch.object(stale_base, "publish_checking") as publish_checking,
            mock.patch.object(
                stale_base,
                "check",
                return_value=(head, stale_base.Verdict(stale_base.FRESH)),
            ),
            mock.patch.object(stale_base, "publish_status") as publish_status,
        ):
            code = stale_base.main(["--repo", "o/r", "--pr", str(PR)])
        self.assertEqual(code, 0)
        publish_checking.assert_not_called()
        publish_status.assert_not_called()


if __name__ == "__main__":
    unittest.main()
