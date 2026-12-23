#!/usr/bin/env python3

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

SCANNER_PATH = Path(__file__).with_name("ast_security_scanner.py")
SPEC = importlib.util.spec_from_file_location("ast_security_scanner", SCANNER_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Unable to load scanner from {SCANNER_PATH}")
SCANNER = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = SCANNER
SPEC.loader.exec_module(SCANNER)


class ASTSecurityScannerTests(unittest.TestCase):
    def test_project_allowlist_is_loaded_from_security_tool_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            allowlist_path = (
                Path(temp_dir) / "tools" / "security" / "ast-scan-allowlist.txt"
            )
            allowlist_path.parent.mkdir(parents=True)
            allowlist_path.write_text("custom.example\n", encoding="utf-8")

            SCANNER._load_url_allowlist(Path(temp_dir))

        self.assertIn("custom.example", SCANNER._url_allowlist)

    def test_own_source_detection_handles_mirrored_checkout(self):
        self.assertTrue(SCANNER._is_own_source(str(SCANNER_PATH)))
        self.assertTrue(
            SCANNER._is_own_source(
                "/tmp/pr-code/tools/security/ast_security_scanner.py"
            )
        )
        self.assertTrue(
            SCANNER._is_own_source("/tmp/pr-code/tools/security/scan_malicious_code.py")
        )
        self.assertFalse(SCANNER._is_own_source("/tmp/pr-code/src/application.py"))

    def test_metadata_service_patterns_keep_detection_values(self):
        self.assertEqual(SCANNER.METADATA_SERVICE_IP, "169.254.169.254")
        self.assertEqual(
            SCANNER.METADATA_SERVICE_HOST,
            "metadata.google.internal",
        )
        self.assertIn(
            SCANNER.METADATA_SERVICE_IP,
            SCANNER.HIGH_RISK_CREDENTIAL_STRINGS,
        )
        self.assertIn(
            SCANNER.METADATA_SERVICE_HOST,
            SCANNER.HIGH_RISK_CREDENTIAL_STRINGS,
        )

    def test_download_and_execute_is_still_high_severity(self):
        source = b"""
def install_payload(url):
    payload = requests.get(url)
    os.system(payload.text)
"""
        result = SCANNER.ScanResult()

        SCANNER.scan_file_ast("src/install_payload.py", source, result)

        findings = [
            finding
            for finding in result.findings
            if finding.category == "AST_DOWNLOAD_EXECUTE"
        ]
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].severity, SCANNER.Severity.HIGH)

    def test_download_without_execution_is_not_flagged_as_dropper(self):
        source = b"""
def fetch_payload(url):
    return requests.get(url)
"""
        result = SCANNER.ScanResult()

        SCANNER.scan_file_ast("src/fetch_payload.py", source, result)

        self.assertNotIn(
            "AST_DOWNLOAD_EXECUTE",
            {finding.category for finding in result.findings},
        )


# Source directories whose names contain a weight/build word (#7575).
SOURCE_DIR_NAMES = (
    "modelservice",
    "model-runtime",
    "model_classifier",
    "targets",
    "onnx_binding",
    "lora_routing",
    "mmbert_32k",
    "pii_model_fine_tuning_lora",
)
WEIGHT_AND_BUILD_DIR_NAMES = (
    "model",
    "models",
    "Models",
    "weights",
    "checkpoint",
    "onnx",
    "safetensors",
    "target",
    "site-packages",
    "node_modules",
    ".venv-onnx",
)
# Split so that the regex scanner does not flag this test file itself.
OBFUSCATED_EXEC = b"import base64\nexec" + b'(base64.b64decode("cHJpbnQoMSk="))\n'


def _load_regex_scanner():
    path = Path(__file__).with_name("scan_malicious_code.py")
    spec = importlib.util.spec_from_file_location("scan_malicious_code", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load scanner from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


REGEX_SCANNER = _load_regex_scanner()


def _write_payloads(root: Path, dir_names) -> None:
    for name in dir_names:
        target = root / "pkg" / name / "x.py"
        target.parent.mkdir(parents=True)
        target.write_bytes(OBFUSCATED_EXEC)


def _flagged_dirs(findings) -> set[str]:
    return {Path(finding.file).parent.name for finding in findings}


class SkipDirTests(unittest.TestCase):
    def test_source_dirs_with_weight_words_are_scanned(self):
        for scanner in (SCANNER, REGEX_SCANNER):
            for name in SOURCE_DIR_NAMES:
                with self.subTest(scanner=scanner.__name__, dirname=name):
                    self.assertFalse(scanner.should_skip_dir(name))

    def test_weight_and_build_dirs_are_skipped(self):
        for scanner in (SCANNER, REGEX_SCANNER):
            for name in WEIGHT_AND_BUILD_DIR_NAMES:
                with self.subTest(scanner=scanner.__name__, dirname=name):
                    self.assertTrue(scanner.should_skip_dir(name))

    def test_ast_scan_reports_payload_under_source_dir_with_weight_word(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _write_payloads(root, ("routing", "modelservice", "models"))
            result = SCANNER.ScanResult()

            SCANNER.scan_directory(root, result)

        flagged = _flagged_dirs(
            f for f in result.findings if f.category == "AST_OBFUSCATED_EXEC"
        )
        self.assertEqual(flagged, {"routing", "modelservice"})

    def test_regex_scan_reports_payload_under_source_dir_with_weight_word(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _write_payloads(root, ("routing", "modelservice", "models"))
            result = REGEX_SCANNER.ScanResult()

            REGEX_SCANNER.scan_source_patterns(
                root, result, *REGEX_SCANNER.load_signatures()
            )

        flagged = _flagged_dirs(
            f for f in result.findings if f.category == "OBFUSCATION"
        )
        self.assertEqual(flagged, {"routing", "modelservice"})


if __name__ == "__main__":
    unittest.main()
