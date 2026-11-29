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

    def test_should_skip_dir_matches_weight_dirs_by_whole_name(self):
        # Weight/checkpoint directories are skipped only when the whole name
        # matches; a source tree whose name merely contains "model" must be
        # scanned (#7575).
        for dirname in (
            "model",
            "models",
            "weights",
            "checkpoint",
            "onnx",
            "safetensors",
            "target",
            "site-packages",
        ):
            with self.subTest(dirname=dirname):
                self.assertTrue(SCANNER.should_skip_dir(dirname))
                self.assertTrue(SCANNER.should_skip_dir(dirname.upper()))

    def test_should_skip_dir_does_not_skip_tracked_source_names(self):
        for dirname in (
            "modelservice",
            "model-runtime",
            "modelpricing",
            "model_embeddings",
            "onnxruntime",
            "tiny-model",
            "model-catalog",
            "lora_model",
            "mmbert_32k",
            "pii_model_fine_tuning_lora",
        ):
            with self.subTest(dirname=dirname):
                self.assertFalse(SCANNER.should_skip_dir(dirname))


if __name__ == "__main__":
    unittest.main()
