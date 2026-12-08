"""Exercise evidence and deletion guards through the operator CLI."""

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, call, patch

from mistral_validation import operator, runbook


ROOT = Path(__file__).resolve().parents[1]


class RunbookTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.state = self.root / "state.json"
        self.objects = {"pvc/mistral-weights": {
            "kind": "PersistentVolumeClaim", "metadata": {
                "name": "mistral-weights", "namespace": "runbook", "uid": "original"}}}
        self.state.write_text(json.dumps(self.objects))
        self.env = {**os.environ, "FAKE_OC_SCENARIO": "cleanup", "FAKE_OC_STATE": str(self.state)}
        self.env.pop("RHOAI_TOKEN", None)

    def invoke(self, command, *options, token=None):
        env = dict(self.env)
        if token:
            env["RHOAI_TOKEN"] = token
        return subprocess.run([
            sys.executable, "-m", "mistral_validation", command, "--namespace", "runbook",
            "--oc", str(ROOT / "tests/fake_oc.py"), "--report-dir", str(self.root), *options],
            env=env, capture_output=True, text=True)

    def test_missing_token_saves_incomplete_bundle_without_changing_cluster(self):
        result = self.invoke("verify-run")
        self.assertNotEqual(result.returncode, 0)
        report = json.loads(next(self.root.glob("run-*/verification.json")).read_text())
        self.assertEqual(report["result"], "incomplete")
        self.assertEqual(report["human_review"]["conclusion"], "pending")
        self.assertTrue(all(item["result"] == "not_run" for item in report["checks"].values()))
        self.assertEqual(json.loads(self.state.read_text()), self.objects)
        self.assertTrue(next(self.root.glob("run-*/summary.md")).exists())

    def test_existing_claim_refused_and_token_never_persisted(self):
        self.check_existing_resource_refused("PersistentVolumeClaim", "mistral-weights")

    def test_existing_service_refused_when_claim_is_absent(self):
        name = "mistral-large-instruct-2411"
        self.objects = {f"inferenceservice/{name}": {
            "kind": "InferenceService", "metadata": {"name": name, "namespace": "runbook"}}}
        self.state.write_text(json.dumps(self.objects))
        self.check_existing_resource_refused("InferenceService", name)

    def check_existing_resource_refused(self, kind, name):
        token = "private-token-never-save"
        result = self.invoke("verify-run", token=token)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(json.loads(self.state.read_text()), self.objects)
        report_path = next(self.root.glob("run-*/verification.json"))
        raw = report_path.read_text()
        report = json.loads(raw)
        summary = report_path.with_name("summary.md").read_text()
        self.assertTrue(all(item["result"] == "not_run" for item in report["checks"].values()))
        self.assertIn(f"{kind} {name} already exists in namespace runbook", report["failure"])
        self.assertIn("fresh dedicated namespace", report["failure"])
        self.assertIn(report["failure"], summary)
        self.assertIn(report["failure"], result.stdout)
        self.assertNotIn("follow the runbook", result.stdout + result.stderr)
        self.assertNotIn(token, raw + summary + result.stdout + result.stderr)

    def test_make_verify_run_accepts_oc_login_before_checking_claim(self):
        result = subprocess.run(
            ["make", "-s", "verify-run", f"PYTHON={sys.executable}", "NAMESPACE=runbook",
             f"OC={ROOT / 'tests/fake_oc.py'}", f"REPORT_DIR={self.root}", "ROUTE_URL="],
            cwd=ROOT, env={**self.env, "FAKE_OC_TOKEN": "private-login-token"},
            capture_output=True, text=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        report = next(self.root.glob("run-*/verification.json")).read_text()
        self.assertIn("fresh dedicated namespace", report)
        self.assertNotIn("private-login-token", report + result.stdout + result.stderr)
        self.assertEqual(json.loads(self.state.read_text()), self.objects)

    def test_external_route_stages_read_current_login(self):
        code, report, _, checks = self.simulate_external_route_stages("context-login")
        self.assertEqual(code, 0)
        self.assertEqual(report["result"], "automated_checks_passed_human_review_pending")
        self.assertEqual([check.call_args.args[3] for check in checks],
                         ["validate-login", "concurrency-login", "context-login"])

    def test_lost_login_is_recorded_in_the_failed_stage(self):
        code, report, summary, checks = self.simulate_external_route_stages(operator.OcError())
        self.assertEqual(code, 1)
        self.assertEqual(report["checks"]["concurrency-check"]["result"], "passed")
        failed = report["checks"]["context-check"]
        self.assertEqual(failed["result"], "failed")
        self.assertIn("authentication", failed["failure"])
        self.assertIn("run oc login", failed["failure"])
        self.assertIn(failed["failure"], summary)
        checks[-1].assert_not_called()

    def simulate_external_route_stages(self, context_login):
        logins = ["startup-login", "validate-login", "concurrency-login", context_login]
        oc = Mock()
        oc.run.side_effect = logins
        oc.get.side_effect = [operator.OcError(not_found=True), operator.OcError(not_found=True),
                              {"items": [{"status": {"initContainerStatuses": [{"state": {"running": {}}}]}}]}]
        process = Mock()
        process.poll.side_effect = [None, 0]
        snapshot = {"ocp_version": "fake-ocp", "rhoai_version": "fake-rhoai", "actual_gpu_count": 4,
                    "gpu_devices": [{"type": "fake-gpu"}], "configuration_sha256": "fake-config",
                    "inferenceservice_uid": "fake-service", "pvc_uid": "fake-claim", "runtime_image_id": "fake-runtime"}

        def run_stage(argv, *, stdout, **kwargs):
            command = argv[3]
            if command == "prepare":
                root = Path(argv[argv.index("--report-dir") + 1])
                (root / "preparation-test.json").write_text(json.dumps({
                    "timestamp_utc": "test", "verified_files": 1, "peak_pvc_used_kib": 1, "source_images": []}))
            if command not in ("validate", "concurrency-check", "context-check"):
                return subprocess.CompletedProcess(argv, 0)
            with patch.object(sys, "argv", argv[2:]), redirect_stdout(io.StringIO()) as output:
                code = operator.main()
            return subprocess.CompletedProcess(argv, code, stdout=output.getvalue() if stdout == subprocess.PIPE else None)

        argv = ["mistral-validate", "verify-run", "--namespace", "runbook", "--report-dir", str(self.root), "--use-oc-token"]
        with (patch.dict(os.environ, {"RHOAI_TOKEN": ""}),
              patch.object(sys, "argv", argv),
              patch.object(operator, "Oc", return_value=oc),
              patch.object(operator, "validate_route", return_value=0) as validate,
              patch.object(operator, "check_concurrency", return_value=0) as concurrency,
              patch.object(operator, "check_context", return_value=0) as context,
              patch.object(runbook, "snapshot", return_value=snapshot),
              patch.object(runbook.subprocess, "Popen", return_value=process),
              patch.object(runbook.subprocess, "run", side_effect=run_stage),
              redirect_stdout(io.StringIO()) as output):
            code = operator.main()
        self.assertEqual(oc.run.call_args_list, [call("whoami", "--show-token")] * 4)
        report_path = next(self.root.glob("run-*/verification.json"))
        raw = report_path.read_text()
        summary = report_path.with_name("summary.md").read_text()
        for login in logins:
            if isinstance(login, str):
                self.assertNotIn(login, raw + summary + output.getvalue())
        return code, json.loads(raw), summary, (validate, concurrency, context)

    def test_purge_refuses_replacement_claim(self):
        report = self.root / "verification.json"
        report.write_text(json.dumps({"namespace": "runbook", "requested_configuration": {
            "pvc": {"name": "mistral-weights"}}, "tested_configuration": {"pvc_uid": "older-claim"}}))
        result = self.invoke("purge-run", "--run-report", str(report))
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(json.loads(self.state.read_text()), self.objects)

    def test_purge_refuses_replacement_service_when_claim_is_absent(self):
        objects = {"inferenceservice/mistral-large-instruct-2411": {
            "kind": "InferenceService", "metadata": {
                "name": "mistral-large-instruct-2411", "namespace": "runbook", "uid": "new-service"}}}
        self.state.write_text(json.dumps(objects))
        report = self.root / "verification.json"
        report.write_text(json.dumps({"namespace": "runbook", "requested_configuration": {
            "pvc": {"name": "mistral-weights"}}, "tested_configuration": {
                "pvc_uid": "old-claim", "inferenceservice_uid": "old-service"}}))
        result = self.invoke("purge-run", "--run-report", str(report))
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(json.loads(self.state.read_text()), objects)

    def test_cleanup_retry_checks_saved_volume_after_claim_is_gone(self):
        self.check_cleanup_retry(saved_volume=True)

    def test_successful_cleanup_preserves_failed_verification(self):
        self.check_cleanup_retry(saved_volume=False)

    def check_cleanup_retry(self, saved_volume):
        self.state.write_text("{}")
        report = self.root / "verification.json"
        report.write_text(json.dumps({"namespace": "runbook", "requested_configuration": {
            "pvc": {"name": "mistral-weights"}}, "result": "incomplete",
            "started_utc": "2026-11-18T00:00:00+00:00", "human_review": {"conclusion": "pending"},
            "checks": {"validate": {"result": "failed"}}}))
        if saved_volume:
            evidence = json.loads(report.read_text())
            evidence.update(backing_volume={"name": "old-pv", "uid": "old-pv-uid"}, storage_reclaim_policy="Delete")
            report.write_text(json.dumps(evidence))
        result = self.invoke("purge-run", "--run-report", str(report))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        evidence = json.loads(report.read_text())
        if saved_volume:
            self.assertTrue(evidence["backing_volume_removed"])
        self.assertEqual(evidence["result"], "incomplete")
        self.assertEqual(evidence["checks"]["validate"]["result"], "failed")
        self.assertEqual(evidence["checks"]["purge_repeat"]["result"], "passed")

    def test_purge_refuses_wrong_namespace(self):
        report = self.root / "verification.json"
        report.write_text(json.dumps({"namespace": "other", "requested_configuration": {
            "pvc": {"name": "mistral-weights"}}}))
        result = self.invoke("purge-run", "--run-report", str(report))
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(json.loads(self.state.read_text()), self.objects)


if __name__ == "__main__":
    unittest.main()
