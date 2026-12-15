"""An installed distribution works without the source checkout on its import path."""

import json
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
import venv

from test_preparation import IMAGES, RUNTIME_IMAGE


ROOT = Path(__file__).resolve().parents[1]


class InstalledCliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.outside = Path(cls.temporary.name)
        environment = cls.outside / "environment"
        venv.create(environment, with_pip=True)
        cls.python = environment / "bin" / "python"
        cls.cli = environment / "bin" / "mistral-validate"
        cls.env = {**os.environ, "WEIGHT_IMAGES": " ".join(IMAGES), "RUNTIME_IMAGE": RUNTIME_IMAGE}
        cls.env.pop("PYTHONPATH", None)
        cls.env.pop("PYTHONHOME", None)
        result = subprocess.run(
            [str(cls.python), "-m", "pip", "install", str(ROOT)],
            cwd=cls.outside, env=cls.env, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)

    def invoke(self, *args):
        return subprocess.run([str(self.cli), *args], cwd=self.outside,
                              env=self.env, capture_output=True, text=True)

    def test_help_and_offline_render_outside_checkout(self):
        result = self.invoke("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("render-deployment", result.stdout)
        image = RUNTIME_IMAGE.replace("model-runtime", "alternate-runtime")
        result = self.invoke("render-deployment", "--namespace", "installed-cli", "--runtime-image", image)
        self.assertEqual(result.returncode, 0, result.stderr)
        resources = json.loads(result.stdout)["items"]
        self.assertTrue(resources)
        self.assertTrue(all(item["metadata"]["namespace"] == "installed-cli"
                            for item in resources))
        self.assertEqual(resources[0]["spec"]["containers"][0]["image"], image)

    def test_installed_yaml_is_authoritative_for_runtime_preview(self):
        result = subprocess.run(
            [str(self.python), "-c",
             "from importlib.resources import files; "
             "print(files('mistral_validation').joinpath('templates/serving-runtime.yaml'))"],
            cwd=self.outside, env=self.env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        template = Path(result.stdout.strip())
        original = template.read_text()
        try:
            template.write_text(original.replace("--max-num-seqs=20", "--max-num-seqs=12"))
            result = self.invoke("render-deployment")
            self.assertEqual(result.returncode, 0, result.stderr)
            container = json.loads(result.stdout)["items"][0]["spec"]["containers"][0]
            self.assertIn("--max-num-seqs=12", container["args"])
            self.assertNotIn("--max-num-seqs=20", container["args"])
        finally:
            template.write_text(original)

    def test_preparation_includes_a_worker_that_verifies_and_publishes(self):
        root = self.outside / "preparation"
        root.mkdir()
        stage = root / ".mistral-2411-staging"
        stage.mkdir()
        content = b"installed worker test data"
        (stage / "model.safetensors").write_bytes(content)
        (root / ".mistral-2411-peak-kib").write_text("1")
        layout = root / "layout.json"
        layout.write_text(json.dumps({
            "model": "mistral-large-instruct-2411", "source_images": IMAGES,
            "assembly": "overlay", "files": [{
                "image": 1, "source": "/weights/model.safetensors", "target": "model.safetensors",
                "size": len(content), "sha256": hashlib.sha256(content).hexdigest()}]}))
        result = self.invoke("render-preparation", "--layout", str(layout))
        self.assertEqual(result.returncode, 0, result.stderr)
        configmap = next(item for item in json.loads(result.stdout)["items"]
                         if item["kind"] == "ConfigMap")
        worker = root / "worker.py"
        worker.write_text(configmap["data"]["prepare_worker.py"])
        result = subprocess.run([str(self.python), str(worker)], cwd=self.outside,
                                env={**self.env, "PREPARATION_ROOT": str(root),
                                     "PREPARATION_LAYOUT": str(layout)},
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual((root / "mistral-large-instruct-2411" / "model.safetensors").read_bytes(),
                         content)

    def test_installed_yaml_controls_discovery_and_preparation_previews(self):
        layout = self.outside / "synthetic-layout.json"
        layout.write_text(json.dumps({
            "model": "mistral-large-instruct-2411", "source_images": IMAGES,
            "assembly": "overlay", "files": [{
                "image": 1, "source": "/synthetic/file", "target": "file",
                "size": 1, "sha256": "a" * 64}]}))
        result = subprocess.run(
            [str(self.python), "-c", "from importlib.resources import files; "
             "print(files('mistral_validation').joinpath('templates'))"],
            cwd=self.outside, env=self.env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        templates = Path(result.stdout.strip())
        for name, command, kind in (
                ("discovery-job", "render-discovery", "Job"),
                ("preparation-pvc", "render-preparation", "PersistentVolumeClaim"),
                ("preparation-configmap", "render-preparation", "ConfigMap"),
                ("preparation-job", "render-preparation", "Job"),
                ("preparation-init-container", "render-preparation", None)):
            with self.subTest(template=name):
                template = templates / f"{name}.yaml"
                original = template.read_text()
                try:
                    template.write_text(original + "\nx-template-evidence: from-installed-yaml\n")
                    result = self.invoke(command, "--layout", str(layout), "--oc", "/missing/oc")
                    self.assertEqual(result.returncode, 0, result.stderr)
                    resources = json.loads(result.stdout)["items"]
                    objects = ([item for item in resources if item["kind"] == kind] if kind else
                               next(item for item in resources if item["kind"] == "Job")["spec"]["template"]["spec"]["initContainers"])
                    self.assertTrue(objects)
                    self.assertTrue(all(item["x-template-evidence"] == "from-installed-yaml" for item in objects))
                    if name == "preparation-job":
                        template.write_text(original.replace(
                            "  template:\n", "  template:\n    metadata:\n      labels:\n"
                            "        custom-label: retained\n      annotations:\n"
                            "        custom-annotation: retained\n"))
                        state = self.outside / "preparation-state.json"
                        result = subprocess.run(
                            [str(self.cli), "prepare", "--layout", str(layout),
                             "--oc", str(ROOT / "tests" / "fake_oc.py"),
                             "--report-dir", str(self.outside / "reports")],
                            cwd=self.outside, env={**self.env,
                                "FAKE_OC_SCENARIO": "preparation_success",
                                "FAKE_OC_WEIGHT_IMAGES": json.dumps(IMAGES),
                                "FAKE_OC_PREPARATION_STATE": str(state),
                                "FAKE_OC_VERIFICATION_LOG": "PREPARATION_COMPLETE verified_files=1 peak_pvc_used_kib=1024"},
                            capture_output=True, text=True)
                        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                        metadata = json.loads(state.read_text())["job"]["spec"]["template"]["metadata"]
                        self.assertEqual(metadata, {"labels": {"custom-label": "retained"},
                            "annotations": {"custom-annotation": "retained",
                                            "mistral-validation/pvc-uid": "uid-mistral-weights"}})
                finally:
                    template.write_text(original)

    def test_runtime_diagnostic_resource_is_usable_without_the_package(self):
        # The cluster receives this module as a standalone stdin program.
        result = subprocess.run(
            [str(self.python), "-c",
             "from importlib.resources import files; "
             "print(files('mistral_validation').joinpath('runtime_check.py').read_text())"],
            cwd=self.outside, env=self.env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        result = subprocess.run([str(self.python), "-I", "-", "[]", "{}"], input=result.stdout,
                                cwd=self.outside, env=self.env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        summary = next(line.removeprefix("RUNTIME_CHECK ") for line in result.stdout.splitlines()
                       if line.startswith("RUNTIME_CHECK "))
        self.assertEqual(json.loads(summary)["exception_type"], "ModuleNotFoundError")
        self.assertEqual(json.loads(summary)["stage"], "imports")


if __name__ == "__main__":
    unittest.main()
