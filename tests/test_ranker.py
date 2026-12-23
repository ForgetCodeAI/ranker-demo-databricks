"""Offline checks for the model and the exact RSI 0.2.11 onboarding flow."""
import contextlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import evaluator
import ranker
from forgetcode_rsi import DatabricksRuntime
from forgetcode_rsi.__main__ import main, _project


ROOT = Path(__file__).resolve().parents[1]


class RankerTest(unittest.TestCase):
    def test_fixed_data_and_baseline(self):
        qid, features, grades = ranker.make_data()
        self.assertEqual(features.shape, (1000, 4))
        np.testing.assert_array_equal(qid, np.repeat(np.arange(100), 10))
        for original, held_out in zip((qid, features, grades), evaluator.make_data()):
            np.testing.assert_array_equal(original, held_out)
        model = ranker.train()
        self.assertEqual(model.get_booster().num_boosted_rounds(), 80)
        metrics = evaluator.evaluate(model)
        self.assertEqual(set(metrics), {"ndcg_at_10"})
        self.assertAlmostEqual(metrics["ndcg_at_10"], 0.9758, delta=0.02)

    def test_configure_and_score_worker_payload(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules):
            root = Path(tmp).resolve() / "ranker-demo-databricks"
            root.mkdir()
            for file in ("ranker.py", "evaluator.py"):
                shutil.copyfile(ROOT / file, root / file)
                sys.modules.pop(file[:-3], None)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            runtime = DatabricksRuntime(profile="test-profile", job_id=987,
                volume="/Volumes/test/rsi/inbox/requests")
            with patch("forgetcode_rsi.app_state._AppClient") as client, contextlib.redirect_stdout(io.StringIO()):
                app = client.return_value
                app.evaluation_config.return_value = runtime
                app.experiment_path.side_effect = lambda name: "/Users/test/" + name
                main(["init", str(root), "--databricks", "--profile", "test-profile"])
                app.evaluation_config.assert_called_once_with("test-profile")

            apply = ["git", "apply", str(ROOT / "reference/xgboost.patch")]
            subprocess.run(apply, cwd=root, check=True)
            config = (root / "rsi.py").read_text()
            # Reapplying must fail without modifying the user's configuration.
            self.assertNotEqual(subprocess.run(apply, cwd=root, capture_output=True).returncode, 0)
            self.assertEqual((root / "rsi.py").read_text(), config)
            reference = (ROOT / "reference/rsi.py").read_text().split("\n\n", 1)[1]
            self.assertEqual(config, reference.replace("'company'", "'test-profile'")
                .replace("job_id=123", "job_id=987").replace("/Users/example/", "/Users/test/")
                .replace("/Volumes/example/rsi/evaluations/inbox", runtime.volume))

            research, settings = _project(root)
            self.assertEqual(research.execution_runtime, runtime)
            self.assertEqual(research.metric, "ndcg_at_10")
            self.assertEqual(research.agent_runtime.agent, "codex")
            self.assertEqual(research.state_backend.profile, "test-profile")
            self.assertEqual(research.tracker.tracking_uri, "databricks://test-profile")
            plan = settings["config"]["plan"]
            self.assertEqual((plan.rounds, plan.branches, plan.max_attempts_per_branch), (1, 1, 1))
            with patch("forgetcode_rsi.research.require_license"):
                task = research.prepare(project=root, output_dir=root / "task", signed=True)

            # Replay the two-file request in a clean interpreter without the checkout.
            payload = json.loads(json.dumps({
                "program": (task.directory / "init_program.py").read_text(),
                "evaluator": (task.directory / "scorer.py").read_text(),
            }))
            with tempfile.TemporaryDirectory() as worker:
                for key, source in payload.items():
                    (Path(worker) / (key + ".py")).write_text(source)
                output = subprocess.check_output([sys.executable, "-B", "-c",
                    "import json, runpy; score = runpy.run_path('evaluator.py')['evaluate']; "
                    "print(json.dumps(score('program.py')))"], cwd=worker, text=True)
            result = json.loads(output)
            self.assertEqual(result["combined_score"], result["ndcg_at_10"])
            self.assertAlmostEqual(result["ndcg_at_10"], 0.9758, delta=0.02)


if __name__ == "__main__":
    unittest.main()
