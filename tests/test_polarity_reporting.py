"""Zero labels, zero-valued predictions, and reporting from both old and new runs."""

import csv
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from cop_mamba.metrics import eval_regression
from cop_mamba.reporting import polarity_line
from cop_mamba.training.controls import control_config
from scripts.run_mosi_controls import summarize as controls_summary
from scripts.summarize import summarize


class PolarityReportingTests(unittest.TestCase):
    def test_zero_conventions(self):
        # Non0: both zero predictions are negative. Has0: zero is nonnegative.
        scores = eval_regression([0, 0, -1, 1], [-1, 1, 0, 1])
        self.assertEqual(scores["Acc2_non0"], scores["Acc2"])
        self.assertEqual(scores["F1_non0"], scores["F1"])
        self.assertAlmostEqual(scores["Acc2_non0"], 2 / 3)
        self.assertAlmostEqual(scores["F1_non0"], 2 / 3)
        self.assertAlmostEqual(scores["Acc2_has0"], 0.5)
        self.assertAlmostEqual(scores["F1_has0"], 0.5)
        self.assertIn("Acc2 Has0 0.5000", polarity_line(scores))
        self.assertIn("F1 Non0 0.6667", polarity_line(scores))
        all_zero = eval_regression([0, 0], [0, 0])
        self.assertEqual(all_zero["Acc2_has0"], 1)
        self.assertEqual(all_zero["Acc2_non0"], 0)

    def test_old_summary_never_invents_has0(self):
        row = dict(Acc2=.75, F1=.7, Acc7=.4, MAE=.65, Corr=.8)
        results = {str(seed): {"Acc2": {"test": dict(row)}} for seed in (42, 1111, 2024)}
        results["42"]["Acc2"]["test"].update(Acc2_has0=.8, F1_has0=.75)
        output = io.StringIO()
        with redirect_stdout(output):
            summarize(results)
        self.assertIn("Acc2 Non0 (%)|F1 Non0 (%)|Acc2 Has0 (%)|F1 Has0 (%)", output.getvalue())
        self.assertIn("75.00 ± 0.00|70.00 ± 0.00|—|—|40.00 ± 0.00", output.getvalue())

    def test_controls_include_live_history_and_both_e8_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for seed, has0 in zip((42, 1111, 2024), (.6, .7, .8), strict=True):
                run = root / "E8" / f"seed{seed}"
                run.mkdir(parents=True)
                cfg = dict(seed=seed, **control_config("E8", seed))
                (run / "config.json").write_text(json.dumps(cfg))
                test = dict(Acc2=.75, F1=.73, Acc2_has0=has0, F1_has0=.69,
                            Acc7=.42, MAE=.60, Corr=.81)
                epoch = dict(epoch=1, valid=test)
                (run / "history.jsonl").write_text(json.dumps(epoch) + '\n{"epoch":')
                data = dict(arm="E8", seed=seed, epoch=1, test=test,
                            posthoc=dict(metrics=dict(test, MAE=.55)))
                (run / "result.json").write_text(json.dumps(data))
            with redirect_stdout(io.StringIO()):
                controls_summary(root)

            def rows(name):
                with (root / name).open(newline="") as f:
                    return list(csv.DictReader(f))

            self.assertEqual(len(rows("validation_by_epoch.csv")), 3)
            self.assertEqual(len(rows("test_by_seed.csv")), 6)
            raw, adjusted = rows("summary.csv")
            self.assertEqual([raw["arm"], adjusted["arm"]], ["E8_raw", "E8"])
            self.assertNotEqual(raw["MAE"], adjusted["MAE"])
            for row in (raw, adjusted):
                self.assertEqual(float(row["Acc2_non0"]), 75)
                self.assertEqual(row["F1_non0"], row["F1"])
                self.assertAlmostEqual(float(row["Acc2_has0"]), 70)
                self.assertAlmostEqual(float(row["Acc2_has0_sd"]), 10)
                self.assertAlmostEqual(float(row["F1_has0"]), 69)
