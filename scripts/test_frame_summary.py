"""Exercise both frame reports with synthetic logs and no graphics device."""

import json
from pathlib import Path
import runpy
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest


SCRIPTS = Path(__file__).resolve().parent
summarize = runpy.run_path(str(SCRIPTS / "summarize-frame-log.py"))["summarize"]
SHELL = shutil.which("pwsh") or shutil.which("powershell")


def line(second, text):
    return f"2001-01-01T00:00:{second:09.6f}Z  INFO victory_gpu::host: {text}\n"


def frame(second, legacy=False):
    reason = "without a host pipeline" if legacy else "draws or dispatches"
    return line(second, "30.0 fps, 33.3 ms/frame (1.0 preparing: copies 0.0 ms 0.0 MB, "
                "textures 0.0 ms 0.0 MB; 0.0 on the GPU; 0.0 copying back 0.0 MB), "
                f"2000 draws/frame, dropped 0 {reason} (0 being made) and 0 indirect")


def budget(second, window, accepted=30, status=0, failed=0, occluded=None):
    extra = "" if occluded is None else f" occluded={occluded}"
    return line(second, f"present budget: window={window} intervals=30 elapsed_ns=1000000000 "
                "over_60hz=30 over_30hz=0 attempts=31 refused_attempts=1 retried=1 "
                f"accepted={accepted} status={status} failed={failed}{extra}")


class FrameSummaryTests(unittest.TestCase):
    def test_status_between_samples_invalidates_the_window(self):
        lines = [budget(1, 1), frame(1.001), budget(2, 2, 29, 1), budget(3, 3), frame(3)]
        report = summarize(lines)
        self.assertFalse(report["benchmark_valid"])
        self.assertEqual(report["present"]["status"], 1)
        self.assertIsNone(report["present"]["occluded"])
        self.assertEqual(report["samples"], 2)
        self.assertTrue(summarize(lines, start=1)["benchmark_valid"])

    def test_missing_results_gaps_and_final_failures(self):
        for rows, expected in [([], "missing"), ([budget(1, 1), budget(2, 3)], "missing"),
                               ([budget(1, 1, 29, failed=1)], "invalid")]:
            report = summarize([*rows[:1], frame(1, legacy=True), *rows[1:]])
            self.assertEqual(report["present"]["state"], expected)
            self.assertFalse(report["benchmark_valid"])
            self.assertEqual(report["median_fps"], 30)

    @unittest.skipUnless(SHELL, "PowerShell is required for the benchmark script")
    def test_benchmark_rejects_bad_or_missing_results_and_preserves_diagnostics(self):
        def invoke(*args):
            return subprocess.run([SHELL, "-NoProfile", "-NonInteractive", "-File",
                                   str(SCRIPTS / "bench.ps1"), *args], capture_output=True,
                                  text=True, errors="replace", timeout=30)

        with TemporaryDirectory() as folder:
            root = Path(folder)
            summary = root / "summary.json"
            summary.write_text('{"label":"synthetic","switches":{}}', encoding="utf8")
            self.assertNotEqual(invoke("-Compare", folder).returncode, 0)
            for rows, state in [
                ([budget(1, 1, 29, 1, occluded=1), frame(1.001)], "invalid"),
                ([budget(1, 1, 29, failed=1), frame(1.001)], "invalid"),
                ([frame(1, legacy=True)], "missing"),
                ([budget(1, 1), frame(1.001), frame(5)], "missing"),
                ([budget(0, 1, 0, 30), budget(1, 2), frame(1.001, legacy=True)], "ok"),
            ]:
                (root / "victory.log").write_text("".join(rows), encoding="utf8")
                run = invoke("-From", folder, "-Warmup", "0", "-Seconds", "5")
                report = json.loads(summary.read_text(encoding="utf-8-sig"))
                self.assertEqual(run.returncode, 0 if state == "ok" else 1, run.stderr)
                self.assertIn("present", report, run.stderr)
                self.assertEqual(report["present"], summarize(rows)["present"])
                self.assertEqual(report["present"]["state"], state)
                self.assertEqual(report["benchmark_valid"], state == "ok")
                self.assertEqual(report["median"]["fps"], 30)
                comparison = invoke("-Compare", folder)
                self.assertEqual(comparison.returncode == 0, state == "ok", comparison.stderr)


if __name__ == "__main__":
    unittest.main()
