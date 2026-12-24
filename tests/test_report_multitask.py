"""Regression tests for the physical-results audit and public chart."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

from tools.report_multitask import CSV, METADATA, SVG, COLUMNS, load_measurements, render_svg, summarize


class TestMultitaskReport(unittest.TestCase):
    def setUp(self):
        with CSV.open(newline="", encoding="utf-8") as source:
            self.raw = list(csv.DictReader(source))
        self.meta = json.loads(METADATA.read_text(encoding="utf-8"))
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.csv = Path(self.directory.name) / "results.csv"
        self.metadata = Path(self.directory.name) / "metadata.json"

    def load(self):
        with self.csv.open("w", newline="", encoding="utf-8") as dest:
            writer = csv.DictWriter(dest, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(self.raw)
        self.metadata.write_text(json.dumps(self.meta), encoding="utf-8")
        return load_measurements(self.csv, self.metadata)

    def test_published_results_match_chart(self):
        report = summarize(self.load())
        self.assertEqual((report["profiles"], report["exact"], report["samples"]), (27, 3744, 3744))
        self.assertEqual(report["seeds"], [11, 22, 33])
        self.assertAlmostEqual(report["datasets"]["har"]["pair_vs"]["espnn32"]["model_data_reduction_pct"]["mean"], 67.9187, places=4)
        self.assertAlmostEqual(report["datasets"]["har"]["pair_vs"]["espnnnear"]["full_host_accuracy_change_pp"]["mean"], 9.87445, places=4)
        self.assertLess(report["datasets"]["digits"]["pair_vs"]["espnn32"]["latency_change_pct"]["mean"], 0)
        self.assertGreater(report["datasets"]["fashion"]["pair_vs"]["espnn32"]["latency_change_pct"]["mean"], 0)
        svg = render_svg(report)
        self.assertEqual(svg, SVG.read_text(encoding="utf-8"))
        self.assertIn("3,744/3,744", "".join(ElementTree.fromstring(svg).itertext()))

    def test_reject_duplicate_and_missing(self):
        duplicate = self.raw[0].copy()
        self.raw.append(duplicate)
        with self.assertRaisesRegex(ValueError, "duplicate CSV model"):
            self.load()
        self.raw.pop()
        self.raw.pop()
        with self.assertRaisesRegex(ValueError, "complete numbered model grid"):
            self.load()

    def test_reject_inexact(self):
        self.raw[0]["exact"] = str(int(self.raw[0]["samples"]) - 1)
        with self.assertRaisesRegex(ValueError, "failed exact parity"):
            self.load()

    def test_reject_metadata_disagreement(self):
        self.meta["models"][0]["params"] += 1
        with self.assertRaisesRegex(ValueError, "parameter count mismatch"):
            self.load()

    def test_reject_subset_accuracy_disagreement(self):
        self.meta["models"][0]["subset_accuracy_pct"] += 1
        with self.assertRaisesRegex(ValueError, "subset accuracy mismatch"):
            self.load()

    def test_reject_invalid_timing(self):
        self.raw[0]["max_ns"] = "1"
        with self.assertRaisesRegex(ValueError, "invalid timing order"):
            self.load()


if __name__ == "__main__":
    unittest.main()
