#!/usr/bin/env python3
"""Offline tests of qwen4_kv_kl.py (no model, no GPU): the token stream's windows and copies, and the comparison
against KL computed directly on synthetic teacher-logits files. Run with the release Python (numpy):
splash/splash-qwen4/.venv/bin/python -I scripts/lib/test_qwen4_kv_kl.py"""
from __future__ import annotations

import array
import contextlib
import io
import json
import math
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy  # noqa: E402

import qwen4_kv_kl as kl_tool  # noqa: E402

SYNTHETIC_VOCABULARY = 512


def synthetic_natural_ids(count, seed=7):
    generator = random.Random(seed)
    return [generator.randrange(SYNTHETIC_VOCABULARY) for _ in range(count)]


class TokenStreamTest(unittest.TestCase):
    def setUp(self):
        self.natural_ids = synthetic_natural_ids(40000)
        self.headers = [(index, f"file{index}.py") for index in range(0, 40000, 2500)]
        self.ends = [6000, 12000, 20000]
        self.stream, self.windows = kl_tool.assemble_token_stream(
            self.natural_ids, self.headers, self.ends, rows=64, recall_rows=32, recall_depth=0.10)

    def test_each_window_copies_a_span_already_in_its_context(self):
        for window in self.windows:
            source, start, end = window["source_position"], window["recall_start"], window["end"]
            self.assertEqual(self.stream[start:end + 1], self.stream[source:source + 33])
            self.assertLessEqual(source + 33, start)
            self.assertAlmostEqual(source / start, 0.10, delta=0.01)

    def test_lead_in_is_unique_and_sources_differ(self):
        sources = [window["source_position"] for window in self.windows]
        self.assertEqual(len(set(sources)), len(sources))
        for window in self.windows:
            packed = array.array("I", self.stream[:window["recall_start"]]).tobytes()
            lead_in = self.stream[window["source_position"]:window["source_position"] + kl_tool.RECALL_LEAD_IN_TOKENS]
            self.assertEqual(kl_tool.occurrence_count(packed, lead_in), 1)

    def test_text_before_each_copy_is_the_haystack_in_order(self):
        # The stream holds the natural ids in order apart from the inserted copies.
        natural_cursor, position = 0, 0
        for window in self.windows:
            run = window["recall_start"] - position
            self.assertEqual(self.stream[position:window["recall_start"]],
                             self.natural_ids[natural_cursor:natural_cursor + run])
            natural_cursor += run
            position = window["end"] + 1
        self.assertGreater(len(self.stream), self.ends[-1] + 1)

    def test_repeated_text_is_not_chosen_as_a_source(self):
        natural_ids = synthetic_natural_ids(20000)
        repeated = natural_ids[1000:1100]
        natural_ids[1200:1300] = repeated          # the span at ~10% of the window occurs twice
        _stream, windows = kl_tool.assemble_token_stream(natural_ids, [], [12000], rows=64, recall_rows=32,
                                                         recall_depth=1000 / 11968)
        source = windows[0]["source_position"]
        self.assertNotEqual(source, 1000)          # its lead-in also occurs at 1200
        self.assertEqual(source, 999)              # the nearest start whose lead-in is unique

    def test_rejects_rows_that_are_not_whole_verify_cycles(self):
        with self.assertRaises(SystemExit):
            kl_tool.assemble_token_stream(self.natural_ids, self.headers, [6000], rows=60, recall_rows=32,
                                          recall_depth=0.1)

    def test_segments(self):
        window = {"end": 1000, "rows": 64, "recall_start": 968, "recall_lead_in_tokens": 8}
        self.assertEqual(kl_tool.row_segment(window, 967), "fresh")
        self.assertEqual(kl_tool.row_segment(window, 968), "lead-in")
        self.assertEqual(kl_tool.row_segment(window, 975), "lead-in")
        self.assertEqual(kl_tool.row_segment(window, 976), "recall")
        self.assertEqual(kl_tool.row_segment(window, 1000), "recall")


def direct_kl(reference_row, arm_row):
    reference = reference_row.astype(numpy.float64)
    arm = arm_row.astype(numpy.float64)
    reference_log = reference - numpy.log(numpy.exp(reference - reference.max()).sum()) - reference.max()
    arm_log = arm - numpy.log(numpy.exp(arm - arm.max()).sum()) - arm.max()
    return float((numpy.exp(reference_log) * (reference_log - arm_log)).sum())


class CompareTest(unittest.TestCase):
    def setUp(self):
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.directory = Path(temporary_directory.name)
        generator = numpy.random.default_rng(3)
        self.rows = 16
        self.windows = [{"end": 200, "rows": self.rows, "recall_start": 192, "recall_lead_in_tokens": 2,
                         "source_depth": 0.1},
                        {"end": 400, "rows": self.rows, "recall_start": 392, "recall_lead_in_tokens": 2}]
        token_ids = generator.integers(0, SYNTHETIC_VOCABULARY, size=500).astype("<u4")
        (self.directory / "tokens.u32").write_bytes(token_ids.tobytes())
        self.token_ids = token_ids
        self.logits = {}
        for window in self.windows:
            reference = generator.normal(0, 3, size=(self.rows + 1, SYNTHETIC_VOCABULARY)).astype("<f4")
            small_noise = reference + generator.normal(0, 0.01, size=reference.shape).astype("<f4")
            large_noise = reference + generator.normal(0, 0.05, size=reference.shape).astype("<f4")
            for name, values in (("bf16", reference), ("int8", small_noise), ("turbo", large_noise)):
                values.tofile(self.directory / f"{name}-{window['end']}.f32")
                self.logits[(name, window["end"])] = values
        self.manifest_path = self.directory / "windows.json"
        self.manifest_path.write_text(json.dumps({
            "tokens": str(self.directory / "tokens.u32"), "tokens_sha256": "0" * 64, "token_count": 500,
            "rows": self.rows, "recall_rows": 8, "windows": self.windows}))

    def run_compare(self):
        arguments = kl_tool.parse_arguments([
            "compare", "--manifest", str(self.manifest_path), "--arm", f"bf16={self.directory}/bf16",
            "--arm", f"int8={self.directory}/int8", "--arm", f"turbo={self.directory}/turbo", "--all-pairs",
            "--output-dir", str(self.directory / "out")])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(kl_tool.command_compare(arguments), 0)
        return json.loads((self.directory / "out" / "kl.json").read_text())

    def test_matches_direct_kl_and_nll(self):
        result = self.run_compare()
        records = kl_tool.compare_window(numpy, f"{self.directory}/bf16", f"{self.directory}/turbo",
                                         self.windows[1], self.token_ids)
        for record in records[:5] + records[-3:]:
            reference_row = self.logits[("bf16", 400)][record["row"]]
            arm_row = self.logits[("turbo", 400)][record["row"]]
            self.assertAlmostEqual(record["kl"], direct_kl(reference_row, arm_row), places=9)
            true_id = int(self.token_ids[400 - self.rows + record["row"]])
            reference_log = reference_row.astype(numpy.float64)
            expected_nll = math.log(numpy.exp(reference_log - reference_log.max()).sum()) + reference_log.max() \
                - reference_log[true_id]
            self.assertAlmostEqual(record["reference_nll"], expected_nll, places=6)
        self.assertEqual(set(result["pairs"]), {"bf16 -> int8", "bf16 -> turbo", "int8 -> turbo"})

    def test_ratio_and_segments(self):
        result = self.run_compare()
        pooled_int8 = result["pairs"]["bf16 -> int8"]["pooled"]
        pooled_turbo = result["pairs"]["bf16 -> turbo"]["pooled"]
        self.assertEqual(pooled_int8["all"]["rows"], 2 * (self.rows + 1))
        self.assertEqual(pooled_int8["fresh"]["rows"] + pooled_int8["recall"]["rows"] + 2 * 2,
                         pooled_int8["all"]["rows"])
        ratio = result["ratios"]["turbo / int8"]["all"]
        self.assertAlmostEqual(ratio, pooled_turbo["all"]["kl_mean"] / pooled_int8["all"]["kl_mean"], places=9)
        self.assertGreater(ratio, 10)              # noise 5x larger -> KL ~25x larger
        summary = (self.directory / "out" / "kl-summary.md").read_text()
        self.assertIn("turbo against bf16", summary)
        self.assertIn("| turbo / int8 |", summary)

    def test_identical_arms_give_zero_kl(self):
        records = kl_tool.compare_window(numpy, f"{self.directory}/bf16", f"{self.directory}/bf16",
                                         self.windows[0], self.token_ids)
        self.assertTrue(all(record["kl"] < 1e-12 and record["top1_agrees"] for record in records))

    def test_nll_difference_has_a_paired_standard_error_and_a_verdict(self):
        result = self.run_compare()
        pooled = result["pairs"]["bf16 -> turbo"]["pooled"]["all"]
        self.assertGreater(pooled["nll_delta_standard_error"], 0)
        summary = (self.directory / "out" / "kl-summary.md").read_text()
        self.assertEqual(summary.count("**Verdict:**"), 3)               # one per pair
        self.assertIn(f"{pooled['nll_delta']:+.4f} ± {2 * pooled['nll_delta_standard_error']:.4f}", summary)

    def test_standard_error_of_known_differences(self):
        # Differences 0.1, 0.3, 0.5, 0.7: mean 0.4, sample variance 0.0667, SE sqrt(0.0667 / 4) = 0.1291.
        records = [{"kl": 0.0, "top1_agrees": True, "reference_nll": 1.0, "arm_nll": 1.0 + difference,
                    "reference_top1_true": True, "arm_top1_true": True} for difference in (0.1, 0.3, 0.5, 0.7)]
        summary = kl_tool.aggregate(records)
        self.assertAlmostEqual(summary["nll_delta"], 0.4, places=12)
        self.assertAlmostEqual(summary["nll_delta_standard_error"], math.sqrt((0.2 / 3) / 4), places=12)

    def test_rejects_a_mismatched_vocabulary(self):
        numpy.zeros((self.rows + 1, SYNTHETIC_VOCABULARY // 2), dtype="<f4").tofile(self.directory / "short-200.f32")
        with self.assertRaises(SystemExit):
            kl_tool.compare_window(numpy, f"{self.directory}/bf16", f"{self.directory}/short", self.windows[0],
                                   self.token_ids)


class ModelRootTest(unittest.TestCase):
    """find_model_root picks a quant's prepared model, the newest within a store, the first store first. Until
    2026-12-08 it took the first Qwen4 entry, so the GSQ-RCO preparation (sorting first) would have replaced
    Unsloth's."""

    def setUp(self):
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        root = Path(temporary_directory.name)
        self.source_store, self.release_store = root / "source", root / "release"
        original_stores = kl_tool.MODEL_STORES
        kl_tool.MODEL_STORES = (self.source_store, self.release_store)
        self.addCleanup(setattr, kl_tool, "MODEL_STORES", original_stores)

    def prepare(self, store, name, target, modified, family=kl_tool.MODEL_FAMILY):
        directory = store / ".resolved" / name
        (directory / "tokenizer").mkdir(parents=True)
        (directory / "tokenizer" / "tokenizer.json").write_text("{}")
        model_json = directory / "model.json"
        model_json.write_text(json.dumps({"family": family, "files": {f"target/{target}": {}, "config.json": {}}}))
        os.utime(model_json, (modified, modified))
        return directory

    def test_selects_by_quant_newest_and_store_order(self):
        gsq = self.prepare(self.source_store, "0aaa", "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", 300)
        old_unsloth = self.prepare(self.source_store, "1bbb", "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", 100)
        new_unsloth = self.prepare(self.source_store, "2ccc", "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", 200)
        self.prepare(self.release_store, "3ddd", "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", 900)
        self.prepare(self.source_store, "4eee", "Qwen3.8-27B-UD-IQ3_XXS.gguf", 999, family="Qwen3.8-27B")
        self.assertEqual(kl_tool.find_model_root(), gsq)                     # the default quant since 2026-12-08
        self.assertEqual(kl_tool.find_model_root("UD-IQ3_XXS"), new_unsloth)
        self.assertEqual(kl_tool.find_model_root("GSQ-RCO-IQ3_XXS"), gsq)
        self.assertNotEqual(kl_tool.find_model_root("UD-IQ3_XXS"), old_unsloth)

    def test_quant_name_must_match_whole(self):
        self.prepare(self.source_store, "0aaa", "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", 100)
        with self.assertRaises(SystemExit):
            kl_tool.find_model_root("IQ3_XXS")                               # a suffix of both names, neither's

    def test_falls_back_to_the_release_store(self):
        release = self.prepare(self.release_store, "0aaa", "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", 100)
        self.assertEqual(kl_tool.find_model_root("UD-IQ3_XXS"), release)


if __name__ == "__main__":
    unittest.main(verbosity=1)
