import unittest
from types import SimpleNamespace

from dev.benchmarks import prefill_compare as prefill


def measurement(
    scenario, sample, prompt_tokens, milliseconds_per_token, output=None, matched=0
):
    return {
        "scenario": scenario,
        "sample": sample,
        "prompt_tokens": prompt_tokens,
        "matched_tokens": matched,
        "ttft_ms": prompt_tokens * milliseconds_per_token,
        "wall_ms": prompt_tokens * milliseconds_per_token + 1,
        "prefill_gpu_ms": prompt_tokens * milliseconds_per_token,
        "output_tokens": [7] if output is None else output,
    }


def decode_sample(gpu_ms, wall_ms):
    return {
        "width": 1,
        "sample": 0,
        "decode_batches": 2,
        "decode_output_tokens": 100,
        "decode_gpu_ms": gpu_ms,
        "decode_wall_ms": wall_ms,
        "output_token_hash": "hash",
        "accepted_draft_tokens": 40,
        "drafted_tokens": 64,
    }


def with_decode(document, gpu_ms, wall_ms):
    document["decode_throughput"] = {"samples": [decode_sample(gpu_ms, wall_ms)]}
    return document


def document(build, layout, milliseconds_per_token, output=None):
    return {
        "build_id": build,
        "identity": {
            "model_root": "/models/test",
            "device": "Test GPU",
            "loaded_model_layout_sha256": layout,
        },
        "ane_ffn_share": 0.0,
        "ane_ffn_minimum_rows": 0,
        "measurements": [
            measurement("partial_4k_cold", 0, 14096, milliseconds_per_token, output),
            measurement("short", 0, 512, milliseconds_per_token, output),
            measurement("short", 0, 512, milliseconds_per_token, output, matched=512),
        ],
        "performance_pass": True,
        "performance_failures": [],
    }


def arguments(expect_output_change=False):
    return SimpleNamespace(
        scenarios=("partial", "short"),
        samples=1,
        expect_output_change=expect_output_change,
    )


def decode_arguments(expect_output_change=False):
    return SimpleNamespace(
        scenarios=("decode", "partial", "short"),
        samples=1,
        expect_output_change=expect_output_change,
    )


class PrefillCompareTests(unittest.TestCase):
    def test_abba_prefill_rates_and_parity(self):
        rounds = [
            document("baseline", "layout-a", 10),
            document("candidate", "layout-b", 5),
            document("candidate", "layout-b", 5),
            document("baseline", "layout-a", 10),
        ]
        prefill.check_identities(rounds)
        report = prefill.compare_documents(rounds, arguments())
        self.assertTrue(report["pass"])
        for result in report["scenarios"].values():
            self.assertAlmostEqual(result["baseline_prefill_tps"], 100)
            self.assertAlmostEqual(result["candidate_prefill_tps"], 200)
            self.assertAlmostEqual(result["change_percent"], 50)
            self.assertTrue(result["output_match"])

    def test_output_change_is_reported_or_allowed(self):
        rounds = [
            document("baseline", "layout-a", 10),
            document("candidate", "layout-b", 5, output=[8]),
            document("candidate", "layout-b", 5),
            document("baseline", "layout-a", 10),
        ]
        report = prefill.compare_documents(rounds, arguments())
        self.assertFalse(report["pass"])
        self.assertTrue(report["failures"])
        allowed = prefill.compare_documents(
            rounds, arguments(expect_output_change=True)
        )
        self.assertTrue(allowed["pass"])
        self.assertFalse(allowed["scenarios"]["partial_4k_cold"]["output_match"])

    def test_cache_hits_are_not_counted_as_cold_prefill(self):
        doc = document("build", "layout", 10)
        selected = prefill.cold_measurements(doc, ("partial", "short"), 1)
        self.assertEqual(set(selected), {"partial_4k_cold", "short_512_rows"})
        self.assertEqual(len(selected["short_512_rows"]), 1)

    def test_same_build_is_rejected(self):
        rounds = [
            document("same", "layout-a", 10),
            document("same", "layout-b", 5),
            document("same", "layout-b", 5),
            document("same", "layout-a", 10),
        ]
        with self.assertRaises(prefill.CompareError):
            prefill.check_identities(rounds)

    def test_missing_sample_is_rejected(self):
        doc = document("build", "layout", 10)
        doc["measurements"] = doc["measurements"][:1]
        with self.assertRaises(prefill.CompareError):
            prefill.cold_measurements(doc, ("partial", "short"), 1)

    def test_decode_throughput_and_ttft(self):
        rounds = [
            with_decode(document("baseline", "layout-a", 10), 100, 200),
            with_decode(document("candidate", "layout-b", 5), 50, 100),
            with_decode(document("candidate", "layout-b", 5), 50, 100),
            with_decode(document("baseline", "layout-a", 10), 100, 200),
        ]
        prefill.check_identities(rounds)
        report = prefill.compare_documents(rounds, decode_arguments())
        self.assertTrue(report["pass"])
        decode = report["decode"]["1"]
        self.assertAlmostEqual(decode["gpu_ms_per_step"]["baseline"], 50)
        self.assertAlmostEqual(decode["gpu_ms_per_step"]["candidate"], 25)
        self.assertAlmostEqual(decode["gpu_ms_per_step"]["change_percent"], 50)
        self.assertAlmostEqual(decode["wall_ms_per_token"]["baseline"], 2)
        self.assertAlmostEqual(decode["wall_ms_per_token"]["candidate"], 1)
        self.assertAlmostEqual(decode["mean_gpu_tps"], 1500)
        self.assertAlmostEqual(decode["mean_wall_tps"], 750)
        self.assertAlmostEqual(decode["acceptance"]["baseline"], 0.625)
        self.assertAlmostEqual(decode["acceptance"]["candidate"], 0.625)
        self.assertTrue(decode["output_match"])
        ttft = report["ttft"]["partial_4k_cold"]
        self.assertAlmostEqual(ttft["baseline"], 140960)
        self.assertAlmostEqual(ttft["candidate"], 70480)
        self.assertAlmostEqual(ttft["change_percent"], 50)

    def test_decode_only(self):
        rounds = [
            with_decode(document("baseline", "layout-a", 10), 100, 200),
            with_decode(document("candidate", "layout-b", 5), 50, 100),
            with_decode(document("candidate", "layout-b", 5), 50, 100),
            with_decode(document("baseline", "layout-a", 10), 100, 200),
        ]
        args = SimpleNamespace(
            scenarios=("decode",), samples=1, expect_output_change=False
        )
        report = prefill.compare_documents(rounds, args)
        self.assertTrue(report["pass"])
        self.assertIn("1", report["decode"])
        self.assertEqual(report["scenarios"], {})

    def test_decode_output_change_is_reported_or_allowed(self):
        rounds = [
            with_decode(document("baseline", "layout-a", 10), 100, 200),
            with_decode(document("candidate", "layout-b", 5), 50, 100),
            with_decode(document("candidate", "layout-b", 5), 50, 100),
            with_decode(document("baseline", "layout-a", 10), 100, 200),
        ]
        rounds[1]["decode_throughput"]["samples"][0]["output_token_hash"] = "changed"
        report = prefill.compare_documents(rounds, decode_arguments())
        self.assertFalse(report["pass"])
        allowed = prefill.compare_documents(
            rounds, decode_arguments(expect_output_change=True)
        )
        self.assertTrue(allowed["pass"])
        self.assertFalse(allowed["decode"]["1"]["output_match"])


if __name__ == "__main__":
    unittest.main()
