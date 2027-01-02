#!/usr/bin/env python3
"""Compare generated prefill, TTFT, and decode throughput between Splash builds.

Run as ``python3 -m dev.benchmarks.prefill_compare`` with a prepared model
assembly and two checkouts. The baseline is normally the 1.9.3 checkout; the
candidate defaults to this checkout. Each checkout needs its backend benchmark,
production metallib, and host-step metallib already built.

The script runs baseline, candidate, candidate, baseline in ABBA order. Cold
prefill tok/s is prompt tokens divided by TTFT. TTFT, prefill GPU/wall time, and
per-width decode GPU/wall throughput are compared with the project's ABBA rule.
The JSON report contains every round and each comparison.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

from dev.benchmarks import abba, chat_prompts

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK = Path("build/engine-tests/backend-benchmark")
METALLIB = Path("build/splash.metallib")
HOST_STEP = Path("build/host-step.metallib")
ROUNDS = ("baseline", "candidate", "candidate", "baseline")
SCENARIO_NAMES = {"decode", "partial", "short", "context"}


class CompareError(RuntimeError):
    pass


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--baseline", required=True, type=Path, help="1.9.3 or other baseline checkout"
    )
    parser.add_argument(
        "--candidate",
        type=Path,
        default=ROOT,
        help="candidate checkout (default: this one)",
    )
    parser.add_argument(
        "--model-root", required=True, type=Path, help="prepared Splash model assembly"
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=3,
        help="samples per scenario and round (default: 3)",
    )
    parser.add_argument(
        "--output-dir", type=Path, help="directory for round JSON, logs, and the report"
    )
    parser.add_argument(
        "--scenarios",
        default="decode,partial,short",
        help="comma-separated scenarios: decode, partial, short, context (default: decode,partial,short)",
    )
    parser.add_argument(
        "--ane-ffn-share",
        type=float,
        help="ANE share for every round; default: calibrate candidate",
    )
    parser.add_argument(
        "--ane-ffn-minimum-rows", type=int, help="minimum rows for a given ANE share"
    )
    parser.add_argument(
        "--max-context",
        type=int,
        help="limit the benchmark context in tokens; default: the model's memory plan",
    )
    parser.add_argument(
        "--expect-output-change",
        action="store_true",
        help="allow different output tokens and report them instead of failing parity",
    )
    args = parser.parse_args(argv)
    if args.samples < 1:
        parser.error("--samples must be positive")
    args.scenarios = tuple(name for name in args.scenarios.split(",") if name)
    if not args.scenarios or any(name not in SCENARIO_NAMES for name in args.scenarios):
        parser.error("--scenarios takes only decode, partial, short, and/or context")
    if len(set(args.scenarios)) != len(args.scenarios):
        parser.error("--scenarios names a scenario twice")
    if args.ane_ffn_share is not None and not 0 <= args.ane_ffn_share <= 1:
        parser.error("--ane-ffn-share must be in [0, 1]")
    if args.ane_ffn_minimum_rows is not None and args.ane_ffn_minimum_rows < 0:
        parser.error("--ane-ffn-minimum-rows must be nonnegative")
    if args.max_context is not None and args.max_context <= 0:
        parser.error("--max-context must be positive")
    if not (args.model_root / "model.json").is_file():
        parser.error(
            f"missing prepared model assembly: {args.model_root / 'model.json'}"
        )
    for tree in (args.baseline, args.candidate):
        for relative in (BENCHMARK, METALLIB, HOST_STEP):
            if not (tree / relative).is_file():
                parser.error(f"missing {tree / relative}; build it first")
    if args.output_dir is None:
        args.output_dir = (
            ROOT / "build/release" / f"prefill-compare-{args.model_root.name}"
        )
    return args


def prompt_options(model_root: Path, output_dir: Path) -> list[str]:
    prompts = chat_prompts.model_prompts(model_root)
    if prompts == chat_prompts.builtin():
        return []
    path = output_dir / "prompts.txt"
    chat_prompts.write(prompts, path)
    return ["--prompts", str(path)]


def share_options(args) -> list[str]:
    if args.ane_ffn_share is None:
        return []
    options = ["--ane-ffn-share", repr(args.ane_ffn_share)]
    if args.ane_ffn_share and args.ane_ffn_minimum_rows is not None:
        options += ["--ane-ffn-minimum-rows", str(args.ane_ffn_minimum_rows)]
    return options


def run_round(
    tree: Path,
    model_root: Path,
    stem: Path,
    scenarios,
    samples: int,
    prompt_args,
    share_args,
    runtime_args,
) -> dict:
    command = [
        str(tree / BENCHMARK),
        str(tree / METALLIB),
        str(model_root),
        "--samples",
        str(samples),
        "--scenario",
        ",".join(scenarios),
        "--progress",
        str(stem.with_suffix(".progress.jsonl")),
        *share_args,
        *runtime_args,
        *prompt_args,
    ]
    with stem.with_suffix(".log").open("w") as log:
        finished = subprocess.run(
            command, stdout=subprocess.PIPE, stderr=log, text=True
        )
    stem.with_suffix(".json").write_text(finished.stdout)
    try:
        document = json.loads(finished.stdout)
    except json.JSONDecodeError as error:
        raise CompareError(
            f"benchmark exited {finished.returncode} without JSON: {stem.with_suffix('.log')}"
        ) from error
    if not isinstance(document, dict) or not isinstance(
        document.get("performance_failures"), list
    ):
        raise CompareError(
            f"benchmark returned incomplete JSON: {stem.with_suffix('.json')}"
        )
    passed = not document["performance_failures"]
    if document.get("performance_pass") is not passed or finished.returncode != (
        0 if passed else 1
    ):
        raise CompareError(
            f"benchmark status disagrees with its document: {stem.with_suffix('.json')}"
        )
    if not passed:
        raise CompareError(
            f"benchmark performance failures: {document['performance_failures']} ({stem.with_suffix('.log')})"
        )
    return document


def calibrate_share(args, prompt_args: list[str], runtime_args: list[str]) -> list[str]:
    if args.ane_ffn_share is not None:
        return share_options(args)
    stem = args.output_dir / "split-candidate-short"
    document = run_round(
        args.candidate,
        args.model_root,
        stem,
        ("short",),
        1,
        prompt_args,
        [],
        runtime_args,
    )
    args.ane_ffn_share = float(document.get("ane_ffn_share", 0.0))
    args.ane_ffn_minimum_rows = (
        int(document.get("ane_ffn_minimum_rows", 0)) if args.ane_ffn_share else None
    )
    return share_options(args)


def validate_samples(measurements: list[dict], samples: int, key: str) -> None:
    measurements.sort(key=lambda measurement: measurement["sample"])
    ids = [measurement["sample"] for measurement in measurements]
    if ids != list(range(samples)):
        raise CompareError(f"{key}: expected samples 0..{samples - 1}, got {ids}")


def cold_measurements(
    document: dict, scenarios: tuple[str, ...], samples: int
) -> dict[str, list[dict]]:
    selected = {}
    for measurement in document["measurements"]:
        scenario = measurement["scenario"]
        if scenario == "partial_4k_cold" and "partial" in scenarios:
            key = scenario
        elif scenario == "short" and "short" in scenarios:
            key = f"short_{measurement['prompt_tokens']}_rows"
        elif scenario == "cold" and "context" in scenarios:
            key = f"context_{measurement['prompt_tokens']}_rows"
        else:
            continue
        if measurement.get("matched_tokens", 0) != 0:
            continue
        if measurement["prompt_tokens"] <= 0 or measurement["ttft_ms"] <= 0:
            raise CompareError(f"invalid cold measurement: {measurement}")
        selected.setdefault(key, []).append(measurement)
    for key, measurements in selected.items():
        validate_samples(measurements, samples, key)
    for scenario in scenarios:
        if scenario == "partial" and "partial_4k_cold" not in selected:
            raise CompareError("no partial_4k_cold measurements")
        if scenario == "short" and not any(
            key.startswith("short_") for key in selected
        ):
            raise CompareError("no short cold measurements")
        if scenario == "context" and not any(
            key.startswith("context_") for key in selected
        ):
            raise CompareError("no context cold measurements")
    return selected


def ttft_measurements(
    document: dict, scenarios: tuple[str, ...], samples: int
) -> dict[str, list[dict]]:
    selected = {}
    for measurement in document["measurements"]:
        scenario = measurement["scenario"]
        if scenario in ("partial_4k_cold", "partial_4k_hit") and "partial" in scenarios:
            key = scenario
        elif scenario == "short" and "short" in scenarios:
            if measurement.get("matched_tokens", 0) != 0:
                continue
            key = f"short_{measurement['prompt_tokens']}_rows"
        elif scenario == "cold" and "context" in scenarios:
            if measurement.get("matched_tokens", 0) != 0:
                continue
            key = f"context_{measurement['prompt_tokens']}_rows"
        else:
            continue
        if measurement["ttft_ms"] <= 0:
            raise CompareError(f"invalid TTFT measurement: {measurement}")
        selected.setdefault(key, []).append(measurement)
    for key, measurements in selected.items():
        validate_samples(measurements, samples, key)
    return selected


def decode_samples(document: dict, samples: int) -> dict[int, list[dict]]:
    selected = {}
    for sample in document.get("decode_throughput", {}).get("samples", []):
        width = sample["width"]
        if (
            sample["decode_batches"] <= 0
            or sample["decode_output_tokens"] <= 0
            or sample["decode_gpu_ms"] <= 0
            or sample["decode_wall_ms"] <= 0
        ):
            raise CompareError(f"invalid decode sample: {sample}")
        selected.setdefault(width, []).append(sample)
    if not selected:
        raise CompareError("no decode throughput samples")
    for width, measurements in selected.items():
        validate_samples(measurements, samples, f"B{width}")
    return selected


def metric_record(comparison: dict) -> dict:
    return {
        "baseline": comparison["baseline"],
        "candidate": comparison["candidate"],
        "change_percent": -100 * comparison["regression"],
        "noise_percent": 100 * comparison["noise"],
        "bound_percent": 100 * comparison["bound"],
        "verdict": comparison["verdict"],
        "rounds": comparison["rounds"],
    }


def add_failure(report: dict, key: str, comparison: dict) -> None:
    if comparison["verdict"] != abba.PASS:
        report["failures"].append(f"{key}: {abba.describe(comparison)}")


def compare_documents(round_documents: list[dict], args) -> dict:
    selected = [
        cold_measurements(document, args.scenarios, args.samples)
        for document in round_documents
    ]
    keys = (
        set.intersection(*(set(document) for document in selected))
        if selected
        else set()
    )
    if not keys and "decode" not in args.scenarios:
        raise CompareError(
            "no cold prefill measurements matched the requested scenarios"
        )
    report = {"scenarios": {}, "ttft": {}, "decode": {}, "failures": []}
    for key in sorted(keys):
        per_round = [document[key] for document in selected]
        sample_ids = [measurement["sample"] for measurement in per_round[0]]
        if any(
            [measurement["sample"] for measurement in measurements] != sample_ids
            for measurements in per_round[1:]
        ):
            raise CompareError(f"{key}: sample IDs differ between rounds")
        milliseconds_per_token = [
            [
                measurement["ttft_ms"] / measurement["prompt_tokens"]
                for measurement in measurements
            ]
            for measurements in per_round
        ]
        comparison = abba.compare(milliseconds_per_token)
        record = metric_record(comparison)
        record.update(
            {
                "baseline_prefill_tps": 1000 / comparison["baseline"],
                "candidate_prefill_tps": 1000 / comparison["candidate"],
                "rounds_prefill_tps": [
                    [1000 / value for value in round_values]
                    for round_values in milliseconds_per_token
                ],
            }
        )
        output_match = True
        for index in range(args.samples):
            outputs = [
                json.dumps(measurements[index]["output_tokens"], sort_keys=True)
                for measurements in per_round
            ]
            if len(set(outputs)) != 1:
                output_match = False
                if not args.expect_output_change:
                    report["failures"].append(
                        f"{key} sample {index}: output tokens differ between rounds"
                    )
        record["output_match"] = output_match
        report["scenarios"][key] = record
        add_failure(report, key, comparison)

    ttft_selected = [
        ttft_measurements(document, args.scenarios, args.samples)
        for document in round_documents
    ]
    ttft_keys = (
        set.intersection(*(set(document) for document in ttft_selected))
        if ttft_selected
        else set()
    )
    for key in sorted(ttft_keys):
        per_round = [document[key] for document in ttft_selected]
        values = [
            [measurement["ttft_ms"] for measurement in measurements]
            for measurements in per_round
        ]
        comparison = abba.compare(values)
        record = metric_record(comparison)
        record["rounds_ttft_ms"] = comparison["rounds"]
        report["ttft"][key] = record
        add_failure(report, f"TTFT {key}", comparison)

    if "decode" in args.scenarios:
        decoded = [
            decode_samples(document, args.samples) for document in round_documents
        ]
        widths = set.intersection(*(set(document) for document in decoded))
        for width in sorted(widths):
            per_round = [document[width] for document in decoded]
            gpu_values = [
                [
                    sample["decode_gpu_ms"] / sample["decode_batches"]
                    for sample in measurements
                ]
                for measurements in per_round
            ]
            wall_values = [
                [
                    sample["decode_wall_ms"] / sample["decode_output_tokens"]
                    for sample in measurements
                ]
                for measurements in per_round
            ]
            gpu_comparison = abba.compare(gpu_values)
            wall_comparison = abba.compare(wall_values)
            output_match = True
            for index in range(args.samples):
                identities = [
                    (
                        measurements[index]["output_token_hash"],
                        measurements[index]["accepted_draft_tokens"],
                        measurements[index]["drafted_tokens"],
                    )
                    for measurements in per_round
                ]
                if len(set(identities)) != 1:
                    output_match = False
                    if not args.expect_output_change:
                        report["failures"].append(
                            f"B{width} sample {index}: decode output or draft counts differ"
                        )
            baseline_rounds = [decoded[0][width], decoded[3][width]]
            candidate_rounds = [decoded[1][width], decoded[2][width]]

            def acceptance(rounds):
                accepted = sum(
                    sample["accepted_draft_tokens"]
                    for measurements in rounds
                    for sample in measurements
                )
                drafted = sum(
                    sample["drafted_tokens"]
                    for measurements in rounds
                    for sample in measurements
                )
                if not drafted:
                    raise CompareError(f"B{width}: no drafted tokens")
                return accepted / drafted

            baseline_acceptance = acceptance(baseline_rounds)
            candidate_acceptance = acceptance(candidate_rounds)
            if (
                not args.expect_output_change
                and candidate_acceptance < baseline_acceptance - 0.02
            ):
                report["failures"].append(
                    f"B{width}: draft acceptance fell from {baseline_acceptance:.4f} "
                    f"to {candidate_acceptance:.4f}"
                )
            all_samples = [
                sample for measurements in per_round for sample in measurements
            ]
            report["decode"][str(width)] = {
                "gpu_ms_per_step": metric_record(gpu_comparison),
                "wall_ms_per_token": metric_record(wall_comparison),
                "mean_gpu_tps": statistics.mean(
                    sample["decode_output_tokens"] * 1000 / sample["decode_gpu_ms"]
                    for sample in all_samples
                ),
                "mean_wall_tps": statistics.mean(
                    sample["decode_output_tokens"] * 1000 / sample["decode_wall_ms"]
                    for sample in all_samples
                ),
                "rounds_gpu_tps": [
                    [
                        sample["decode_output_tokens"] * 1000 / sample["decode_gpu_ms"]
                        for sample in measurements
                    ]
                    for measurements in per_round
                ],
                "rounds_wall_tps": [
                    [
                        sample["decode_output_tokens"] * 1000 / sample["decode_wall_ms"]
                        for sample in measurements
                    ]
                    for measurements in per_round
                ],
                "output_match": output_match,
                "acceptance": {
                    "baseline": baseline_acceptance,
                    "candidate": candidate_acceptance,
                },
            }
            add_failure(report, f"B{width} GPU ms/step", gpu_comparison)
            add_failure(report, f"B{width} wall ms/token", wall_comparison)
    report["pass"] = not report["failures"]
    return report


def check_identities(round_documents: list[dict]) -> None:
    identities = {}
    for index, document in enumerate(round_documents):
        version = ROUNDS[index]
        identity = document.get("identity", {})
        current = (document["build_id"], identity.get("loaded_model_layout_sha256"))
        if version in identities and identities[version] != current:
            raise CompareError(
                f"{version} build or loaded layout changed between rounds"
            )
        identities.setdefault(version, current)
        if index:
            for key in ("model_root", "device"):
                if identity.get(key) != round_documents[0].get("identity", {}).get(key):
                    raise CompareError(f"rounds used different {key}")
    if identities["baseline"][0] == identities["candidate"][0]:
        raise CompareError("baseline and candidate have the same build_id")


def main(argv=None) -> int:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prompt_args = prompt_options(args.model_root, args.output_dir)
    runtime_args = (
        ["--max-context", str(args.max_context)] if args.max_context is not None else []
    )
    share_args = calibrate_share(args, prompt_args, runtime_args)
    round_documents = []
    for index, version in enumerate(ROUNDS):
        tree = args.baseline if version == "baseline" else args.candidate
        stem = args.output_dir / f"round-{index + 1}-{version}-prefill"
        round_documents.append(
            run_round(
                tree,
                args.model_root,
                stem,
                args.scenarios,
                args.samples,
                prompt_args,
                share_args,
                runtime_args,
            )
        )
    check_identities(round_documents)
    report = compare_documents(round_documents, args)
    report.update(
        {
            "schema_version": 2,
            "baseline": str(args.baseline.resolve()),
            "candidate": str(args.candidate.resolve()),
            "model_root": str(args.model_root.resolve()),
            "samples": args.samples,
            "scenarios": list(args.scenarios),
            "ane_ffn_share": args.ane_ffn_share,
            "ane_ffn_minimum_rows": args.ane_ffn_minimum_rows,
            "max_context": args.max_context,
        }
    )
    output = args.output_dir / "prefill-compare.json"
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(output)
    for name, result in report["scenarios"].items():
        print(
            f"{name}: baseline {result['baseline_prefill_tps']:.2f} tok/s, "
            f"candidate {result['candidate_prefill_tps']:.2f} tok/s, "
            f"change {result['change_percent']:+.2f}% ({result['verdict']}; "
            f"noise {result['noise_percent']:.2f}%)"
        )
    for name, result in report["ttft"].items():
        print(
            f"TTFT {name}: baseline {result['baseline']:.2f} ms, "
            f"candidate {result['candidate']:.2f} ms, "
            f"change {result['change_percent']:+.2f}% ({result['verdict']})"
        )
    for width, result in report["decode"].items():
        gpu = result["gpu_ms_per_step"]
        wall = result["wall_ms_per_token"]
        print(
            f"B{width} decode: GPU {gpu['baseline']:.2f} -> {gpu['candidate']:.2f} ms/step "
            f"({gpu['change_percent']:+.2f}%), wall {wall['baseline']:.2f} -> "
            f"{wall['candidate']:.2f} ms/token ({wall['change_percent']:+.2f}%), "
            f"mean {result['mean_gpu_tps']:.2f} GPU tok/s, "
            f"{result['mean_wall_tps']:.2f} wall tok/s"
        )
    for failure in report["failures"]:
        print(f"FAIL: {failure}", file=sys.stderr)
    print(f"wrote {output}")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
