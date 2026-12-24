#!/usr/bin/env python3
"""Compare measured rounds only. Require the same request hashes in both runs."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path


def read(file):
    return json.loads(file.read_text(encoding="utf8"))


def run(root):
    all_rows = {}
    for name, n, c, x, y in [
        ("single", 4, 1, 256, 64),
        ("decode", 24, 8, 256, 64),
        ("prefill", 24, 8, 1024, 1),
    ]:
        runs = [read(root / f"{name}-{k}.json") for k in range(1, 4)]
        info = [r["data"] for r in runs]
        rows = [row for r in runs for row in r["rows"]]
        assert all(len(r["rows"]) == n and r["data"]["c"] == c for r in runs)
        assert all(a["prompt"] == x and a["out"] == y for a in rows)
        hashes = [a["request_sha256"] for a in rows]
        assert len(set(hashes)) == n * 3
        result = {
            "input_digest": hashlib.sha256("".join(hashes).encode()).hexdigest()[:16],
            "requests": len(rows),
            "cached": [i["cached"] for i in info],
            "verifies": [i["verifies"] for i in info],
        }
        for metric in (
            "input_tps",
            "output_tps",
            "ttft",
            "p95_ttft",
            "mean_tpot",
            "sec",
        ):
            values = [i[metric] for i in info if i[metric] is not None]
            if values:
                result[metric] = {
                    "runs": [round(v, 4) for v in values],
                    "median": round(statistics.median(values), 4),
                }
        all_rows[name] = result
    return all_rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path, nargs="?")
    args = parser.parse_args()
    results = [run(folder) for folder in (args.baseline, args.candidate) if folder]
    for case in results[0]:
        assert all(
            r[case]["input_digest"] == results[0][case]["input_digest"] for r in results
        )
        for r in results:
            d = r[case]
            print(
                case,
                d["requests"],
                d["input_digest"],
                "cached",
                d["cached"],
                "verifies",
                d["verifies"],
            )
            for metric in ("input_tps", "output_tps", "ttft", "mean_tpot", "sec"):
                if metric in d:
                    print(metric, *d[metric]["runs"], "median", d[metric]["median"])
        if len(results) == 2:
            for metric in ("output_tps", "ttft", "mean_tpot"):
                if metric in results[0][case]:
                    print(
                        case,
                        metric,
                        "delta_pct",
                        round(
                            100
                            * (
                                results[1][case][metric]["median"]
                                / results[0][case][metric]["median"]
                                - 1
                            ),
                            2,
                        ),
                    )
