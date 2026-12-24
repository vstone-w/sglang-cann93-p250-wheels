"""Paired SGLang native streaming benchmark, no extra Python dependencies."""

import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import random
import statistics
import time
import urllib.request as url
from pathlib import Path

now = time.perf_counter
api = "http://127.0.0.1:36010"


def one(case):
    x, want, ix = case
    rng = random.Random(10000000 * x + 10000 * want + ix)
    ids = [rng.randrange(1000, 9000) for _ in range(x)]
    body = json.dumps(
        {
            "input_ids": ids,
            "sampling_params": {
                "temperature": 0,
                "ignore_eos": True,
                "max_new_tokens": want,
            },
            "stream": True,
        },
        separators=(",", ":"),
    ).encode()
    request = url.Request(
        api + "/generate", data=body, headers={"Content-Type": "application/json"}
    )
    client = url.build_opener(url.ProxyHandler({}))
    first = None
    meta = {}
    text = ""
    started = now()
    with client.open(request, timeout=240) as stream:
        for line in stream:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            result = json.loads(payload)
            if result.get("error"):
                raise ValueError("server rejected request")
            meta = result.get("meta_info", {})
            if first is None and meta.get("completion_tokens", 0) > 0:
                first = now()
            text = result.get("text", "")
    end = now()
    if (
        first is None
        or meta.get("completion_tokens") != want
        or meta.get("prompt_tokens") != x
    ):
        raise AssertionError(
            (
                x,
                want,
                meta.get("prompt_tokens"),
                meta.get("completion_tokens"),
                list(meta),
            )
        )
    return {
        "i": ix,
        "prompt": x,
        "out": want,
        "ms": (end - started) * 1000,
        "ttft": (first - started) * 1000,
        "tpot": (end - first) * 1000 / (want - 1) if want > 1 else None,
        "cached": meta.get("cached_tokens"),
        "verifies": meta.get("spec_verify_ct"),
        "accept": meta.get("spec_accept_length"),
        "request_sha256": hashlib.sha256(body).hexdigest(),
        "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }


def run(out, name, batch, n, x, y, repeat):
    cases = [(x, y, repeat * 1000 + i + batch * 100000) for i in range(n)]
    with cf.ThreadPoolExecutor(max_workers=batch) as pool:
        start = now()
        rows = list(pool.map(one, cases))
        duration = now() - start
    median = statistics.median
    data = {
        "name": name,
        "c": batch,
        "n": n,
        "x": x,
        "y": y,
        "rep": repeat,
        "sec": duration,
        "output_tps": y * n / duration,
        "input_tps": x * n / duration,
        "ttft": median(i["ttft"] for i in rows),
        "p95_ttft": sorted(i["ttft"] for i in rows)[math.ceil(0.95 * n) - 1],
        "mean_tpot": statistics.mean(i["tpot"] for i in rows) if y > 1 else None,
        "cached": sum(i["cached"] for i in rows)
        if all(i["cached"] is not None for i in rows)
        else None,
        "verifies": sum(i["verifies"] for i in rows)
        if all(i["verifies"] is not None for i in rows)
        else None,
    }
    (out / f"{name}-{repeat}.json").write_text(
        json.dumps({"data": data, "rows": rows}, indent=2)
    )
    print(
        name,
        repeat,
        "n",
        n,
        "sec",
        round(duration, 3),
        "out/s",
        round(data["output_tps"], 2),
        "ttft",
        round(data["ttft"], 2),
        "cache",
        data["cached"],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "out", type=Path, help="New directory for summary and per-request metrics"
    )
    out = parser.parse_args().out
    out.mkdir(exist_ok=False, parents=True)
    cases = [
        ("single", 1, 4, 256, 64),
        ("decode", 8, 24, 256, 64),
        ("prefill", 8, 24, 1024, 1),
    ]
    for key, c, n, x, y in cases:
        run(out, key, c, 2 * c, x, y, 0)
    for j in range(1, 4):
        for case in cases:
            run(out, *case, j)
    print("BENCH_PASS", flush=True)
