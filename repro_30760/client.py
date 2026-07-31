"""
repro_30760/client.py
=====================

Sends a burst of concurrent requests to the running sglang server in order to
drive the scheduler through many `update_running_batch` ticks (which is where
the issue #30760 all_reduce divergence lives). Requests share a long prompt so
HiCache write-through / ack traffic is exercised.

It reports:
  - how many requests returned 200 (success)
  - whether the server appears DEADLOCKED (all in-flight requests hang past a
    timeout while /health stops responding)

Usage:
    python repro_30760/client.py --port 30000 --n 12 --timeout 120
"""

import argparse
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests


def send_one(port, prompt, idx, results, timeout):
    url = f"http://127.0.0.1:{port}/v1/completions"
    payload = {
        "model": "default",
        "prompt": prompt,
        "max_tokens": 64,
        "temperature": 0.0,
    }
    t0 = time.time()
    try:
        r = requests.post(url, json=payload, timeout=timeout)
        dt = time.time() - t0
        results[idx] = (r.status_code, dt)
    except requests.exceptions.Timeout:
        results[idx] = ("TIMEOUT", time.time() - t0)
    except Exception as e:  # noqa: BLE001
        results[idx] = (f"ERR:{type(e).__name__}", time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=30000)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--timeout", type=int, default=120)
    args = ap.parse_args()

    # A long, shared prompt so HiCache has a meaningful prefix to stage/write.
    # Must be > 256 tokens to trigger prefetch_from_storage (default threshold).
    base_prompt = (
        "Explain the architectural differences between a hierarchical KV cache "
        "and a flat radix cache in a tensor-parallel LLM serving system. "
        * 50
    )

    results = {}
    t_start = time.time()
    with ThreadPoolExecutor(max_workers=args.n) as executor:
        futures = {
            executor.submit(send_one, args.port, f"Unique ID: {i} " + base_prompt, i, results, args.timeout): i
            for i in range(args.n)
        }

    for f in as_completed(futures):
        pass  # results are populated by send_one

    elapsed = time.time() - t_start
    ok = sum(1 for v in results.values() if v[0] == 200)
    dead = sum(1 for v in results.values() if v[0] in ("TIMEOUT",) or "ERR" in str(v[0]))

    print("=" * 60)
    print(f"port={args.port} n={args.n} timeout={args.timeout}s wall={elapsed:.1f}s")
    print(f"results: {results}")
    print(f"OK(200)={ok}  HANG/ERR={dead}")
    if ok == args.n:
        print("VERDICT: ALL REQUESTS SUCCEEDED -> server is ALIVE (not deadlocked)")
    elif dead > 0 and ok < args.n:
        print("VERDICT: REQUESTS HUNG -> server is DEADLOCKED (issue #30760 reproduced)")
    else:
        print("VERDICT: inconclusive (some requests unfinished)")
    print("=" * 60)


if __name__ == "__main__":
    main()
