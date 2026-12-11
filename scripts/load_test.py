"""Measure response time and error rate of a running API.

Usage:
  python scripts/load_test.py --url http://localhost:8080 --requests 200 --concurrency 5
  python scripts/load_test.py --url https://pm-api-xxxx.a.run.app --requests 500

Sends realistic inputs (sampled around the AI4I ranges) plus a few deliberately invalid
ones, then prints latency percentiles and the error rate. Invalid inputs are expected to
return 422 and are not counted as errors.
"""

from __future__ import annotations

import argparse
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import httpx


def sample(rng: random.Random) -> dict:
    air = rng.gauss(300, 2)
    return {
        "type": rng.choice(["L", "L", "L", "M", "M", "H"]),
        "air_temp_k": round(air, 1),
        "process_temp_k": round(air + 10 + rng.gauss(0, 1), 1),
        "rotational_speed_rpm": round(min(max(rng.gauss(1540, 180), 1170), 2880)),
        "torque_nm": round(min(max(rng.gauss(40, 10), 4), 76), 1),
        "tool_wear_min": rng.randint(0, 250),
    }


def one(client: httpx.Client, url: str, body: dict) -> tuple[int, float]:
    start = time.perf_counter()
    try:
        status = client.post(f"{url}/predict", json=body).status_code
    except httpx.HTTPError:
        status = 0
    return status, (time.perf_counter() - start) * 1000


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--requests", type=int, default=200)
    ap.add_argument("--concurrency", type=int, default=5)
    ap.add_argument("--invalid-share", type=float, default=0.05, help="share of deliberately invalid requests")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    bodies = []
    for _ in range(args.requests):
        body = sample(rng)
        if rng.random() < args.invalid_share:
            body["rotational_speed_rpm"] = -1  # must be rejected with 422
        bodies.append(body)

    url = args.url.rstrip("/")
    with httpx.Client(timeout=30) as client:
        one(client, url, bodies[0])  # warm-up (a cold Cloud Run instance is slow once)
        with ThreadPoolExecutor(args.concurrency) as pool:
            results = list(pool.map(lambda b: one(client, url, b), bodies))

    ok = [ms for status, ms in results if status == 200]
    rejected = sum(1 for status, _ in results if status == 422)
    errors = sum(1 for status, _ in results if status not in (200, 422))
    q = statistics.quantiles(ok, n=100) if len(ok) >= 2 else [float("nan")] * 99
    print(f"requests:        {len(results)}")
    print(f"200 OK:          {len(ok)}")
    print(f"422 rejected:    {rejected} (invalid inputs, expected)")
    print(f"errors:          {errors} ({errors / len(results):.2%})")
    print(f"latency p50:     {q[49]:.1f} ms")
    print(f"latency p95:     {q[94]:.1f} ms")
    print(f"latency max:     {max(ok) if ok else float('nan'):.1f} ms")


if __name__ == "__main__":
    main()
