"""Gateway load test — run against a live server.

Usage:
  python scripts/loadtest.py --url http://localhost:7342 --concurrency 10 --requests 50
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import time

import httpx


async def one_request(client: httpx.AsyncClient, url: str) -> tuple[float, bool]:
    payload = {
        "messages": [{"role": "user", "content": "Say hello in one word."}],
        "task_type": "decompose",
    }
    start = time.perf_counter()
    response = await client.post(f"{url}/gateway/complete", json=payload, timeout=120.0)
    elapsed_ms = (time.perf_counter() - start) * 1000
    ok = response.status_code == 200
    return elapsed_ms, ok


async def run_load_test(url: str, concurrency: int, total_requests: int) -> None:
    sem = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    successes = 0

    async with httpx.AsyncClient() as client:
        async def bounded_request() -> None:
            nonlocal successes
            async with sem:
                elapsed, ok = await one_request(client, url)
                latencies.append(elapsed)
                if ok:
                    successes += 1

        start = time.perf_counter()
        await asyncio.gather(*[bounded_request() for _ in range(total_requests)])
        duration = time.perf_counter() - start

        metrics_response = await client.get(f"{url}/gateway/metrics")
        metrics = metrics_response.json() if metrics_response.status_code == 200 else {}

    sorted_lat = sorted(latencies)
    p50 = statistics.median(sorted_lat) if sorted_lat else 0
    p95 = sorted_lat[int(len(sorted_lat) * 0.95)] if sorted_lat else 0
    p99 = sorted_lat[int(len(sorted_lat) * 0.99)] if sorted_lat else 0
    throughput = total_requests / duration if duration else 0

    print("\n=== Gateway Load Test ===")
    print(f"Requests:     {total_requests} (concurrency={concurrency})")
    print(f"Success rate: {successes}/{total_requests}")
    print(f"Throughput:   {throughput:.2f} req/s")
    print(f"Latency p50:  {p50:.1f} ms")
    print(f"Latency p95:  {p95:.1f} ms")
    print(f"Latency p99:  {p99:.1f} ms")
    if metrics:
        print(f"Cache hit rate: {metrics.get('cache_hit_rate', 0):.1%}")
        print(f"Failover attempts: {metrics.get('failover_attempts', 0)}")
        print(f"Total cost USD: {metrics.get('total_cost_usd', 0):.6f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gateway load test")
    parser.add_argument("--url", default="http://localhost:7342")
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--requests", type=int, default=20)
    args = parser.parse_args()
    asyncio.run(run_load_test(args.url, args.concurrency, args.requests))


if __name__ == "__main__":
    main()
