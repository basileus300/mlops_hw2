"""Нагрузочный тест /infer без внешних зависимостей. Печатает отчет в Markdown.

    python scripts/load_test.py --url http://localhost:8080 --duration 15 --concurrency 1 4 16 64
"""

import argparse
import asyncio
import json
import os
import platform
import random
import statistics
import time
from datetime import datetime, timezone
from urllib.parse import urlparse


def build_request(host: str, path: str) -> bytes:
    data = [round(random.random(), 4) for _ in range(784)]
    tensor = {"name": "Input3", "shape": [1, 1, 28, 28], "datatype": "FP32", "data": data}
    body = json.dumps({"inputs": [tensor]}).encode()
    head = (
        f"POST {path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n\r\n"
    )
    return head.encode() + body


async def worker(host, port, requests, stop_at, latencies, errors):
    reader = writer = None
    while time.perf_counter() < stop_at:
        start = time.perf_counter()
        try:
            if writer is None:
                reader, writer = await asyncio.open_connection(host, port)
            writer.write(random.choice(requests))
            head = (await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 30)).lower()
            length = int(head.split(b"content-length:")[1].split(b"\r\n")[0])
            await asyncio.wait_for(reader.readexactly(length), 30)
            if head.split(b" ", 2)[1] != b"200":
                raise RuntimeError(head.split(b"\r\n")[0].decode())
            latencies.append((time.perf_counter() - start) * 1000)
        except Exception as exc:
            errors.append(repr(exc))
            if writer is not None:
                writer.close()
            writer = None
    if writer is not None:
        writer.close()


async def run(host, port, requests, concurrency, duration):
    latencies, errors = [], []
    start = time.perf_counter()
    await asyncio.gather(
        *(worker(host, port, requests, start + duration, latencies, errors)
          for _ in range(concurrency))
    )
    return latencies, errors, time.perf_counter() - start


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8080")
    parser.add_argument("--model", default="mnist-12")
    parser.add_argument("--duration", type=float, default=15)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16, 64])
    parser.add_argument("--note", default="")
    args = parser.parse_args()
    url = urlparse(args.url)
    port = url.port or 80
    path = f"/v2/models/{args.model}/infer"
    requests = [build_request(url.netloc, path) for _ in range(50)]

    await run(url.hostname, port, requests, 4, 2)  # прогрев
    print("# Отчет о нагрузочном тестировании\n")
    print(f"- Дата: {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC")
    print(f"- Машина: {platform.system()} {platform.machine()}, CPU: {os.cpu_count()}")
    print(f"- Запрос: `POST {path}`, 784 числа FP32, тело ~{len(requests[0]) / 1024:.1f} КиБ")
    print(f"- Длительность ступени: {args.duration:g} с, соединения keep-alive")
    print("- Генератор нагрузки работает на той же машине и делит CPU с сервером")
    if args.note:
        print(f"- {args.note}")
    print("\n| Клиентов | Запросов | RPS | p50, мс | p95, мс | p99, мс | max, мс | Ошибок |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    failed = []
    for concurrency in args.concurrency:
        lat, err, elapsed = await run(url.hostname, port, requests, concurrency, args.duration)
        failed += err
        if len(lat) < 2:
            print(f"| {concurrency} | {len(lat)} | - | - | - | - | - | {len(err)} |")
            continue
        q = statistics.quantiles(lat, n=100)
        print(f"| {concurrency} | {len(lat)} | {len(lat) / elapsed:.0f} | {q[49]:.1f} | "
              f"{q[94]:.1f} | {q[98]:.1f} | {max(lat):.1f} | {len(err)} |", flush=True)
    if failed:
        print(f"\nПример ошибки: `{failed[0]}`")
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
