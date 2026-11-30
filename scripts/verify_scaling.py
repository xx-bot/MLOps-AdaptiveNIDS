"""Verify healthy replicas, real predictions, and request distribution via the gateway."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import subprocess
import time
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True, cwd=ROOT).strip()


def running_replicas(expected):
    ids = docker("compose", "ps", "-q", "api-service").splitlines()
    if len(ids) != expected:
        raise RuntimeError(f"Expected {expected} model replicas, found {len(ids)}")
    containers = json.loads(docker("inspect", *ids))
    for container in containers:
        if container["State"].get("Health", {}).get("Status") != "healthy":
            raise RuntimeError(f"Replica is not healthy: {container['Name']}")
    return containers


def post(url, payload):
    started = time.perf_counter()
    request = Request(url, data=payload, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=30) as response:
        return (json.load(response), response.headers.get("X-NIDS-Upstream"),
                (time.perf_counter() - started) * 1000)


def verify(replicas, endpoint, payload, requests=120, concurrency=6):
    containers = running_replicas(replicas)
    images = {container["Image"] for container in containers}
    if len(images) != 1:
        raise RuntimeError("Replicas do not use the same model image")
    addresses = {}
    direct = {}
    expected = None
    probe = ("import json,sys; from urllib.request import Request,urlopen; "
             "r=Request('http://127.0.0.1:8080/invocations',data=sys.stdin.buffer.read(),"
             "headers={'Content-Type':'application/json'}); print(urlopen(r,timeout=30).read().decode())")
    for container in containers:
        name = container["Name"].lstrip("/")
        for network in container["NetworkSettings"]["Networks"].values():
            addresses[network["IPAddress"] + ":8080"] = name
        result = subprocess.run(["docker", "exec", "-i", container["Id"], "python", "-c", probe],
                                input=payload, capture_output=True, check=True)
        predictions = json.loads(result.stdout)["predictions"]
        if expected is None:
            expected = predictions
        if predictions != expected:
            raise RuntimeError(f"Direct predictions differ for {name}")
        direct[name] = predictions

    # Wait for Docker DNS to update after a scaling operation. These are readiness
    # probes; failed measured requests below are never retried or hidden.
    deadline = time.monotonic() + 30
    seen = set()
    while time.monotonic() < deadline and len(seen) < replicas:
        try:
            result, upstream, _ = post(endpoint, payload)
            if result.get("predictions") == expected and upstream in addresses:
                seen.add(upstream)
        except OSError:
            pass
        if len(seen) < replicas:
            time.sleep(.2)
    if len(seen) != replicas:
        raise RuntimeError("Gateway did not discover every current model replica")

    def request(_):
        result, upstream, latency = post(endpoint, payload)
        if result.get("predictions") != expected or upstream not in addresses:
            raise RuntimeError("Gateway returned unexpected predictions or upstream")
        return upstream, latency

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(request, range(requests)))
    duration = time.perf_counter() - started
    counts = Counter(addresses[upstream] for upstream, _ in results)
    if len(counts) != replicas:
        raise RuntimeError("Measured traffic did not reach every replica")
    latencies = sorted(latency for _, latency in results)
    report = {"passed": True, "replicas": replicas, "requests": requests,
              "concurrency": concurrency, "successful_requests": len(results),
              "failed_requests": 0, "elapsed_seconds": round(duration, 4),
              "requests_per_second": round(requests / duration, 2),
              "p95_latency_ms": round(latencies[math.ceil(.95 * len(latencies)) - 1], 2),
              "endpoint": endpoint, "image_id": next(iter(images)),
              "direct_predictions": direct, "requests_by_replica": dict(sorted(counts.items()))}
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicas", type=int, default=3)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/invocations")
    parser.add_argument("--input", type=Path, default=ROOT / "examples/inference-request.json")
    parser.add_argument("--requests", type=int, default=120)
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/lk11/scaling.json")
    args = parser.parse_args()
    if min(args.replicas, args.requests, args.concurrency) < 1:
        parser.error("Replicas, requests, and concurrency must be positive")
    report = verify(args.replicas, args.endpoint, args.input.read_bytes(), args.requests, args.concurrency)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
