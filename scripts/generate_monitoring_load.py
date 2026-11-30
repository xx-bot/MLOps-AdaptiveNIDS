"""Bounded monitoring demo using reference and historical Attack feature batches."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=int, default=180)
    parser.add_argument("--shift-input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/lk12/workload.json"))
    args = parser.parse_args()
    if args.duration <= 0:
        parser.error("--duration must be positive")
    normal = Path("examples/inference-request.json").read_bytes()
    shifted = args.shift_input.read_bytes()

    def send(payload):
        request = Request("http://127.0.0.1:8000/invocations", data=payload,
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=30) as response:
            result = json.load(response)
            return response.status, response.headers.get("X-NIDS-Upstream"), result["predictions"]

    started = time.monotonic()
    futures = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        while (elapsed := time.monotonic() - started) < args.duration:
            phase = min(2, int(elapsed / (args.duration / 3)))
            rate = (2, 6, 3)[phase]
            payload = shifted if phase == 1 or (phase == 2 and len(futures) % 2) else normal
            futures.append(pool.submit(send, payload))
            time.sleep(1 / rate)
        results = [future.result() for future in futures]
    report = {"duration_seconds": args.duration, "requests": len(results),
              "statuses": dict(Counter(str(r[0]) for r in results)),
              "by_upstream": dict(Counter(r[1] for r in results)),
              "predicted_labels": dict(Counter(str(p) for r in results for p in r[2])),
              "profiles": "exported reference; historical training Attack features, labels not submitted"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
