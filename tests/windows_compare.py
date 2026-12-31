#!/usr/bin/env python3
"""Compare two Gufo module stores on the same Windows host and WAV clip."""

import argparse
import json
import math
from pathlib import Path
import re
import socket
import statistics

from windows_validation import process_sample, request, server


def median_p95(samples):
    p95 = sorted(samples)[math.ceil(len(samples) * 0.95) - 1]
    return {"p50": statistics.median(samples), "p95": p95}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("gufo", "model", "baseline", "candidate", "audio", "output"):
        parser.add_argument("--" + path, type=Path, required=True)
    parser.add_argument("--packed", type=Path, help="Reuse an existing valid packed file")
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--language", default="de")
    parser.add_argument("--threads", type=int, nargs="+", default=(1, 2, 4))
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--requests", type=int, default=8)
    args = parser.parse_args()
    if args.blocks < 1 or args.requests < 1 or min(args.threads) < 1:
        parser.error("threads, blocks and requests must be positive")
    if len(set(args.threads)) != len(args.threads):
        parser.error("--threads must list distinct thread counts")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.packed is not None and not args.packed.is_file():
        parser.error("--packed must name an existing packed file")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    args.url = f"http://127.0.0.1:{args.port}"
    audio = args.audio.read_bytes()
    modes = {"baseline": args.baseline, "candidate": args.candidate}
    runs = []
    reference = None

    for block in range(args.blocks):
        threads = args.threads if block % 2 == 0 else args.threads[::-1]
        for count in threads:
            index = args.threads.index(count)
            order = tuple(modes) if (block + index) % 2 == 0 else tuple(reversed(modes))
            for mode in order:
                args.store = modes[mode]
                label = f"{block + 1}-{count}-{mode}"
                with socket.socket() as probe:
                    probe.settimeout(1)
                    if probe.connect_ex(("127.0.0.1", args.port)) == 0:
                        raise RuntimeError(f"benchmark port {args.port} is already in use")
                with server(args, label, count, args.packed) as (pid, ready):
                    for _ in range(3):
                        text, _ = request(args, audio, args.language)
                        if reference is None:
                            reference = text
                        assert text == reference, (label, text, reference)
                    before = process_sample(pid)
                    elapsed = []
                    for _ in range(args.requests):
                        text, seconds = request(args, audio, args.language)
                        assert text == reference, (label, text, reference)
                        elapsed.append(seconds)
                    after = process_sample(pid)
                log = (args.output / f"{label}.log").read_text(encoding="utf-8")
                timings = re.findall(
                    r"feature_ms=([\d.]+) encoder_ms=([\d.]+) decoder_ms=([\d.]+)",
                    log,
                )
                assert len(timings) == len(elapsed) + 3, (label, len(timings))
                runs.append(dict(
                    mode=mode, threads=count, block=block + 1, ready_seconds=ready,
                    elapsed=elapsed, before=before, after=after,
                    stages_ms=[list(map(float, item)) for item in timings[3:]],
                ))
                print(label, median_p95(elapsed), flush=True)
                (args.output / "comparison.json").write_text(
                    json.dumps({"transcript": reference, "runs": runs}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

    for count in args.threads:
        for mode in modes:
            selected = [r for r in runs if r["mode"] == mode and r["threads"] == count]
            row = median_p95([t for run in selected for t in run["elapsed"]])
            stages = [item for run in selected for item in run["stages_ms"]]
            print(f"{count} {mode}: {row}, encoder_ms={statistics.median(s[1] for s in stages):.1f}, "
                  f"decoder_ms={statistics.median(s[2] for s in stages):.1f}")


if __name__ == "__main__":
    main()
