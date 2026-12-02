"""Aggregate rank maxima and verify exact CPU-visible gradients and weights."""

import argparse
import json
from pathlib import Path
from statistics import median

parser = argparse.ArgumentParser()
parser.add_argument("label", nargs="+")
args = parser.parse_args()
results = Path(__file__).resolve().parent / "results"
for label in args.label:
    files = sorted(results.glob(f"{label}-rank*.jsonl"))
    assert files, label
    by_rank = {}
    for path in files:
        info, *rows = map(json.loads, path.read_text().splitlines())
        config = info["config"]
        modes, gases, rounds = config["modes"], config["gas"], config["rounds"]
        records = {(r["trial"], r["mode"], r["gas"]): r for r in rows}
        assert len(records) == len(rows) == len(modes) * len(gases) * rounds, path
        by_rank[info["rank"]] = records
    assert set(by_rank) == set(range(info["world"])), (label, by_rank.keys())
    print(f"{label} world={info['world']} chunk={config['chunk']} elements")
    for gas in gases:
        for mode in modes:
            steps, later, first, peaks = [], [], [], []
            for trial in range(rounds):
                ranks = [r[trial, mode, gas] for r in by_rank.values()]
                first.append(max(row["mb"][0]["wall_ms"] for row in ranks))
                if gas > 1:
                    later.append(
                        median(
                            max(row["mb"][mb]["wall_ms"] for row in ranks)
                            for mb in range(1, gas)
                        )
                    )
                if "step_ms" in ranks[0]:
                    steps.append(max(row["step_ms"] for row in ranks))
                peaks.append(max(row["peak"] for row in ranks) / 2**20)
                if config["checks"] and mode != "base":
                    for rank in by_rank.values():
                        base, other = rank[trial, "base", gas], rank[trial, mode, gas]
                        assert (
                            base["weights"] == other["weights"]
                            and base["hooks"] == other["hooks"]
                        )
                        for a, b in zip(base["mb"], other["mb"], strict=True):
                            assert a.get("grads") == b.get("grads") and a.get(
                                "loss"
                            ) == b.get("loss")
                            if config["no_pin"] or config["hook"]:
                                assert b["device_adds"] == 0
                            if b.get("grads") and not (
                                config["no_pin"] or config["hook"]
                            ):
                                assert all(b["pinned"])

            def show(v):
                return f"{median(v):.2f}" if v else "-"

            print(
                f"  GAS{gas} {mode:10s} MB1={show(first)} later={show(later)} "
                f"step={show(steps)} ms peak={show(peaks)} MiB "
                f"calls={[x['device_adds'] for x in ranks[0]['mb']]} "
                f"H2D MiB={[round(x['elements'] * 4 / 2**20, 2) for x in ranks[0]['mb']]}"
            )
    if config["checks"]:
        print("  exact per-rank gradient/weight/hook/loss comparisons PASS")
