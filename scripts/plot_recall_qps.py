"""Plot recall-vs-QPS curves from vecdex_eval CSV output.

    python scripts/plot_recall_qps.py OUT.png [LABEL=]RESULTS.csv ... [--title TEXT]

Each CSV becomes one line, labeled LABEL or, without one, by its `lib` column. A CSV with rows from
several libraries or thread counts, such as binding_overhead.py's, becomes one line for each.
Recall is the distance-threshold recall (`recall_dist`), as in ann-benchmarks. Up and to the right
is better.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to a file; no display needed
import matplotlib.pyplot as plt  # noqa: E402  (must follow matplotlib.use)


def read_series(spec: str) -> list[tuple[str, int, list[float], list[float]]]:
    """The (label, threads, recall, qps) of each line in the CSV that `spec` names."""
    label, sep, path = spec.partition("=")
    if not sep:
        label, path = "", spec
    with Path(path).open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"{path}: no rows")
    rows.sort(key=lambda row: int(row["ef"]))
    lines: dict[tuple[str, int], list[dict[str, str]]] = {}
    for row in rows:  # files without a threads column come from one-thread runs
        lines.setdefault((row["lib"], int(row.get("threads") or 1)), []).append(row)
    several_libs = len({lib for lib, _ in lines}) > 1
    return [(f"{label} {lib}" if label and several_libs else label or lib, threads,
             [float(row["recall_dist"]) for row in line], [float(row["qps"]) for row in line])
            for (lib, threads), line in lines.items()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("series", nargs="+", help="[LABEL=]path/to/results.csv")
    parser.add_argument("--title", default="")
    args = parser.parse_args()

    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    lines = [line for spec in args.series for line in read_series(spec)]
    thread_counts = {threads for _, threads, _, _ in lines}
    for label, threads, recall, qps in lines:
        if len(thread_counts) > 1:
            label += f", {threads} thread{'s' if threads > 1 else ''}"
        ax.plot(recall, qps, marker="o", markersize=4, label=label)
    ax.set_yscale("log")
    ax.set_xlabel("recall@10 (distance threshold)")
    on_threads = ""
    if len(thread_counts) == 1:
        (threads,) = thread_counts
        on_threads = f", {threads} thread{'s' if threads > 1 else ''}"
    ax.set_ylabel(f"queries per second{on_threads} (log scale)")
    ax.set_title(args.title, fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.savefig(args.out, dpi=150)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
