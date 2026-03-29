import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def read_measurements(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, raw_line in enumerate(file, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            parts = line.split()
            if len(parts) < 6:
                raise ValueError(
                    f"Line {line_number} in {path} must contain at least 6 values"
                )

            rows.append(
                {
                    "size": int(parts[0]),
                    "threads": int(parts[1]),
                    "cores": int(parts[2]),
                    "actual_threads": int(parts[3]),
                    "actual_cores": int(parts[4]),
                    "time_us": float(parts[5]),
                }
            )

    if not rows:
        raise ValueError(f"No measurements found in {path}")

    return rows


def write_summary(rows, path: Path):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["threads"], row["cores"])].append(row["time_us"])

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["threads", "cores", "avg_time_us"])
        for (threads, cores), values in sorted(grouped.items()):
            writer.writerow([threads, cores, round(sum(values) / len(values), 2)])


def build_thread_plot(rows, path: Path):
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))

    grouped = defaultdict(dict)
    for row in rows:
        size = row["size"]
        time_us = row["time_us"]
        current = grouped[row["threads"]].get(size)
        if current is None or time_us < current:
            grouped[row["threads"]][size] = time_us

    for threads, values in sorted(grouped.items()):
        ordered = sorted(values.items())
        ax.plot(
            [item[0] for item in ordered],
            [item[1] for item in ordered],
            marker="o",
            linewidth=2,
            label=f"{threads} threads (best by cores)",
        )

    ax.set_title("OpenMP performance by thread count")
    ax.set_xlabel("Matrix size")
    ax.set_ylabel("Execution time, us")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def build_core_plot(rows, path: Path):
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))

    grouped = defaultdict(dict)
    for row in rows:
        size = row["size"]
        time_us = row["time_us"]
        current = grouped[row["cores"]].get(size)
        if current is None or time_us < current:
            grouped[row["cores"]][size] = time_us

    for cores, values in sorted(grouped.items()):
        ordered = sorted(values.items())
        ax.plot(
            [item[0] for item in ordered],
            [item[1] for item in ordered],
            marker="s",
            linewidth=2,
            label=f"{cores} cores (best by threads)",
        )

    ax.set_title("OpenMP performance by active core count")
    ax.set_xlabel("Matrix size")
    ax.set_ylabel("Execution time, us")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    input_path = Path("result/benchmark_data.txt")
    output_dir = Path("result")

    if len(sys.argv) >= 2:
        input_path = Path(sys.argv[1])
    if len(sys.argv) >= 3:
        output_dir = Path(sys.argv[2])

    if len(sys.argv) > 3:
        print("Usage: python scripts/visualize.py [input.txt] [output_dir]")
        return 1

    rows = read_measurements(input_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    build_thread_plot(rows, output_dir / "performance_by_threads.png")
    build_core_plot(rows, output_dir / "performance_by_cores.png")
    write_summary(rows, output_dir / "benchmark_summary.csv")

    print(f"Visualizations saved to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
