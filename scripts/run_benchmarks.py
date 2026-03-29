import argparse
import subprocess
from pathlib import Path

DEFAULT_THREADS = [1, 2, 4, 8]
DEFAULT_CORES = [1, 2, 4, 8]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run matrix multiplication benchmarks for different thread and core counts."
    )
    parser.add_argument(
        "--exe",
        default="matrix_mul.exe",
        help="Path to compiled executable",
    )
    parser.add_argument(
        "--input-dir",
        default="test_data",
        help="Directory with matrix files",
    )
    parser.add_argument(
        "--output",
        default="result/benchmark_data.txt",
        help="Benchmark output file",
    )
    parser.add_argument(
        "--threads",
        nargs="*",
        type=int,
        default=DEFAULT_THREADS,
        help="Thread counts to test",
    )
    parser.add_argument(
        "--cores",
        nargs="*",
        type=int,
        default=DEFAULT_CORES,
        help="Core counts to test",
    )
    parser.add_argument(
        "--clear-output",
        action="store_true",
        help="Delete previous benchmark output before running",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    exe_path = Path(args.exe)
    output_path = Path(args.output)

    if not exe_path.exists():
        raise FileNotFoundError(f"Executable not found: {exe_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if args.clear_output and output_path.exists():
        output_path.unlink()

    for cores in args.cores:
        for threads in args.threads:
            print(f"Running benchmark: threads={threads}, cores={cores}")
            command = [
                str(exe_path),
                "--benchmark",
                "--threads",
                str(threads),
                "--cores",
                str(cores),
                "--input-dir",
                args.input_dir,
                "--benchmark-output",
                str(output_path),
            ]
            subprocess.run(command, check=True)

    print(f"Benchmark data saved to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
