import sys
from pathlib import Path

import numpy as np


def read_matrix(path: Path) -> np.ndarray:
    with path.open("r", encoding="utf-8") as file:
        tokens = file.read().split()

    if not tokens:
        raise ValueError(f"Empty file: {path}")

    n = int(tokens[0])
    values = tokens[1:]
    if len(values) != n * n:
        raise ValueError(
            f"File {path} should contain {n * n} matrix values, got {len(values)}"
        )

    data = np.array([float(value) for value in values], dtype=np.float64)
    return data.reshape((n, n))


def verify_single(matrix_a_path: Path, matrix_b_path: Path, result_path: Path) -> int:
    matrix_a = read_matrix(matrix_a_path)
    matrix_b = read_matrix(matrix_b_path)
    result = read_matrix(result_path)

    if matrix_a.shape != matrix_b.shape:
        raise ValueError("Matrices A and B must have the same size.")

    expected = matrix_a @ matrix_b

    if expected.shape != result.shape:
        print(
            f"Verification failed for {result_path.name}: "
            f"expected shape {expected.shape}, got {result.shape}"
        )
        return 1

    if np.allclose(expected, result, rtol=1e-9, atol=1e-9):
        print(f"Verification passed: {result_path.name} matches NumPy.")
        return 0

    diff = np.abs(expected - result)
    max_diff = float(np.max(diff))
    max_pos = np.unravel_index(np.argmax(diff), diff.shape)
    print(f"Verification failed: {result_path.name} differs from NumPy.")
    print(f"Maximum difference: {max_diff}")
    print(f"Position of maximum difference: ({max_pos[0]}, {max_pos[1]})")
    print(f"Expected: {expected[max_pos]}, got: {result[max_pos]}")
    return 1


def verify_all(result_dir: Path, test_data_dir: Path) -> int:
    if not result_dir.exists():
        raise ValueError(f"Result directory does not exist: {result_dir}")

    result_files = sorted(result_dir.glob("result*.txt"))
    if not result_files:
        raise ValueError(f"No result files found in: {result_dir}")

    failures = 0
    checked = 0

    for result_path in result_files:
        suffix = result_path.stem[len("result") :]
        if suffix.startswith("_"):
            suffix = suffix[1:]

        matrix_a_name = "matrix_a.txt" if suffix == "" else f"matrix_a_{suffix}.txt"
        matrix_b_name = "matrix_b.txt" if suffix == "" else f"matrix_b_{suffix}.txt"

        matrix_a_path = test_data_dir / matrix_a_name
        matrix_b_path = test_data_dir / matrix_b_name

        if not matrix_a_path.exists() or not matrix_b_path.exists():
            print(
                f"Skipped: missing source matrices for {result_path.name} "
                f"({matrix_a_name}, {matrix_b_name})"
            )
            failures += 1
            continue

        checked += 1
        failures += verify_single(matrix_a_path, matrix_b_path, result_path)

    print(f"Checked files: {checked}")
    if failures == 0:
        print("All result files passed verification.")
        return 0

    print(f"Verification finished with {failures} problem(s).")
    return 1


def main() -> int:
    if len(sys.argv) == 1:
        return verify_all(Path("result"), Path("test_data"))

    if len(sys.argv) == 4:
        return verify_single(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))

    print("Usage: python scripts/verify.py <matrix_a.txt> <matrix_b.txt> <result.txt>")
    print("   or: python scripts/verify.py")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
