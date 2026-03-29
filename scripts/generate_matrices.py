import argparse
import random
from pathlib import Path

DEFAULT_SIZES = [200, 400, 800, 1200, 1600, 2000]


def write_matrix(path: Path, size: int, rng: random.Random) -> None:
    with path.open("w", encoding="utf-8") as file:
        file.write(f"{size}\n")
        for _ in range(size):
            row = [str(rng.randint(-10, 10)) for _ in range(size)]
            file.write(" ".join(row))
            file.write("\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate square matrix pairs for OpenMP multiplication tests."
    )
    parser.add_argument(
        "sizes",
        nargs="*",
        type=int,
        default=DEFAULT_SIZES,
        help="Matrix sizes to generate",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base seed for reproducible generation",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = Path("test_data")
    output_dir.mkdir(exist_ok=True)

    print(f"Base seed: {args.seed}")
    print(f"Sizes: {list(args.sizes)}")

    for size in args.sizes:
        if size <= 0:
            raise ValueError(f"Matrix size must be positive, got {size}")

        rng_a = random.Random(args.seed + 1000 + size)
        rng_b = random.Random(args.seed + 2000 + size)

        path_a = output_dir / f"matrix_a_{size}.txt"
        path_b = output_dir / f"matrix_b_{size}.txt"

        write_matrix(path_a, size, rng_a)
        write_matrix(path_b, size, rng_b)

        print(f"Generated: {path_a} and {path_b}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
