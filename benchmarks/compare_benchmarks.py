"""Compare two files of gpflash_benchmark output, each holding one run or several appended.

Usage: python compare_benchmarks.py old.txt new.txt [--tolerance 0.10]

Prints each case's fastest time in both files and old / new, above 1 where the new one is faster. Exits with 1 if a
result differs, 0 otherwise: a slower case is marked, but only a person can tell it from noise.
"""

import argparse
import math
import sys

RESULT_REL_TOL = 1e-6  # a fit's optimum moves by more than rounding between builds


def read_benchmark(path):
    """The fastest time in microseconds and the result of each case, over every run in the file."""
    cases = {}
    with open(path, encoding="utf-8") as file:
        for line in file:
            if line.startswith("#") or not line.strip():
                continue
            name, fastest_us, _, result = line.split()
            time_us = float(fastest_us)
            if name in cases:
                time_us = min(time_us, cases[name][0])
            cases[name] = (time_us, float(result))
    if not cases:
        sys.exit(f"{path} holds no benchmark results.")
    return cases


def main():
    parser = argparse.ArgumentParser(description="Compare two files of gpflash_benchmark output.")
    parser.add_argument("old")
    parser.add_argument("new")
    parser.add_argument("--tolerance", type=float, default=0.10, help="mark a change larger than this (default 0.10)")
    args = parser.parse_args()

    old_cases, new_cases = read_benchmark(args.old), read_benchmark(args.new)
    names = [name for name in old_cases if name in new_cases]
    if not names:
        sys.exit("The two files have no case in common.")

    print(f"{'case':<44} {'old us':>12} {'new us':>12} {'old/new':>8}")
    speedups, n_slower, n_different = [], 0, 0
    for name in names:
        (old_us, old_result), (new_us, new_result) = old_cases[name], new_cases[name]
        speedup = old_us / new_us
        speedups.append(speedup)
        note = ""
        if speedup < 1 / (1 + args.tolerance):
            note = "  slower"
            n_slower += 1
        elif speedup > 1 + args.tolerance:
            note = "  faster"
        if not math.isclose(old_result, new_result, rel_tol=RESULT_REL_TOL, abs_tol=1e-9):
            note += f"  RESULT DIFFERS: {old_result} and {new_result}"
            n_different += 1
        print(f"{name:<44} {old_us:>12.2f} {new_us:>12.2f} {speedup:>8.2f}{note}")

    geometric_mean = math.exp(sum(map(math.log, speedups)) / len(speedups))
    print(f"\n{len(names)} cases, {n_slower} slower, geometric mean of old/new {geometric_mean:.2f}")
    n_unmatched = len(old_cases) + len(new_cases) - 2 * len(names)
    if n_unmatched:
        print(f"{n_unmatched} cases are in one file only.")
    return 1 if n_different else 0


if __name__ == "__main__":
    sys.exit(main())
