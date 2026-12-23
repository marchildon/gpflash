# Benchmark

`gpflash_benchmark` times fits, the log marginal likelihood with its gradient, and posterior evaluations. A run takes
about a minute. `compare_benchmarks.py` compares two runs, so you can check a change on your own machine.

## Comparing two versions

Build the program once per version. `GPFLASH_SOURCE_DIR` is the checkout to time, from version 0.7.0 on; it need not
hold this directory. For example, against release 0.7.0 in a worktree:

```
git worktree add ../gpflash_old v0.7.0
cmake -S benchmarks -B build_bench_new
cmake -S benchmarks -B build_bench_old -DGPFLASH_SOURCE_DIR=../gpflash_old
cmake --build build_bench_new && cmake --build build_bench_old
```

Pass the options GpFlash's own build needs, such as `-DOpenMP_ROOT=$(brew --prefix libomp)` on macOS or `-DBLA_VENDOR`
for another BLAS, to both.

Then run the two in turn, a few times, so that a machine that warms up or gets busy affects both alike:

```
for i in 1 2 3; do
    build_bench_old/gpflash_benchmark >> old.txt
    build_bench_new/gpflash_benchmark >> new.txt
done
python benchmarks/compare_benchmarks.py old.txt new.txt
```

The comparison takes each case's fastest time, and marks a change of more than 10%. It also reports a result that
differs, which a change meant only for speed should not cause. Start new files for each comparison, as `>>` appends.

## Reliable timings

- Close other programs, and plug in a laptop.
- Compare at the thread count you use, and at one thread: `OMP_NUM_THREADS=1`, with `VECLIB_MAXIMUM_THREADS=1` for
  Accelerate or `OPENBLAS_NUM_THREADS=1` for an OpenBLAS with its own threads.
- Run a case marked slower again on its own before believing it: `gpflash_benchmark mll/matern_5_2/n500` runs the cases
  whose name contains the text.

`--large` adds the cases with 4000 and 8000 points. `--once` runs every case one time, to check that the program works.
