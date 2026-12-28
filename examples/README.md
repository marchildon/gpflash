# Examples

Short, complete programs. GpFlash's tests run every one, so they work with this version.

| Program | Shows |
|---|---|
| [`python/fit_and_predict.py`](python/fit_and_predict.py), [`cpp/fit_and_predict.cpp`](cpp/fit_and_predict.cpp) | a fit to noisy data that estimates the noise, and predictions with their uncertainty |
| [`python/gradient_enhanced.py`](python/gradient_enhanced.py), [`cpp/gradient_enhanced.cpp`](cpp/gradient_enhanced.cpp) | what known gradients of the target function add |
| [`python/kernel_sums.py`](python/kernel_sums.py) | a sum of kernels on some of the inputs each, and choosing between structures by the MLL |
| [`python/bayesian_optimization.py`](python/bayesian_optimization.py) | a minimization that picks each point by expected improvement |
| [`python/save_and_load.py`](python/save_and_load.py) | saving a posterior and loading it without the fit |
| [`cpp/update_and_check.cpp`](cpp/update_and_check.cpp) | adding observations without a refit, and leave-one-out checks of the model |

**Python:** install the package (`pip install gpflash`), then run a program: `python examples/python/fit_and_predict.py`.

**C++:** GpFlash's own build compiles them, into `build/examples`. To build them as a project of yours would, against an
installed GpFlash:

```
cmake --install build --prefix <dir>
cmake -S examples -B build_examples -DCMAKE_PREFIX_PATH=<dir>
cmake --build build_examples
```
