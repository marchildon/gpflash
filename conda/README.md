# conda-forge recipe

`recipe.yaml` builds the Python package for [conda-forge](https://conda-forge.org). GpFlash is not on conda-forge yet:
these files are for submitting it. Once it is accepted, conda-forge keeps the recipe in a repository of its own,
`gpflash-feedstock`, and this directory should be removed.

## Testing

With [rattler-build](https://rattler-build.prefix.dev) and conda-forge's pinned versions, from the repository's root:

```
curl -LO https://raw.githubusercontent.com/conda-forge/conda-forge-pinning-feedstock/main/recipe/conda_build_config.yaml
rattler-build build --recipe conda/recipe.yaml -m conda_build_config.yaml -c conda-forge
```

It builds the released version `recipe.yaml` names, not the checkout, and runs the Python tests on the result.

## Submitting

1. Release the version on PyPI. In `recipe.yaml`, set `version` and the `sha256` that PyPI shows for the source archive.
2. Fork [conda-forge/staged-recipes](https://github.com/conda-forge/staged-recipes), and copy `recipe.yaml` and
   `conda_build_config.yaml` to `recipes/gpflash/`.
3. Open a pull request and follow its checklist. Its CI builds the package on Linux, macOS and Windows; a volunteer then
   reviews it.

After that, a bot opens a pull request on the feedstock for each PyPI release. Check there whether the dependencies
changed. Builds for Linux on ARM and Apple silicon are turned on in the feedstock's `conda-forge.yml`.

## BLAS

The package works with any BLAS conda-forge offers; `conda install "libblas=*=*mkl"` picks MKL, for one. The default
OpenBLAS keeps its own threads, so neither `gpflash.set_num_threads` nor GpFlash's thread limit reaches it. The OpenMP
build of it follows both:

```
conda install "libopenblas=*=*openmp*"
```
