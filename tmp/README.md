# Temporary development workspace

Put temporary scripts, one-off checks, debugging reproductions and development
scratch files here to keep the maintained source directories clean.
Reusable compiler and backend caches belong in [`cache/`](../cache/README.md).

Only this README is tracked in Git; everything else in this directory is ignored.
Keep all temporary scripts and tests here. Move reusable code into the
appropriate maintained directory rather than making it depend on `tmp/`.

Permanent profiling tools belong in `profiling/`, diagnostics in `diagnostics/`,
and research probes in `analysis/`. Datasets and run artifacts keep their existing
locations outside Git.
