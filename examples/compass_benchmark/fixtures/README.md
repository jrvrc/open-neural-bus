# External Compass fixtures (not vendored)

The upstream repository `Githubber105/onb-experiments` has no license file, so
its fixtures are **not** copied into this Apache-2.0 repository.  This directory
keeps only this note.

To reproduce the Compass benchmark, clone the upstream repo at commit
`a9ba2b7109f7e0c0af5ad9b9abc95ef25f93e188` and point the benchmark at its local
`fixtures/` directory:

```bash
git clone https://github.com/Githubber105/onb-experiments /tmp/onb-experiments
git -C /tmp/onb-experiments checkout a9ba2b7109f7e0c0af5ad9b9abc95ef25f93e188
python scripts/compass_benchmark_eval.py --fixtures-dir /tmp/onb-experiments/fixtures
# or:
ONB_COMPASS_FIXTURES_DIR=/tmp/onb-experiments/fixtures python scripts/compass_benchmark_eval.py
```

The benchmark fails cleanly with instructions when neither `--fixtures-dir`
nor `ONB_COMPASS_FIXTURES_DIR` is supplied.  All generated train/validation/
calibration/fit-negative splits in `dataset.py` are original to this repo and
are asserted disjoint from the externally supplied fixtures at runtime.
