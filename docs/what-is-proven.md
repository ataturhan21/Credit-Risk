# What is proven

Each claim this project makes, with its proof. The tests are in [`tests/`](https://github.com/ataturhan21/Credit-Risk/tree/main/tests), and [GitHub Actions](https://github.com/ataturhan21/Credit-Risk/actions/workflows/checks.yml) runs them. "Start check" is `./start.sh`, whose output is on the [demo page](index.md).

| Claim | Proof | State |
| --- | --- | --- |
| Each fold learns its own missing values and scaling, so test rows do not leak in | `tests/test_baseline.py`: `test_holdout_values_do_not_change_imputation_or_scaling` | proven |
| The same data and seed give the same scores, and the input is not changed | `tests/test_baseline.py`: `test_repeated_evaluation_is_deterministic_and_preserves_input` | proven |
| Missing features are filled in; a missing target is refused | Start check (100 missing answers); `tests/test_baseline.py`: `test_missing_target_is_rejected_instead_of_imputed` | proven |
| The target cannot be used as a feature | `tests/test_baseline.py`: `test_target_cannot_leak_into_features` | proven |
| Wrong columns and fold counts give a clear message | `tests/test_baseline.py`: `test_invalid_schema_and_fold_sizes_are_explained` | proven |
| The baseline finds a pattern that is there | Start check: it explains 57% of a made-up score; `demo.py` fails at 50% or less | proven |
| The 5 source mistakes named in the README are fixed in the notebook | `tests/test_notebook_static.py`: 5 tests read the notebook's cells | proven |

## Not proven yet

| Claim | What is missing | State |
| --- | --- | --- |
| The scores saved in the notebook (R2 from 0.14 to 0.17) | A new run with the private survey. The saved scores are affected by leakage and come from the code before the fixes | not proven |
| The baseline's score on the real survey | A recorded run with the private survey | not proven |
| Any use for real credit decisions | Nothing here was tested for that | not proven |
