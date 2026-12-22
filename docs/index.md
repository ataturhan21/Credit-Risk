# Credit Risk: recorded run

A small, repeatable baseline that predicts a survey's risk score from its answers. This is the real output of 1 command, `./start.sh`. The real survey is private, so this run makes up 2,000 rows that follow a known rule plus noise.

```text
Made-up survey: 2,000 rows, 5 questions, 100 missing answers
{
  "model": "median imputation + standard scaling + Ridge(alpha=1.0)",
  "rows": 2000,
  "features": [
    "maritalstatus",
    "age",
    "income",
    "household",
    "katkipayi"
  ],
  "target": "mean_risk",
  "folds": 5,
  "seed": 42,
  "mse_mean": 0.2672,
  "mse_std": 0.0154,
  "r2_mean": 0.5712,
  "r2_std": 0.0349
}
OK: the baseline explained 57% of the made-up risk score on rows it had not seen
```

"r2_mean" is the share of the score the model explains on rows it had not seen: 1 is perfect, 0 is no better than the average. The high value here comes from the made-up rule. It says nothing about real credit risk.

## Run it yourself

```bash
git clone https://github.com/ataturhan21/Credit-Risk.git
cd Credit-Risk
./start.sh
```

It needs [uv](https://docs.astral.sh/uv/getting-started/installation/), which fetches Python and the 3 libraries.

[What is proven, and what is not](what-is-proven.md) · [Source code](https://github.com/ataturhan21/Credit-Risk)
