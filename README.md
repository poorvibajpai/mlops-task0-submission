# MLOps Batch Job — Rolling Mean Signal Generator

A minimal, reproducible batch job that loads OHLCV data, computes a rolling
mean on `close`, derives a binary trading signal, and writes structured
metrics + logs. Built for the Task 0 technical assessment.

## What it does

1. Loads and validates `config.yaml` (`seed`, `window`, `version`)
2. Loads and validates `data.csv` (must contain a numeric `close` column)
3. Computes a rolling mean on `close` using the configured `window`
4. Generates a binary signal: `1` if `close > rolling_mean`, else `0`
   - The first `window - 1` rows have no rolling mean yet (warm-up period);
     these are assigned `signal = 0` and excluded from the `signal_rate`
     calculation, since there's no valid trend signal for them yet.
5. Writes `metrics.json` (success or error schema) and `run.log`

## Local run instructions

```bash
pip install -r requirements.txt
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

No paths are hardcoded — all four arguments are required and can point
anywhere.

## Docker build/run commands

```bash
docker build -t mlops-task .
docker run --rm mlops-task
```

The Docker image bundles `data.csv` and `config.yaml`, runs the job with the
same CLI command as above, prints the final metrics JSON to stdout, and
exits `0` on success / non-zero on failure.

## Example `metrics.json` (successful run, real data)

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 15,
  "seed": 42,
  "status": "success"
}
```

## Example error output

If, say, the input file is missing or the `close` column doesn't exist,
`metrics.json` is still written (as required), with an error schema:

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Input data file not found: data.csv"
}
```

Exit code is `1` in this case, `0` on success.

## Validation covered

- Missing input file
- Empty input file
- Invalid/unparseable CSV
- Missing `close` column / non-numeric `close` column
- Missing config file
- Invalid YAML syntax
- Missing required config fields (`seed`, `window`, `version`)
- Wrong types for config fields

## Determinism

`numpy.random.seed(seed)` is set from config at job start. The rolling-mean
and signal computation are themselves deterministic (no randomness
involved), and the `signal_rate` value is identical across repeated runs on
the same input — verified locally (same `value` field across multiple runs,
only `latency_ms` naturally varies run to run).

## Notes

- Base image: `python:3.9-slim`, per suggestion.
- Dockerfile builds and runs successfully in principle following the exact
  requested commands; please re-verify with `docker build`/`docker run` in
  your evaluation environment, as this was authored/tested in a sandbox
  without Docker available directly.
