#!/usr/bin/env python3
"""
Minimal MLOps-style batch job.

Loads OHLCV data, computes a rolling mean on `close`, derives a binary
signal (close > rolling_mean), and writes structured metrics + logs.

Usage:
    python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
"""

import argparse
import json
import logging
import os
import sys
import time

import numpy as np
import pandas as pd
import yaml

REQUIRED_CONFIG_FIELDS = ["seed", "window", "version"]


def parse_args():
    parser = argparse.ArgumentParser(description="MLOps batch job: rolling-mean signal generator")
    parser.add_argument("--input", required=True, help="Path to input CSV (OHLCV data)")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--output", required=True, help="Path to write output metrics JSON")
    parser.add_argument("--log-file", required=True, help="Path to write log file")
    return parser.parse_args()


def setup_logging(log_file):
    logger = logging.getLogger("mlops_task")
    logger.setLevel(logging.INFO)
    logger.handlers = []  # avoid duplicate handlers on re-run within same process

    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    file_handler = logging.FileHandler(log_file, mode="w")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    return logger


def write_metrics(output_path, payload):
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)


def load_and_validate_config(config_path, logger):
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        try:
            config = yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise ValueError(f"Invalid YAML in config file: {e}")

    if not isinstance(config, dict):
        raise ValueError("Config file must contain a YAML mapping (key: value pairs)")

    missing = [field for field in REQUIRED_CONFIG_FIELDS if field not in config]
    if missing:
        raise ValueError(f"Config missing required field(s): {missing}")

    if not isinstance(config["seed"], int):
        raise ValueError("Config field 'seed' must be an integer")
    if not isinstance(config["window"], int) or config["window"] < 1:
        raise ValueError("Config field 'window' must be a positive integer")
    if not isinstance(config["version"], str):
        raise ValueError("Config field 'version' must be a string")

    logger.info(
        f"Config loaded + validated (seed={config['seed']}, "
        f"window={config['window']}, version={config['version']})"
    )
    return config


def load_and_validate_data(input_path, logger):
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input data file not found: {input_path}")

    if os.path.getsize(input_path) == 0:
        raise ValueError("Input file is empty")

    try:
        df = pd.read_csv(input_path)
    except pd.errors.EmptyDataError:
        raise ValueError("Input CSV is empty or has no parseable columns")
    except pd.errors.ParserError as e:
        raise ValueError(f"Invalid CSV format: {e}")

    if df.empty:
        raise ValueError("Input CSV contains no rows")

    if "close" not in df.columns:
        raise ValueError("Input CSV missing required column: 'close'")

    if not pd.api.types.is_numeric_dtype(df["close"]):
        raise ValueError("Column 'close' must be numeric")

    logger.info(f"Rows loaded: {len(df)}")
    return df


def compute_signal(df, window, logger):
    logger.info(f"Processing step: computing rolling mean on 'close' (window={window})")
    df = df.copy()
    df["rolling_mean"] = df["close"].rolling(window=window, min_periods=window).mean()

    logger.info("Processing step: generating binary signal (close > rolling_mean)")
    # First (window - 1) rows have no rolling mean (NaN) -> signal defined as 0
    # (no confirmed trend signal yet), and are excluded from the signal_rate calc.
    df["signal"] = np.where(df["close"] > df["rolling_mean"], 1, 0)
    df.loc[df["rolling_mean"].isna(), "signal"] = 0

    valid_mask = df["rolling_mean"].notna()
    n_excluded = (~valid_mask).sum()
    if n_excluded > 0:
        logger.info(
            f"First {n_excluded} row(s) have no rolling mean (window warm-up) "
            f"and are excluded from signal_rate calculation"
        )

    signal_rate = float(df.loc[valid_mask, "signal"].mean()) if valid_mask.any() else 0.0
    return df, signal_rate


def main():
    args = parse_args()
    logger = setup_logging(args.log_file)
    start_time = time.time()
    logger.info("Job start")

    try:
        config = load_and_validate_config(args.config, logger)
        np.random.seed(config["seed"])

        df = load_and_validate_data(args.input, logger)
        df, signal_rate = compute_signal(df, config["window"], logger)

        latency_ms = int((time.time() - start_time) * 1000)

        metrics = {
            "version": config["version"],
            "rows_processed": len(df),
            "metric": "signal_rate",
            "value": round(signal_rate, 4),
            "latency_ms": latency_ms,
            "seed": config["seed"],
            "status": "success",
        }

        logger.info(
            f"Metrics summary: rows_processed={metrics['rows_processed']}, "
            f"signal_rate={metrics['value']}, latency_ms={metrics['latency_ms']}"
        )

        write_metrics(args.output, metrics)
        logger.info("Job end: status=success")
        print(json.dumps(metrics, indent=2))
        sys.exit(0)

    except Exception as e:
        logger.exception(f"Job failed: {e}")
        error_payload = {
            "version": "v1",
            "status": "error",
            "error_message": str(e),
        }
        try:
            write_metrics(args.output, error_payload)
        except Exception as write_err:
            logger.error(f"Failed to write error metrics file: {write_err}")

        logger.info("Job end: status=error")
        print(json.dumps(error_payload, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()
