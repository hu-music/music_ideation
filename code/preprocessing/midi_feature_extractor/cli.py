from __future__ import annotations

import argparse
from pathlib import Path

from .extractor import feature_extraction


def main():
    parser = argparse.ArgumentParser(description="Extract reproducible MIDI features.")
    parser.add_argument("midi_path", type=str)
    parser.add_argument("--csv", type=str, default=None, help="Optional output CSV path for feature table.")
    args = parser.parse_args()
    res = feature_extraction(args.midi_path, return_dataframe=True)
    df = res["dataframe"]
    if args.csv:
        df.to_csv(args.csv, index=False)
    else:
        print(df.to_string(index=False))

if __name__ == "__main__":
    main()
