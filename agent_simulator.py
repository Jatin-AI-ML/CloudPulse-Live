from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cloudpulse.config import DATASET_PATH
from cloudpulse.data import load_cloud_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simulate a cloud monitoring agent stream.")
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--user-id", type=str, default=None, help="Filter by a single user.")
    parser.add_argument("--tick-seconds", type=float, default=0.1, help="Delay between samples.")
    parser.add_argument("--max-rows", type=int, default=120, help="Maximum rows to stream.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/agent_stream.jsonl"),
        help="JSONL path where emitted metrics are appended.",
    )
    return parser.parse_args()


def emit_stream(df: pd.DataFrame, output: Path, tick_seconds: float, max_rows: int) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    streamed = 0
    with open(output, "a", encoding="utf-8") as fp:
        for row in df.itertuples():
            payload = {
                "timestamp": row.Timestamp.isoformat(),
                "user_id": row.User_ID,
                "cpu_usage": row.CPU_Usage,
                "memory_usage": row.Memory_Usage,
                "disk_io": row.Disk_IO,
                "network_io": row.Network_IO,
                "workload_type": row.Workload_Type,
            }
            fp.write(json.dumps(payload) + "\n")
            streamed += 1
            if streamed >= max_rows:
                break
            time.sleep(tick_seconds)
    print(f"Emitted {streamed} records to {output}")


def main() -> None:
    args = parse_args()
    df = load_cloud_data(args.dataset)
    if args.user_id:
        df = df[df["User_ID"] == args.user_id]
    emit_stream(df, output=args.output, tick_seconds=args.tick_seconds, max_rows=args.max_rows)


if __name__ == "__main__":
    main()
