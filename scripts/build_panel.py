"""Command-line entry point for building the processed station-day panel."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from lfb_demand.data import build_daily_panel, load_and_clean_incidents, save_daily_panel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True, help="Directory containing official Excel files")
    parser.add_argument("--output", type=Path, required=True, help="Destination CSV path")
    parser.add_argument("--start-date", default="2022-01-01")
    parser.add_argument("--end-date", default="2026-09-30")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    incident_paths = [
        args.raw_dir / "LFB_Incident_Data_2018_2023.xlsx",
        args.raw_dir / "LFB_Incident_Data_2024_Onwards.xlsx",
    ]
    incidents, audit = load_and_clean_incidents(
        incident_paths,
        start_date=args.start_date,
        end_date=args.end_date,
    )
    print("Source audit")
    print(audit.to_string(index=False))

    panel = build_daily_panel(
        incidents,
        start_date=args.start_date,
        end_date=args.end_date,
    )
    destination = save_daily_panel(panel, args.output)
    print(f"\nClean incidents: {len(incidents):,}")
    print(f"Station grounds: {panel['station_ground'].nunique():,}")
    print(f"Panel rows: {len(panel):,}")
    print(
        "Source-wide gap dates:",
        ", ".join(str(day.date()) for day in panel.loc[panel["daily_incidents"].isna(), "date"].drop_duplicates()),
    )
    print(f"Saved: {destination}")


if __name__ == "__main__":
    main()

