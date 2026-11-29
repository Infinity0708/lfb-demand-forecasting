"""Load, validate and aggregate official LFB incident records."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = (
    "IncidentNumber",
    "DateOfCall",
    "IncidentGroup",
    "IncidentStationGround",
)

EXPECTED_INCIDENT_GROUPS = ("Fire", "False Alarm", "Special Service")


def _read_incident_file(path: Path) -> pd.DataFrame:
    """Read only the fields required for the agreed analytical design."""
    if not path.exists():
        raise FileNotFoundError(f"Incident file not found: {path}")
    if path.suffix.lower() != ".xlsx":
        raise ValueError(f"Expected an .xlsx source file, received: {path.name}")

    frame = pd.read_excel(path, usecols=list(REQUIRED_COLUMNS), engine="openpyxl")
    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {missing}")
    frame["source_file"] = path.name
    return frame


def audit_incidents(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a compact, human-readable audit before rows are removed."""
    dates = pd.to_datetime(frame["DateOfCall"], errors="coerce")
    incident_numbers = frame["IncidentNumber"].astype("string").str.strip()
    station_grounds = frame["IncidentStationGround"].astype("string").str.strip()
    incident_groups = frame["IncidentGroup"].astype("string").str.strip()

    valid_dates = dates.dropna()
    metrics: list[tuple[str, object]] = [
        ("rows_loaded", int(len(frame))),
        ("source_files", int(frame["source_file"].nunique())),
        ("earliest_date", valid_dates.min().date().isoformat() if not valid_dates.empty else None),
        ("latest_date", valid_dates.max().date().isoformat() if not valid_dates.empty else None),
        ("invalid_date_rows", int(dates.isna().sum())),
        ("missing_incident_number_rows", int((incident_numbers.isna() | incident_numbers.eq("")).sum())),
        ("duplicate_incident_number_rows", int(incident_numbers.duplicated(keep=False).sum())),
        ("missing_station_ground_rows", int((station_grounds.isna() | station_grounds.eq("")).sum())),
        ("missing_incident_group_rows", int(incident_groups.isna().sum())),
        (
            "unexpected_incident_group_rows",
            int((~incident_groups.isin(EXPECTED_INCIDENT_GROUPS) & incident_groups.notna()).sum()),
        ),
    ]
    return pd.DataFrame(metrics, columns=["metric", "value"])


def load_and_clean_incidents(
    paths: Iterable[str | Path],
    *,
    start_date: str | pd.Timestamp = "2022-01-01",
    end_date: str | pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Combine official files and apply documented, reproducible cleaning rules.

    Returns
    -------
    cleaned_incidents, audit_table
        The audit describes the combined source before filtering and de-duplication.
    """
    resolved_paths = [Path(path) for path in paths]
    if not resolved_paths:
        raise ValueError("At least one incident file is required.")

    combined = pd.concat(
        [_read_incident_file(path) for path in resolved_paths],
        ignore_index=True,
        sort=False,
    )
    audit = audit_incidents(combined)

    cleaned = combined.copy()
    cleaned["IncidentNumber"] = cleaned["IncidentNumber"].astype("string").str.strip()
    cleaned["IncidentGroup"] = cleaned["IncidentGroup"].astype("string").str.strip()
    cleaned["IncidentStationGround"] = (
        cleaned["IncidentStationGround"].astype("string").str.strip()
    )
    cleaned["DateOfCall"] = pd.to_datetime(cleaned["DateOfCall"], errors="coerce").dt.normalize()

    # A missing group label does not invalidate an otherwise usable incident. It is
    # retained and reconciled to ``other_incidents`` in the daily panel.
    cleaned = cleaned.dropna(
        subset=["IncidentNumber", "DateOfCall", "IncidentStationGround"]
    )
    cleaned = cleaned.loc[
        cleaned["IncidentNumber"].ne("") & cleaned["IncidentStationGround"].ne("")
    ]

    start = pd.Timestamp(start_date).normalize()
    cleaned = cleaned.loc[cleaned["DateOfCall"].ge(start)]
    if end_date is not None:
        end = pd.Timestamp(end_date).normalize()
        if end < start:
            raise ValueError("end_date must not be earlier than start_date.")
        cleaned = cleaned.loc[cleaned["DateOfCall"].le(end)]

    cleaned = cleaned.drop_duplicates(subset="IncidentNumber", keep="first")
    cleaned = cleaned.sort_values(["DateOfCall", "IncidentNumber"], kind="stable").reset_index(drop=True)

    if cleaned.empty:
        raise ValueError("No valid incident records remain after cleaning and date filtering.")
    if cleaned["IncidentNumber"].duplicated().any():
        raise AssertionError("IncidentNumber must be unique after cleaning.")

    return cleaned, audit


def build_daily_panel(
    incidents: pd.DataFrame,
    *,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Create one row per date and station ground, including genuine zero days."""
    required = set(REQUIRED_COLUMNS)
    missing = sorted(required - set(incidents.columns))
    if missing:
        raise ValueError(f"Cannot build panel; missing columns: {missing}")

    first_date = pd.Timestamp(start_date or incidents["DateOfCall"].min()).normalize()
    last_date = pd.Timestamp(end_date or incidents["DateOfCall"].max()).normalize()
    if last_date < first_date:
        raise ValueError("Panel end date must not be earlier than its start date.")

    stations = sorted(incidents["IncidentStationGround"].dropna().unique())
    if not stations:
        raise ValueError("No station grounds are available for panel construction.")

    complete_index = pd.MultiIndex.from_product(
        [pd.date_range(first_date, last_date, freq="D"), stations],
        names=["date", "station_ground"],
    )

    total_counts = (
        incidents.groupby(["DateOfCall", "IncidentStationGround"])["IncidentNumber"]
        .nunique()
        .rename("daily_incidents")
    )
    group_counts = (
        incidents.dropna(subset=["IncidentGroup"])
        .groupby(["DateOfCall", "IncidentStationGround", "IncidentGroup"])[
            "IncidentNumber"
        ]
        .nunique()
        .unstack(fill_value=0)
    )

    panel = total_counts.reindex(complete_index, fill_value=0).to_frame()
    group_counts = group_counts.reindex(complete_index, fill_value=0)

    output_names = {
        "Fire": "fire_incidents",
        "False Alarm": "false_alarm_incidents",
        "Special Service": "special_service_incidents",
    }
    for source_name, output_name in output_names.items():
        panel[output_name] = (
            group_counts[source_name].astype("int64") if source_name in group_counts else 0
        )

    known_total = panel[list(output_names.values())].sum(axis=1)
    panel["other_incidents"] = panel["daily_incidents"] - known_total
    panel = panel.reset_index()

    count_columns = [
        "daily_incidents",
        "fire_incidents",
        "false_alarm_incidents",
        "special_service_incidents",
        "other_incidents",
    ]
    panel[count_columns] = panel[count_columns].astype("float64")

    # An absent date across the whole source is unknown, not a genuine London-wide
    # zero. Keeping it missing prevents false zero observations from entering lags.
    covered_dates = pd.DatetimeIndex(incidents["DateOfCall"].dropna().unique())
    source_gap_dates = pd.date_range(first_date, last_date, freq="D").difference(covered_dates)
    panel.loc[panel["date"].isin(source_gap_dates), count_columns] = pd.NA

    expected_rows = len(pd.date_range(first_date, last_date, freq="D")) * len(stations)
    if len(panel) != expected_rows:
        raise AssertionError("Daily panel is not a complete date by station-ground grid.")
    if panel.duplicated(["date", "station_ground"]).any():
        raise AssertionError("Daily panel keys must be unique.")
    if (panel[count_columns].dropna() < 0).any().any():
        raise AssertionError("Incident counts must not be negative.")

    return panel


def save_daily_panel(panel: pd.DataFrame, output_path: str | Path) -> Path:
    """Write the reproducible processed panel without changing the source files."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(destination, index=False)
    return destination

