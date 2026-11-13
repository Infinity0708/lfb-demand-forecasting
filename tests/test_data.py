import pandas as pd

from lfb_demand.data import build_daily_panel


def test_build_daily_panel_includes_zero_incident_days() -> None:
    incidents = pd.DataFrame(
        {
            "IncidentNumber": ["A", "B", "C"],
            "DateOfCall": pd.to_datetime(["2022-01-01", "2022-01-03", "2022-01-02"]),
            "IncidentGroup": ["Fire", "False Alarm", "Special Service"],
            "IncidentStationGround": ["Alpha", "Alpha", "Beta"],
        }
    )

    panel = build_daily_panel(incidents, start_date="2022-01-01", end_date="2022-01-03")

    assert len(panel) == 6
    alpha_day_two = panel.loc[
        panel["date"].eq(pd.Timestamp("2022-01-02"))
        & panel["station_ground"].eq("Alpha")
    ].iloc[0]
    assert alpha_day_two["daily_incidents"] == 0
    assert alpha_day_two["fire_incidents"] == 0


def test_daily_panel_counts_unique_incidents() -> None:
    incidents = pd.DataFrame(
        {
            "IncidentNumber": ["A", "A", "B"],
            "DateOfCall": pd.to_datetime(["2022-01-01"] * 3),
            "IncidentGroup": ["Fire", "Fire", "False Alarm"],
            "IncidentStationGround": ["Alpha"] * 3,
        }
    )

    panel = build_daily_panel(incidents)

    assert panel.loc[0, "daily_incidents"] == 2
    assert panel.loc[0, "fire_incidents"] == 1
    assert panel.loc[0, "false_alarm_incidents"] == 1

