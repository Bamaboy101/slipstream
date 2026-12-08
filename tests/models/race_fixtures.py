from __future__ import annotations

import pandas as pd

from slipstream.data.openf1_timing import TimingRace


def _race(lap_count: int = 60) -> TimingRace:
    start = pd.Timestamp("2025-03-16T04:00:00Z")
    rows = []
    for driver_number, duration in ((1, 90.0), (2, 95.0)):
        for lap_number in range(1, lap_count + 1):
            rows.append(
                {
                    "driver_number": driver_number,
                    "lap_number": lap_number,
                    "lap_start": start + pd.to_timedelta((lap_number - 1) * duration, unit="s"),
                    "lap_duration": duration,
                    "is_pit_out_lap": False,
                }
            )
    finish = start + pd.to_timedelta(lap_count * 90, unit="s")
    return TimingRace(
        year=2025,
        round=1,
        event_name="Test Grand Prix",
        location="Test Circuit",
        session_key=1234,
        scheduled_laps=lap_count,
        scheduled_start=start,
        actual_start=start,
        actual_finish=finish,
        gmt_offset="+03:00",
        laps=pd.DataFrame(rows).astype({"lap_start": "datetime64[ns, UTC]"}),
        positions=pd.DataFrame(
            {"driver_number": [1, 2], "position": [1, 2], "date": [start, start]}
        ).astype({"date": "datetime64[ns, UTC]"}),
        race_control=pd.DataFrame(
            {
                "date": [start, finish],
                "lap_number": [1, lap_count],
                "category": ["SessionStatus", "Flag"],
                "flag": [None, "CHEQUERED"],
                "scope": [None, "Track"],
                "message": ["SESSION STARTED", "CHEQUERED FLAG"],
            }
        ).astype({"date": "datetime64[ns, UTC]"}),
    )
