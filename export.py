"""
export.py
---------
Export the GNSS navigation solution to KML and CSV formats.

KML output
----------
* A single LineString tracing the full path (altitude mode: absolute).
* One Placemark point every `placemark_interval` seconds, labelled with
  UTC time and ground speed.

CSV output
----------
Columns: utc_time, latitude_deg, longitude_deg, altitude_m,
         vx_mps, vy_mps, vz_mps, speed_mps, num_satellites, hdop
"""

from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import pandas as pd


class SolutionRecord(NamedTuple):
    """One epoch of the navigation solution."""
    utc_dt:        datetime     # UTC datetime (timezone-aware)
    latitude_deg:  float        # WGS-84 geodetic latitude (degrees)
    longitude_deg: float        # WGS-84 geodetic longitude (degrees)
    altitude_m:    float        # Ellipsoidal height (metres)
    vx_mps:        float        # ECEF velocity X (m/s)
    vy_mps:        float        # ECEF velocity Y (m/s)
    vz_mps:        float        # ECEF velocity Z (m/s)
    speed_mps:     float        # Horizontal ground speed (m/s)
    num_satellites: int         # Number of satellites used in position fix
    hdop:          float        # Horizontal Dilution of Precision


def export_kml(records: list[SolutionRecord], output_path: str | Path,
               placemark_interval: int = 60) -> None:
    """Write a KML file with the GNSS path.

    Parameters
    ----------
    records            : list[SolutionRecord]  Navigation solution epochs.
    output_path        : str or Path           Destination .kml file path.
    placemark_interval : int                   Seconds between labelled Placemarks.
    """
    try:
        import simplekml
    except ImportError as exc:
        raise ImportError(
            "simplekml is required for KML export.  "
            "Install it with:  pip install simplekml"
        ) from exc

    if not records:
        print("  [export] No records to export — skipping KML.")
        return

    output_path = Path(output_path)
    kml = simplekml.Kml()

    # ---- LineString (full path) ----
    coords = [
        (r.longitude_deg, r.latitude_deg, r.altitude_m)
        for r in records
        if not (math.isnan(r.latitude_deg) or math.isnan(r.longitude_deg))
    ]

    if coords:
        ls = kml.newlinestring(name="GNSS Path")
        ls.coords = coords
        ls.altitudemode = simplekml.AltitudeMode.absolute
        ls.style.linestyle.color = simplekml.Color.cyan
        ls.style.linestyle.width = 3

    # ---- Placemarks every N seconds ----
    last_placemark_time: float | None = None

    for rec in records:
        if math.isnan(rec.latitude_deg) or math.isnan(rec.longitude_deg):
            continue

        t_sec = rec.utc_dt.timestamp()
        if last_placemark_time is None or (t_sec - last_placemark_time) >= placemark_interval:
            label = (
                f"{rec.utc_dt.strftime('%H:%M:%S')} UTC  "
                f"spd={rec.speed_mps:.1f} m/s  "
                f"alt={rec.altitude_m:.0f} m  "
                f"SVs={rec.num_satellites}"
            )
            pt = kml.newpoint(name=label, coords=[(rec.longitude_deg, rec.latitude_deg, rec.altitude_m)])
            pt.altitudemode = simplekml.AltitudeMode.absolute
            pt.style.iconstyle.scale = 0.7
            last_placemark_time = t_sec

    kml.save(str(output_path))
    print(f"  [export] KML written → {output_path}  ({len(coords)} points)")


def export_csv(records: list[SolutionRecord], output_path: str | Path) -> None:
    """Write a CSV file with the full navigation solution.

    Parameters
    ----------
    records     : list[SolutionRecord]  Navigation solution epochs.
    output_path : str or Path           Destination .csv file path.
    """
    if not records:
        print("  [export] No records to export — skipping CSV.")
        return

    output_path = Path(output_path)

    rows = []
    for rec in records:
        rows.append({
            "utc_time":       rec.utc_dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "latitude_deg":   round(rec.latitude_deg,  8),
            "longitude_deg":  round(rec.longitude_deg, 8),
            "altitude_m":     round(rec.altitude_m,    3),
            "vx_mps":         round(rec.vx_mps,        4),
            "vy_mps":         round(rec.vy_mps,        4),
            "vz_mps":         round(rec.vz_mps,        4),
            "speed_mps":      round(rec.speed_mps,     3),
            "num_satellites": rec.num_satellites,
            "hdop":           round(rec.hdop, 2) if not math.isnan(rec.hdop) else "",
        })

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    print(f"  [export] CSV written → {output_path}  ({len(df)} rows)")
