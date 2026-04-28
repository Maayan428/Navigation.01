"""
main.py
-------
Orchestrates the full GNSS offline positioning pipeline:

  1. Parse RINEX 4.01 observation file  (Android raw measurements)
  2. Parse RINEX 3.x / 4.0 navigation file  (broadcast ephemeris)
  3. For each 1 Hz epoch:
       a. Compute satellite positions + clock corrections
       b. Solve receiver position  (WLS with Klobuchar + Hopfield corrections)
       c. Solve receiver velocity  (Doppler WLS)
       d. Convert ECEF → Geodetic
  4. Filter outliers  (position jump > 100 m)
  5. Export  path.kml  and  path.csv
  6. Print summary statistics

Usage
-----
  python main.py --obs data/<file>.26o --nav data/<file>.nav [--out-dir out/]

Dependencies (install first)
-----------------------------
  pip install -r requirements.txt
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

from coordinate_utils import ecef_to_geodetic, gps_to_utc
from export import SolutionRecord, export_csv, export_kml
from position_solver import compute_hdop, solve_position
from rinex_parser import Epoch, NavFileData, parse_nav_file, parse_obs_file, select_ephemeris
from satellite_position import C, compute_satellite_ecef, compute_satellite_velocity
from smoother import kalman_smooth, savgol_smooth
from velocity_solver import solve_velocity

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MAX_POSITION_JUMP_M = 10_000.0  # Epoch with position jump > this value is skipped
SUPPORTED_CONSTELLATIONS = ("G",)       # GPS only (Galileo has unresolved inter-system bias)
PSEUDORANGE_CODE  = "C1C"       # Primary pseudorange observation code
DOPPLER_CODE      = "D1C"       # Primary Doppler observation code


# ---------------------------------------------------------------------------
# Per-epoch processing
# ---------------------------------------------------------------------------

def _process_epoch(
    epoch: Epoch,
    nav:   NavFileData,
    prev_ecef: np.ndarray | None,
) -> tuple[SolutionRecord | None, np.ndarray | None]:
    """Process a single observation epoch.

    Parameters
    ----------
    epoch     : Epoch       Parsed observation epoch.
    nav       : NavFileData Parsed navigation data.
    prev_ecef : ndarray     Previous epoch ECEF position for outlier check.

    Returns
    -------
    record   : SolutionRecord or None  (None if epoch could not be solved).
    ecef_pos : ndarray or None         Receiver ECEF [X,Y,Z,cdt] for warm-start.
    """
    t_sow  = epoch.gps_sow
    t_week = epoch.gps_week

    sv_ecef_map:   dict[str, np.ndarray] = {}
    sv_clock_map:  dict[str, float]       = {}
    sv_vel_map:    dict[str, np.ndarray]  = {}
    pseudoranges:  dict[str, float]       = {}
    dopplers:      dict[str, float]       = {}

    # ---- Compute satellite positions for all visible SVs ----
    for svn, obs in epoch.obs.items():
        sys_char = svn[0].upper()
        if sys_char not in SUPPORTED_CONSTELLATIONS:
            continue

        P = obs.get(PSEUDORANGE_CODE, math.nan)
        if math.isnan(P) or P <= 0.0:
            continue

        # Find best ephemeris for this satellite at this epoch
        eph = select_ephemeris(nav, svn, t_sow, t_week)
        if eph is None:
            continue

        # Approximate signal travel time for transmit-time correction
        travel_time = P / C
        t_sv = t_sow - travel_time    # approximate transmit time (GPS sow)

        try:
            X, Y, Z, dT_sv = compute_satellite_ecef(eph, t_sv)
        except Exception:
            continue

        sv_ecef_map[svn]  = np.array([X, Y, Z])
        sv_clock_map[svn] = dT_sv
        pseudoranges[svn] = P

        # Doppler (may be NaN for some satellites)
        D = obs.get(DOPPLER_CODE, math.nan)
        dopplers[svn] = D

        # Satellite velocity for Doppler solver
        try:
            Vx, Vy, Vz = compute_satellite_velocity(eph, t_sv)
            sv_vel_map[svn] = np.array([Vx, Vy, Vz])
        except Exception:
            pass

    if not sv_ecef_map:
        return None, prev_ecef

    # ---- WLS position solver ----
    x0 = prev_ecef if prev_ecef is not None else None

    sol, H, residuals, n_sv = solve_position(
        sv_ecef=sv_ecef_map,
        sv_clock_corr=sv_clock_map,
        pseudoranges=pseudoranges,
        klobuchar_alpha=nav.klobuchar_alpha,
        klobuchar_beta=nav.klobuchar_beta,
        klobuchar_ok=nav.klobuchar_available,
        t_gps_sow=t_sow,
        x0=x0,
    )

    if sol is None:
        return None, prev_ecef

    rx_ecef = sol[0:3]
    cdt     = sol[3]

    # ---- Outlier filter ----
    if prev_ecef is not None:
        jump = np.linalg.norm(rx_ecef - prev_ecef[0:3])
        if jump > MAX_POSITION_JUMP_M:
            return None, prev_ecef   # reject; keep previous position as warm-start

    # ---- Convert ECEF → Geodetic ----
    lat_rad, lon_rad, alt_m = ecef_to_geodetic(rx_ecef[0], rx_ecef[1], rx_ecef[2])
    lat_deg = math.degrees(lat_rad)
    lon_deg = math.degrees(lon_rad)

    # ---- Velocity solver (Doppler) ----
    vx = vy = vz = 0.0
    speed = 0.0

    valid_dopplers = {svn: d for svn, d in dopplers.items()
                      if not math.isnan(d) and svn in sv_ecef_map and svn in sv_vel_map}

    if len(valid_dopplers) >= 4:
        vel_sol, _ = solve_velocity(
            rx_ecef=rx_ecef,
            sv_ecef=sv_ecef_map,
            sv_velocity=sv_vel_map,
            doppler_obs=valid_dopplers,
        )
        if vel_sol is not None:
            vx, vy, vz = float(vel_sol[0]), float(vel_sol[1]), float(vel_sol[2])
            # Approximate horizontal speed (2D norm of velocity vector)
            # For a rough estimate use ECEF speed; a proper ENU projection would be better
            speed = math.sqrt(vx * vx + vy * vy + vz * vz)

    # ---- HDOP ----
    hdop = compute_hdop(H) if H.shape[0] >= 4 else math.nan

    # ---- RMS residual for summary (stored on returned record) ----
    rms = float(np.sqrt(np.mean(residuals ** 2))) if residuals.size > 0 else math.nan

    record = SolutionRecord(
        utc_dt=epoch.utc_dt,
        latitude_deg=lat_deg,
        longitude_deg=lon_deg,
        altitude_m=alt_m,
        vx_mps=vx,
        vy_mps=vy,
        vz_mps=vz,
        speed_mps=speed,
        num_satellites=n_sv,
        hdop=hdop,
    )

    return record, sol   # return full 4-element state for warm-start


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    """Entry point for the GNSS offline positioning pipeline."""
    parser = argparse.ArgumentParser(
        description="Offline GNSS 1 Hz path computation from RINEX 4 files."
    )
    parser.add_argument("--obs", required=True,
                        help="Path to the RINEX 4.x observation file (.26o / .rnx)")
    parser.add_argument("--nav", required=True,
                        help="Path to the RINEX 3.x / 4.0 navigation file (.nav / .rnx)")
    parser.add_argument("--out-dir", default=".",
                        help="Output directory for output files (default: .)")
    parser.add_argument("--smooth", default=True, action=argparse.BooleanOptionalAction,
                        help="Apply Kalman + Savitzky-Golay smoothing (default: True)")
    args = parser.parse_args()

    obs_path = Path(args.obs)
    nav_path = Path(args.nav)
    out_dir  = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not obs_path.exists():
        print(f"ERROR: observation file not found: {obs_path}", file=sys.stderr)
        sys.exit(1)
    if not nav_path.exists():
        print(f"ERROR: navigation file not found: {nav_path}", file=sys.stderr)
        sys.exit(1)

    # ---- Parse files ----
    t0 = time.perf_counter()
    print(f"Parsing observation file: {obs_path}")
    epochs = parse_obs_file(obs_path)
    print(f"  → {len(epochs)} epochs parsed  ({time.perf_counter()-t0:.1f} s)")

    t1 = time.perf_counter()
    print(f"Parsing navigation file:  {nav_path}")
    nav = parse_nav_file(nav_path)
    n_eph = sum(len(v) for v in nav.ephemerides.values())
    print(f"  → {n_eph} ephemeris records  "
          f"({len(nav.ephemerides)} satellites)  "
          f"({time.perf_counter()-t1:.1f} s)")
    if nav.klobuchar_available:
        print(f"  → Klobuchar iono model available  "
              f"α={nav.klobuchar_alpha}  β={nav.klobuchar_beta}")
    else:
        print("  → WARNING: No Klobuchar parameters found — iono corrections disabled.")

    # ---- Process epochs ----
    print(f"\nProcessing {len(epochs)} epochs …")
    records: list[SolutionRecord] = []
    ecef_raw: list[np.ndarray] = []          # ECEF [X,Y,Z] per solved epoch
    rms_list: list[float] = []
    sat_counts: list[int] = []
    rejected = 0
    prev_ecef: np.ndarray | None = None

    t2 = time.perf_counter()
    for idx, epoch in enumerate(epochs):
        if (idx + 1) % 100 == 0 or idx == 0:
            pct = 100 * (idx + 1) / len(epochs)
            print(f"  [{pct:5.1f}%] epoch {idx+1}/{len(epochs)}  "
                  f"UTC={epoch.utc_dt.strftime('%H:%M:%S')}  "
                  f"SVs_raw={len(epoch.obs)}")

        record, prev_ecef = _process_epoch(epoch, nav, prev_ecef)

        if record is None:
            rejected += 1
            continue

        records.append(record)
        ecef_raw.append(prev_ecef[0:3].copy())   # prev_ecef is the new sol after success
        sat_counts.append(record.num_satellites)

    elapsed = time.perf_counter() - t2
    print(f"Processing complete in {elapsed:.1f} s")

    # ---- Export raw path ----
    print("\nExporting results …")
    export_kml(records, out_dir / "path_raw.kml")
    export_csv(records, out_dir / "path_raw.csv")

    # ---- Smoothing ----
    if args.smooth and len(records) >= 4:
        timestamps = [r.utc_dt.timestamp() for r in records]

        # --- Kalman filter (σ_acc tuned for vehicle; σ_pos for single-freq GPS) ---
        # Returns positions AND the KF velocity state (no noisy finite differences)
        smoothed_ecef, smooth_vels = kalman_smooth(ecef_raw, timestamps,
                                                   sigma_acc=3.0, sigma_pos=2.0)

        # Smooth the Doppler-derived speeds separately with SavGol for consistent output
        raw_speeds = [r.speed_mps for r in records]
        _, _, spd_sg = savgol_smooth(raw_speeds, raw_speeds, raw_speeds,
                                     window_length=11, polyorder=3)

        smooth_records: list[SolutionRecord] = []
        for rec, pos, spd in zip(records, smoothed_ecef, spd_sg):
            lat_r, lon_r, alt_r = ecef_to_geodetic(*pos)
            smooth_records.append(SolutionRecord(
                utc_dt=rec.utc_dt,
                latitude_deg=math.degrees(lat_r),
                longitude_deg=math.degrees(lon_r),
                altitude_m=alt_r,
                vx_mps=rec.vx_mps, vy_mps=rec.vy_mps, vz_mps=rec.vz_mps,
                speed_mps=max(0.0, spd),
                num_satellites=rec.num_satellites,
                hdop=rec.hdop,
            ))

        export_kml(smooth_records, out_dir / "path_smooth.kml")
        export_csv(smooth_records, out_dir / "path_smooth.csv")

        # --- Savitzky-Golay filter ---
        lats = [r.latitude_deg  for r in records]
        lons = [r.longitude_deg for r in records]
        alts = [r.altitude_m    for r in records]
        lat_sg, lon_sg, alt_sg = savgol_smooth(lats, lons, alts)

        savgol_records: list[SolutionRecord] = []
        for rec, lat, lon, alt in zip(records, lat_sg, lon_sg, alt_sg):
            savgol_records.append(SolutionRecord(
                utc_dt=rec.utc_dt,
                latitude_deg=lat, longitude_deg=lon, altitude_m=alt,
                vx_mps=rec.vx_mps, vy_mps=rec.vy_mps, vz_mps=rec.vz_mps,
                speed_mps=rec.speed_mps,
                num_satellites=rec.num_satellites,
                hdop=rec.hdop,
            ))

        export_kml(savgol_records, out_dir / "path_savgol.kml")
    else:
        smooth_records = records   # fallback: smoothed = raw

    # ---- Summary ----
    n_ok      = len(records)
    n_total   = len(epochs)
    mean_sats = float(np.mean(sat_counts)) if sat_counts else 0.0

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  Total epochs parsed  : {n_total}")
    print(f"  Epochs solved        : {n_ok}  ({100*n_ok/max(n_total,1):.1f} %)")
    print(f"  Epochs rejected      : {rejected}")
    print(f"  Mean satellites used : {mean_sats:.1f}")
    if records:
        hdops = [r.hdop for r in records if not math.isnan(r.hdop)]
        mean_hdop = float(np.mean(hdops)) if hdops else math.nan
        print(f"  Mean HDOP            : {mean_hdop:.2f}")
        lats = [r.latitude_deg  for r in records]
        lons = [r.longitude_deg for r in records]
        alts = [r.altitude_m    for r in records]
        print(f"  Latitude  range (raw): {min(lats):.6f}° … {max(lats):.6f}°")
        print(f"  Longitude range (raw): {min(lons):.6f}° … {max(lons):.6f}°")
        print(f"  Altitude  range (raw): {min(alts):.1f} m … {max(alts):.1f} m")
        if args.smooth and smooth_records is not records:
            s_alts = [r.altitude_m for r in smooth_records]
            s_spds = [r.speed_mps  for r in smooth_records]
            print(f"  Altitude range (KF)  : {min(s_alts):.1f} m … {max(s_alts):.1f} m")
            print(f"  Speed  range (smooth): {min(s_spds):.2f} … {max(s_spds):.2f} m/s")
            # 3-D and horizontal drift from raw
            drifts_3d = [np.linalg.norm(s - r)
                         for s, r in zip(smoothed_ecef, ecef_raw)]
            from coordinate_utils import ecef_to_enu
            h_drifts = []
            for i, (s, r) in enumerate(zip(smoothed_ecef, ecef_raw)):
                import math as _m
                lat0, lon0, _ = ecef_to_geodetic(*r)
                e, n, _ = ecef_to_enu(*(s - r), lat0, lon0)
                h_drifts.append(_m.sqrt(e*e + n*n))
            print(f"  Max 3-D drift KF→raw : {max(drifts_3d):.1f} m")
            print(f"  Max horiz drift KF→raw: {max(h_drifts):.1f} m")
    print("=" * 60)
    print(f"  Raw KML/CSV  : {(out_dir / 'path_raw.kml').resolve()}")
    if args.smooth and smooth_records is not records:
        print(f"  Smooth KML/CSV: {(out_dir / 'path_smooth.kml').resolve()}")
        print(f"  SavGol KML    : {(out_dir / 'path_savgol.kml').resolve()}")
    print("=" * 60)


if __name__ == "__main__":
    main()
