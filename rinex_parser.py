"""
rinex_parser.py
---------------
Parse RINEX 4.01 observation files and RINEX 3.x / 4.0 navigation files.

Observation file format (confirmed from actual data):
  - Header labels in columns 61-80 on each header line.
  - SYS / # / OBS TYPES  defines ordered observation codes per constellation.
  - Epoch marker:  > YYYY MM DD HH MM SS.SSSSSSS  flag  nSat
  - Satellite line: 3-char SVN (SYS + 2-digit PRN) then N × 16-char obs fields
    (14-char value + 2-char LLI/signal-strength flags).  Missing obs = spaces.

Navigation file (RINEX 3.x and 4.0 both supported):
  - RINEX 4.0 body records are preceded by  > EPH SVN MSGTYPE
  - RINEX 3.x starts records directly with the satellite ID + epoch line.
  - GPS LNAV:  1 header line + 7 broadcast-orbit lines (4 values each, %19.12E).
  - Galileo INAV/FNAV:  same layout, different field semantics.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from coordinate_utils import utc_to_gps, gps_to_utc, GPS_LEAP_SECONDS, GPS_EPOCH


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Epoch:
    """One observation epoch (1 Hz sample)."""
    utc_dt: datetime                              # UTC datetime (aware)
    gps_week: int                                 # GPS week number
    gps_sow: float                                # GPS seconds of week
    flag: int                                     # epoch flag (0 = OK)
    obs: dict[str, dict[str, float]] = field(default_factory=dict)
    # obs[svn][obs_code] = float value  (NaN if missing)


@dataclass
class Ephemeris:
    """Broadcast ephemeris block for one satellite at one epoch."""
    svn: str             # e.g. 'G01', 'E04'
    constellation: str   # 'G', 'E', 'R', 'C', 'J'
    prn: int             # satellite PRN number
    msg_type: str        # 'LNAV', 'INAV', 'FNAV', etc.

    # Clock parameters (toc in GPS seconds-of-week)
    toc_utc: datetime    # time of clock (UTC)
    toc_gps_sow: float   # GPS seconds of week for toc
    toc_gps_week: int
    af0: float = 0.0     # SV clock bias (s)
    af1: float = 0.0     # SV clock drift (s/s)
    af2: float = 0.0     # SV clock drift rate (s/s²)

    # Keplerian orbital elements
    IODE:      float = 0.0
    Crs:       float = 0.0   # Amplitude of sin correction to orbit radius (m)
    delta_n:   float = 0.0   # Mean motion difference (rad/s)
    M0:        float = 0.0   # Mean anomaly at reference time (rad)
    Cuc:       float = 0.0   # Amplitude of cos correction to argument of latitude (rad)
    e:         float = 0.0   # Eccentricity
    Cus:       float = 0.0   # Amplitude of sin correction to argument of latitude (rad)
    sqrt_A:    float = 0.0   # Square root of semi-major axis (m^0.5)
    Toe:       float = 0.0   # Reference time of ephemeris (GPS sow, s)
    Cic:       float = 0.0   # Amplitude of cos correction to inclination (rad)
    OMEGA0:    float = 0.0   # Longitude of ascending node at reference time (rad)
    Cis:       float = 0.0   # Amplitude of sin correction to inclination (rad)
    i0:        float = 0.0   # Inclination at reference time (rad)
    Crc:       float = 0.0   # Amplitude of cos correction to orbit radius (m)
    omega:     float = 0.0   # Argument of perigee (rad)
    OMEGA_dot: float = 0.0   # Rate of right ascension (rad/s)
    IDOT:      float = 0.0   # Rate of inclination (rad/s)
    gps_week:  int   = 0     # GPS week from nav message

    # Health / accuracy
    SV_accuracy: float = 0.0
    SV_health:   float = 0.0
    TGD:         float = 0.0   # Group delay (s) — used for single-freq correction
    IODC:        float = 0.0

    # Galileo extras (BGD replaces TGD)
    BGD_E5aE1: float = 0.0
    BGD_E5bE1: float = 0.0


@dataclass
class NavFileData:
    """Aggregated data from a navigation file."""
    ephemerides: dict[str, list[Ephemeris]]   # svn → list sorted by toc
    # Klobuchar (GPS) iono model coefficients — may be empty
    klobuchar_alpha: list[float] = field(default_factory=lambda: [0.0] * 4)
    klobuchar_beta:  list[float] = field(default_factory=lambda: [0.0] * 4)
    klobuchar_available: bool = False


# ---------------------------------------------------------------------------
# Observation file parser
# ---------------------------------------------------------------------------

def _parse_obs_header(lines: list[str]) -> tuple[dict[str, list[str]], dict[str, int], int]:
    """Parse the observation file header.

    Returns
    -------
    obs_types : dict  constellation_char → list of observation code strings
    glonass_slots : dict  svn → frequency slot number
    header_end_idx : int  index of the line *after* END OF HEADER
    """
    obs_types: dict[str, list[str]] = {}
    glonass_slots: dict[str, int] = {}
    header_end_idx = 0

    i = 0
    while i < len(lines):
        line = lines[i]
        label = line[60:].rstrip() if len(line) >= 60 else ""

        if "END OF HEADER" in label:
            header_end_idx = i + 1
            break

        if "SYS / # / OBS TYPES" in label:
            # May span multiple lines if > 13 obs types
            sys_char = line[0].upper()
            n_types = int(line[1:6].strip())
            codes: list[str] = []
            # Up to 13 codes fit on one line (cols 7..58 in 4-char fields)
            # But the actual file uses space-separated codes after col 6
            raw = line[6:60]
            codes.extend(raw.split())
            j = i + 1
            while len(codes) < n_types and j < len(lines):
                raw = lines[j][6:60]
                codes.extend(raw.split())
                j += 1
            obs_types[sys_char] = codes[:n_types]
            i = j
            continue

        if "GLONASS SLOT / FRQ #" in label:
            # Format: nSats  R## slot  R## slot ...  (up to 8 per line, may continue)
            content = line[3:60]
            tokens = content.split()
            k = 0
            while k + 1 < len(tokens):
                svn = tokens[k]
                slot = int(tokens[k + 1])
                glonass_slots[svn] = slot
                k += 2
            i += 1
            continue

        i += 1

    return obs_types, glonass_slots, header_end_idx


def parse_obs_file(path: str | Path) -> list[Epoch]:
    """Parse a RINEX 4.01 observation file into a list of Epoch objects.

    Parameters
    ----------
    path : str or Path
        Path to the .26o / .rnx observation file.

    Returns
    -------
    list[Epoch]  One entry per epoch in the file, in time order.
    """
    import math

    path = Path(path)
    with open(path, "r", encoding="ascii", errors="replace") as fh:
        lines = fh.readlines()

    obs_types, glonass_slots, data_start = _parse_obs_header(lines)

    epochs: list[Epoch] = []
    i = data_start

    while i < len(lines):
        line = lines[i]

        # Epoch record: starts with '>'
        if not line.startswith(">"):
            i += 1
            continue

        # Parse epoch header
        # > YYYY MM DD HH MM SS.SSSSSSS  flag  nSat [rx_clk_offs]
        try:
            year   = int(line[2:6])
            month  = int(line[7:9])
            day    = int(line[10:12])
            hour   = int(line[13:15])
            minute = int(line[16:18])
            second = float(line[19:29])
            flag   = int(line[29:32].strip()) if line[29:32].strip() else 0
            n_sat  = int(line[32:35].strip()) if line[32:35].strip() else 0
        except (ValueError, IndexError):
            i += 1
            continue

        # Build UTC datetime (the file header says TIME OF FIRST OBS is GPS;
        # the epoch timestamps in this file are also in GPS time — subtract leap secs)
        sec_int = int(second)
        microsec = int(round((second - sec_int) * 1e6))
        gps_dt = datetime(year, month, day, hour, minute, sec_int, microsec,
                          tzinfo=timezone.utc)
        # Epoch timestamps in this file are GPS time (header: TIME OF FIRST OBS GPS).
        # Compute GPS week/SOW directly — do NOT call utc_to_gps() which would
        # add leap seconds a second time.
        from datetime import timedelta
        _gps_total = (gps_dt - GPS_EPOCH).total_seconds()
        gps_week = int(_gps_total // 604800)
        gps_sow  = _gps_total % 604800.0
        utc_dt   = gps_dt - timedelta(seconds=GPS_LEAP_SECONDS)

        epoch = Epoch(
            utc_dt=utc_dt,
            gps_week=gps_week,
            gps_sow=gps_sow,
            flag=flag,
        )

        i += 1

        # Read n_sat satellite observation lines
        for _ in range(n_sat):
            if i >= len(lines):
                break
            sat_line = lines[i]
            i += 1

            if len(sat_line) < 3:
                continue

            svn = sat_line[0:3].strip()
            if not svn:
                continue

            sys_char = svn[0].upper()
            if sys_char not in obs_types:
                continue

            codes = obs_types[sys_char]
            obs_values: dict[str, float] = {}

            # Each observation is a 16-character field: 14 chars value + 2 flags
            obs_data = sat_line[3:]
            for idx, code in enumerate(codes):
                start = idx * 16
                end = start + 14
                chunk = obs_data[start:end] if len(obs_data) > start else ""
                chunk = chunk.strip()
                if chunk:
                    try:
                        obs_values[code] = float(chunk)
                    except ValueError:
                        obs_values[code] = math.nan
                else:
                    obs_values[code] = math.nan

            epoch.obs[svn] = obs_values

        epochs.append(epoch)

    return epochs


# ---------------------------------------------------------------------------
# Navigation file parser
# ---------------------------------------------------------------------------

def _parse_fortran_float(s: str) -> float:
    """Parse a Fortran-style scientific notation string (D/E exponent)."""
    s = s.strip().replace("D", "E").replace("d", "e")
    if not s:
        return 0.0
    try:
        return float(s)
    except ValueError:
        return 0.0


def _parse_nav_orbit_line(line: str) -> list[float]:
    """Parse one broadcast-orbit line (4 × 19-char Fortran fields, indented 4 spaces)."""
    values = []
    content = line[4:]  # skip 4-space indent
    for k in range(4):
        chunk = content[k * 19: k * 19 + 19]
        values.append(_parse_fortran_float(chunk))
    return values


def _parse_gps_nav_record(lines: list[str], start: int) -> tuple[Optional[Ephemeris], int]:
    """Parse one GPS LNAV record starting at `start`.

    Returns (Ephemeris, next_line_index) or (None, start+1) on failure.
    """
    # Line 0: SYS+PRN  YYYY MM DD HH MM SS  af0  af1  af2
    hdr = lines[start]
    try:
        svn = hdr[0:3].strip()
        if not svn:
            return None, start + 1
        prn = int(svn[1:])
        year   = int(hdr[4:8])
        month  = int(hdr[9:11])
        day    = int(hdr[12:14])
        hour   = int(hdr[15:17])
        minute = int(hdr[18:20])
        second = int(float(hdr[21:23]))
        toc_utc = datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc)
        af0 = _parse_fortran_float(hdr[23:42])
        af1 = _parse_fortran_float(hdr[42:61])
        af2 = _parse_fortran_float(hdr[61:80])
    except (ValueError, IndexError):
        return None, start + 1

    # 7 broadcast orbit lines follow
    orbit = []
    idx = start + 1
    while len(orbit) < 7 and idx < len(lines):
        line = lines[idx]
        # Skip lines that look like new record headers or EPH markers
        if line.startswith(">") or (len(line) > 3 and line[0].isalpha() and line[3] == " "):
            break
        orbit.append(_parse_nav_orbit_line(line))
        idx += 1

    if len(orbit) < 7:
        return None, idx

    # Map broadcast orbit lines to ephemeris fields (ICD-GPS-200 Table 20-IV)
    # Line 1: IODE  Crs  delta_n  M0
    # Line 2: Cuc   e    Cus      sqrt_A
    # Line 3: Toe   Cic  OMEGA0   Cis
    # Line 4: i0    Crc  omega    OMEGA_dot
    # Line 5: IDOT  codes_L2  GPS_week  L2_flag
    # Line 6: SV_accuracy  SV_health  TGD  IODC
    # Line 7: trans_time   fit_interval  (spare  spare)

    toc_gps_week, toc_gps_sow = utc_to_gps(toc_utc)
    gps_week_nav = int(orbit[4][2]) if orbit[4][2] else toc_gps_week

    eph = Ephemeris(
        svn=svn, constellation="G", prn=prn, msg_type="LNAV",
        toc_utc=toc_utc, toc_gps_sow=toc_gps_sow, toc_gps_week=toc_gps_week,
        af0=af0, af1=af1, af2=af2,
        IODE=orbit[0][0], Crs=orbit[0][1], delta_n=orbit[0][2], M0=orbit[0][3],
        Cuc=orbit[1][0], e=orbit[1][1], Cus=orbit[1][2], sqrt_A=orbit[1][3],
        Toe=orbit[2][0], Cic=orbit[2][1], OMEGA0=orbit[2][2], Cis=orbit[2][3],
        i0=orbit[3][0], Crc=orbit[3][1], omega=orbit[3][2], OMEGA_dot=orbit[3][3],
        IDOT=orbit[4][0], gps_week=gps_week_nav,
        SV_accuracy=orbit[5][0], SV_health=orbit[5][1], TGD=orbit[5][2], IODC=orbit[5][3],
    )
    return eph, idx


def _parse_galileo_nav_record(lines: list[str], start: int) -> tuple[Optional[Ephemeris], int]:
    """Parse one Galileo INAV/FNAV record starting at `start`.

    Galileo navigation messages have the same line structure as GPS LNAV
    but different field assignments.
    """
    hdr = lines[start]
    try:
        svn = hdr[0:3].strip()
        if not svn:
            return None, start + 1
        prn = int(svn[1:])
        year   = int(hdr[4:8])
        month  = int(hdr[9:11])
        day    = int(hdr[12:14])
        hour   = int(hdr[15:17])
        minute = int(hdr[18:20])
        second = int(float(hdr[21:23]))
        toc_utc = datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc)
        af0 = _parse_fortran_float(hdr[23:42])
        af1 = _parse_fortran_float(hdr[42:61])
        af2 = _parse_fortran_float(hdr[61:80])
    except (ValueError, IndexError):
        return None, start + 1

    orbit = []
    idx = start + 1
    while len(orbit) < 7 and idx < len(lines):
        line = lines[idx]
        if line.startswith(">") or (len(line) > 3 and line[0].isalpha() and line[3] == " "):
            break
        orbit.append(_parse_nav_orbit_line(line))
        idx += 1

    if len(orbit) < 7:
        return None, idx

    toc_gps_week, toc_gps_sow = utc_to_gps(toc_utc)
    gps_week_nav = int(orbit[4][2]) if orbit[4][2] else toc_gps_week

    # Galileo broadcast orbit line mapping (same line indices, different semantics):
    # Line 1: IODnav  Crs  delta_n  M0
    # Line 2: Cuc  e  Cus  sqrt_A
    # Line 3: Toe  Cic  OMEGA0  Cis
    # Line 4: i0  Crc  omega  OMEGA_dot
    # Line 5: IDOT  (spare)  GAL_week  (spare)
    # Line 6: SISA  SV_health  BGD_E5aE1  BGD_E5bE1
    # Line 7: trans_time  (spare spare spare)

    eph = Ephemeris(
        svn=svn, constellation="E", prn=prn, msg_type="INAV",
        toc_utc=toc_utc, toc_gps_sow=toc_gps_sow, toc_gps_week=toc_gps_week,
        af0=af0, af1=af1, af2=af2,
        IODE=orbit[0][0], Crs=orbit[0][1], delta_n=orbit[0][2], M0=orbit[0][3],
        Cuc=orbit[1][0], e=orbit[1][1], Cus=orbit[1][2], sqrt_A=orbit[1][3],
        Toe=orbit[2][0], Cic=orbit[2][1], OMEGA0=orbit[2][2], Cis=orbit[2][3],
        i0=orbit[3][0], Crc=orbit[3][1], omega=orbit[3][2], OMEGA_dot=orbit[3][3],
        IDOT=orbit[4][0], gps_week=gps_week_nav,
        SV_accuracy=orbit[5][0], SV_health=orbit[5][1],
        BGD_E5aE1=orbit[5][2], BGD_E5bE1=orbit[5][3],
        TGD=orbit[5][2],   # use BGD_E5aE1 as TGD for single-freq E1 users
    )
    return eph, idx


def _parse_klobuchar_line(line: str) -> list[float]:
    """Parse 4 Klobuchar coefficients from a header line.

    RINEX 2.x (ION ALPHA/BETA): values start at col 2, 12-char fields.
    RINEX 3.x (IONOSPHERIC CORR GPSA/GPSB): 4-char type ID + spaces,
      values start at col 5, 12-char fields.
    """
    # RINEX 3.x lines start with 'GPSA', 'GPSB', 'BDSA', etc. (4 uppercase chars)
    if len(line) > 4 and line[0:4].isupper() and line[0].isalpha():
        col0 = 5   # skip "GPSA " (5 chars)
    else:
        col0 = 2   # RINEX 2.x: 2 spaces then values
    coeffs = []
    for k in range(4):
        start = col0 + k * 12
        chunk = line[start: start + 12]
        coeffs.append(_parse_fortran_float(chunk))
    return coeffs


def parse_nav_file(path: str | Path) -> NavFileData:
    """Parse a RINEX 3.x or 4.0 navigation file.

    Supports GPS (LNAV) and Galileo (INAV/FNAV) constellations.
    Extracts Klobuchar ionospheric model coefficients from RINEX 3.x headers
    or from RINEX 4.0 IONOSPHERIC CORR records.

    Parameters
    ----------
    path : str or Path  Path to the navigation file.

    Returns
    -------
    NavFileData
    """
    path = Path(path)
    with open(path, "r", encoding="ascii", errors="replace") as fh:
        lines = fh.readlines()

    ephemerides: dict[str, list[Ephemeris]] = {}
    klobuchar_alpha = [0.0] * 4
    klobuchar_beta  = [0.0] * 4
    klobuchar_available = False

    # ---- Parse header ----
    header_end = 0
    i = 0
    while i < len(lines):
        line = lines[i]
        label = line[60:].rstrip() if len(line) >= 60 else ""

        if "END OF HEADER" in label:
            header_end = i + 1
            break

        # RINEX 3.x Klobuchar parameters
        if "ION ALPHA" in label or "IONOSPHERIC CORR" in label and "GPSA" in line[:20]:
            klobuchar_alpha = _parse_klobuchar_line(line)
            klobuchar_available = True

        elif "ION BETA" in label or "IONOSPHERIC CORR" in label and "GPSB" in line[:20]:
            klobuchar_beta = _parse_klobuchar_line(line)

        i += 1

    # ---- Parse body ----
    i = header_end
    current_msg_type = "LNAV"   # default for mixed nav without > EPH markers

    while i < len(lines):
        line = lines[i]

        # RINEX 4.0 record separator: > EPH G01 LNAV
        if line.startswith(">"):
            parts = line.split()
            if len(parts) >= 2 and parts[1] == "EPH":
                # Extract message type if present
                current_msg_type = parts[3] if len(parts) >= 4 else "LNAV"
                i += 1
                continue
            # RINEX 4.0 IONOSPHERIC CORR in body
            if len(parts) >= 2 and parts[1] == "IONOSPHERIC":
                # > IONOSPHERIC CORR GPSA/GPSB
                i += 1
                if i < len(lines):
                    iono_line = lines[i]
                    iono_parts = iono_line.split()
                    if "GPSA" in iono_line[:20]:
                        try:
                            klobuchar_alpha = [float(x) for x in iono_parts[1:5]]
                            klobuchar_available = True
                        except (ValueError, IndexError):
                            pass
                    elif "GPSB" in iono_line[:20]:
                        try:
                            klobuchar_beta = [float(x) for x in iono_parts[1:5]]
                        except (ValueError, IndexError):
                            pass
                i += 1
                continue
            i += 1
            continue

        # Check if this is the start of a navigation record (satellite ID in cols 0-2)
        if len(line) < 3:
            i += 1
            continue

        sys_char = line[0].upper()
        if sys_char not in ("G", "E", "R", "C", "J") or not line[1:3].strip().isdigit():
            i += 1
            continue

        if sys_char == "G":
            eph, i = _parse_gps_nav_record(lines, i)
        elif sys_char == "E":
            eph, i = _parse_galileo_nav_record(lines, i)
        else:
            # GLONASS / BeiDou / QZSS: skip for now
            i += 1
            continue

        if eph is not None:
            if current_msg_type in ("CNAV", "CNV2"):
                # Skip Civil Navigation messages (different parameters)
                continue
            ephemerides.setdefault(eph.svn, []).append(eph)

    # Sort each satellite's ephemerides by toc
    for svn in ephemerides:
        ephemerides[svn].sort(key=lambda e: e.toc_gps_sow + e.toc_gps_week * 604800.0)

    return NavFileData(
        ephemerides=ephemerides,
        klobuchar_alpha=klobuchar_alpha,
        klobuchar_beta=klobuchar_beta,
        klobuchar_available=klobuchar_available,
    )


def select_ephemeris(nav: NavFileData, svn: str, t_gps_sow: float,
                     t_gps_week: int, max_age_s: float = 7200.0) -> Optional[Ephemeris]:
    """Find the best-fit ephemeris for satellite `svn` at the given GPS time.

    Selects the ephemeris with the smallest |t - toc| within `max_age_s`.

    Parameters
    ----------
    nav         : NavFileData  Parsed navigation data.
    svn         : str          Satellite identifier (e.g. 'G03').
    t_gps_sow   : float        GPS seconds of week for the desired time.
    t_gps_week  : int          GPS week number.
    max_age_s   : float        Maximum acceptable |t - toc| in seconds.

    Returns
    -------
    Ephemeris or None if no suitable block found.
    """
    if svn not in nav.ephemerides:
        return None

    t_abs = t_gps_week * 604800.0 + t_gps_sow

    best: Optional[Ephemeris] = None
    best_dt = float("inf")

    for eph in nav.ephemerides[svn]:
        toc_abs = eph.toc_gps_week * 604800.0 + eph.toc_gps_sow
        dt = abs(t_abs - toc_abs)
        if dt < best_dt and dt <= max_age_s:
            best_dt = dt
            best = eph

    return best
