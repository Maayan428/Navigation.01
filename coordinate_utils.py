"""
coordinate_utils.py
-------------------
WGS-84 coordinate conversions and GPS/UTC time handling.

All angles in radians unless suffixed _deg.
"""

import math
from datetime import datetime, timedelta, timezone

# ---------------------------------------------------------------------------
# WGS-84 ellipsoid constants
# ---------------------------------------------------------------------------
WGS84_A = 6_378_137.0              # semi-major axis (m)
WGS84_F = 1.0 / 298.257223563      # flattening
WGS84_B = WGS84_A * (1.0 - WGS84_F)           # semi-minor axis (m)
WGS84_E2 = 2.0 * WGS84_F - WGS84_F ** 2       # first eccentricity squared
WGS84_EP2 = WGS84_E2 / (1.0 - WGS84_E2)       # second eccentricity squared

# ---------------------------------------------------------------------------
# GPS time constants
# ---------------------------------------------------------------------------
GPS_EPOCH = datetime(1980, 1, 6, 0, 0, 0, tzinfo=timezone.utc)
# Leap seconds between GPS time and UTC (GPS ahead of UTC by this amount).
# Value 18 is valid from 2017-01-01.  Update if a new leap second is announced.
GPS_LEAP_SECONDS = 18


# ---------------------------------------------------------------------------
# ECEF <-> Geodetic
# ---------------------------------------------------------------------------

def ecef_to_geodetic(X: float, Y: float, Z: float) -> tuple[float, float, float]:
    """Convert ECEF (m) to geodetic (WGS-84).

    Uses Bowring's iterative method (4 iterations suffice for mm accuracy).

    Parameters
    ----------
    X, Y, Z : float
        ECEF coordinates in metres.

    Returns
    -------
    lat_rad : float
        Geodetic latitude in radians.
    lon_rad : float
        Geodetic longitude in radians.
    alt_m : float
        Ellipsoidal height in metres.
    """
    p = math.sqrt(X * X + Y * Y)           # distance from Z-axis
    lon = math.atan2(Y, X)

    # Bowring initial estimate
    theta = math.atan2(Z * WGS84_A, p * WGS84_B)

    lat = math.atan2(
        Z + WGS84_EP2 * WGS84_B * math.sin(theta) ** 3,
        p - WGS84_E2 * WGS84_A * math.cos(theta) ** 3,
    )

    for _ in range(5):
        sin_lat = math.sin(lat)
        cos_lat = math.cos(lat)
        N = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
        lat_new = math.atan2(Z + WGS84_E2 * N * sin_lat, p)
        if abs(lat_new - lat) < 1e-12:
            lat = lat_new
            break
        lat = lat_new

    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    N = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)

    if abs(cos_lat) > 1e-10:
        alt = p / cos_lat - N
    else:
        alt = abs(Z) / abs(sin_lat) - N * (1.0 - WGS84_E2)

    return lat, lon, alt


def geodetic_to_ecef(lat_rad: float, lon_rad: float, alt_m: float) -> tuple[float, float, float]:
    """Convert geodetic (WGS-84) to ECEF coordinates (m).

    Parameters
    ----------
    lat_rad : float  Geodetic latitude in radians.
    lon_rad : float  Geodetic longitude in radians.
    alt_m   : float  Ellipsoidal height in metres.

    Returns
    -------
    X, Y, Z : float  ECEF in metres.
    """
    sin_lat = math.sin(lat_rad)
    cos_lat = math.cos(lat_rad)
    sin_lon = math.sin(lon_rad)
    cos_lon = math.cos(lon_rad)

    N = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)

    X = (N + alt_m) * cos_lat * cos_lon
    Y = (N + alt_m) * cos_lat * sin_lon
    Z = (N * (1.0 - WGS84_E2) + alt_m) * sin_lat

    return X, Y, Z


# ---------------------------------------------------------------------------
# ECEF -> ENU
# ---------------------------------------------------------------------------

def ecef_to_enu(
    dX: float, dY: float, dZ: float,
    ref_lat: float, ref_lon: float,
) -> tuple[float, float, float]:
    """Rotate an ECEF difference vector into local East-North-Up (ENU).

    Parameters
    ----------
    dX, dY, dZ : float
        Difference vector in ECEF (target minus reference), metres.
    ref_lat : float  Reference point geodetic latitude (rad).
    ref_lon : float  Reference point geodetic longitude (rad).

    Returns
    -------
    e, n, u : float  ENU components (m).
    """
    sin_lat = math.sin(ref_lat)
    cos_lat = math.cos(ref_lat)
    sin_lon = math.sin(ref_lon)
    cos_lon = math.cos(ref_lon)

    # Rotation matrix rows (e, n, u)
    e = -sin_lon * dX + cos_lon * dY
    n = -sin_lat * cos_lon * dX - sin_lat * sin_lon * dY + cos_lat * dZ
    u =  cos_lat * cos_lon * dX + cos_lat * sin_lon * dY + sin_lat * dZ

    return e, n, u


def elevation_azimuth(
    rx_ecef: list[float],
    sv_ecef: list[float],
) -> tuple[float, float]:
    """Compute satellite elevation and azimuth angles from receiver position.

    Parameters
    ----------
    rx_ecef : sequence of 3 floats  Receiver ECEF (m).
    sv_ecef : sequence of 3 floats  Satellite ECEF (m).

    Returns
    -------
    el_rad : float  Elevation angle in radians (positive up).
    az_rad : float  Azimuth in radians, measured clockwise from North.
    """
    lat, lon, _ = ecef_to_geodetic(*rx_ecef)

    dX = sv_ecef[0] - rx_ecef[0]
    dY = sv_ecef[1] - rx_ecef[1]
    dZ = sv_ecef[2] - rx_ecef[2]

    e, n, u = ecef_to_enu(dX, dY, dZ, lat, lon)

    horiz = math.sqrt(e * e + n * n)
    el_rad = math.atan2(u, horiz)
    az_rad = math.atan2(e, n) % (2.0 * math.pi)

    return el_rad, az_rad


# ---------------------------------------------------------------------------
# GPS Time <-> UTC
# ---------------------------------------------------------------------------

def gps_to_utc(gps_week: int, gps_sow: float) -> datetime:
    """Convert GPS week + seconds-of-week to UTC datetime.

    Parameters
    ----------
    gps_week : int    GPS week number (continuous, not modulo 1024).
    gps_sow  : float  Seconds within the GPS week.

    Returns
    -------
    datetime  UTC datetime (timezone-aware).
    """
    gps_seconds_total = gps_week * 604800.0 + gps_sow
    utc_seconds = gps_seconds_total - GPS_LEAP_SECONDS
    return GPS_EPOCH + timedelta(seconds=utc_seconds)


def utc_to_gps(dt: datetime) -> tuple[int, float]:
    """Convert a UTC datetime to GPS week and seconds-of-week.

    Parameters
    ----------
    dt : datetime  UTC datetime (naive assumed UTC if no tzinfo).

    Returns
    -------
    gps_week : int
    gps_sow  : float
    """
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    delta = dt - GPS_EPOCH
    gps_total = delta.total_seconds() + GPS_LEAP_SECONDS
    gps_week = int(gps_total // 604800)
    gps_sow = gps_total % 604800.0
    return gps_week, gps_sow


def gps_sow_to_utc(gps_sow: float, ref_utc: datetime) -> datetime:
    """Return a UTC datetime for a GPS seconds-of-week value near ref_utc.

    Useful when only the seconds-of-week is known (e.g. from obs file epoch).

    Parameters
    ----------
    gps_sow  : float    GPS seconds of week.
    ref_utc  : datetime Reference UTC datetime (to resolve the week number).

    Returns
    -------
    datetime (UTC, timezone-aware).
    """
    gps_week, _ = utc_to_gps(ref_utc)
    return gps_to_utc(gps_week, gps_sow)
