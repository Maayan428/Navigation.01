"""
position_solver.py
------------------
Iterative Weighted Least-Squares (WLS) receiver position solver.

Pipeline per epoch
------------------
1. For each satellite, compute ECEF position + clock correction.
2. Apply pseudorange corrections:
   - Satellite clock correction
   - Klobuchar ionospheric delay (if Klobuchar coefficients are available)
   - Hopfield tropospheric delay
3. Build linearised design matrix H (N×4) and residual vector δρ.
4. Solve:  δx = (HᵀWH)⁻¹ Hᵀ W δρ   with elevation-angle-based weights.
5. Iterate until ‖δx[0:3]‖ < 1 mm (or max iterations reached).

References
----------
Misra & Enge, "Global Positioning System", 2nd ed., Chapter 4.
Klobuchar ionosphere model: IS-GPS-200 Section 20.3.3.5.2.5.
Hopfield troposphere model: Hopfield (1969) as simplified in Leick (2004).
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from coordinate_utils import ecef_to_geodetic, elevation_azimuth
from satellite_position import C

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MIN_ELEVATION_DEG = 5.0           # satellites below this angle are rejected
MIN_SATELLITES    = 4             # minimum SVs required for a position fix
MAX_ITERATIONS    = 15            # WLS convergence limit
CONVERGENCE_M     = 1e-4          # position correction threshold (m)

# Standard atmosphere (used when receiver altitude is unavailable for tropo)
_TROPO_P0 = 1013.25               # surface pressure (hPa)
_TROPO_T0 = 288.15                # surface temperature (K)


# ---------------------------------------------------------------------------
# Klobuchar ionospheric correction
# ---------------------------------------------------------------------------

def klobuchar(
    alpha: list[float],
    beta:  list[float],
    lat_u:  float,
    lon_u:  float,
    el_rad: float,
    az_rad: float,
    t_gps:  float,
) -> float:
    """Compute ionospheric delay (metres) using the Klobuchar broadcast model.

    Parameters
    ----------
    alpha  : list of 4 floats  Amplitude polynomial coefficients (s / semi-circle^i).
    beta   : list of 4 floats  Period polynomial coefficients   (s / semi-circle^i).
    lat_u  : float             Receiver geodetic latitude (radians).
    lon_u  : float             Receiver geodetic longitude (radians).
    el_rad : float             Satellite elevation angle (radians).
    az_rad : float             Satellite azimuth angle  (radians).
    t_gps  : float             GPS time of week (seconds).

    Returns
    -------
    iono_delay_m : float  One-way L1 ionospheric delay (metres, always ≥ 0).
    """
    # Convert to semi-circles (Klobuchar model uses semi-circles)
    lat_sc = lat_u / math.pi
    lon_sc = lon_u / math.pi
    el_sc  = el_rad / math.pi    # elevation in semi-circles

    # Earth-centred angle (semi-circles)
    psi = 0.0137 / (el_sc + 0.11) - 0.022

    # Ionospheric pierce-point latitude (semi-circles), clamped ±0.416
    phi_i = lat_sc + psi * math.cos(az_rad)
    phi_i = max(-0.416, min(0.416, phi_i))

    # Ionospheric pierce-point longitude (semi-circles)
    lambda_i = lon_sc + psi * math.sin(az_rad) / math.cos(phi_i * math.pi)

    # Geomagnetic latitude of pierce point (semi-circles)
    phi_m = phi_i + 0.064 * math.cos((lambda_i - 1.617) * math.pi)

    # Local time at pierce point (seconds, wrapped to [0, 86400))
    t = 4.32e4 * lambda_i + t_gps
    t = t % 86400.0
    if t < 0:
        t += 86400.0

    # Amplitude of ionospheric delay (seconds)
    phi_m_pow = phi_m
    A = sum(alpha[n] * phi_m_pow ** n for n in range(4))
    A = max(0.0, A)

    # Period of ionospheric delay (seconds)
    phi_m_pow = phi_m
    P = sum(beta[n] * phi_m_pow ** n for n in range(4))
    P = max(72000.0, P)

    # Phase (radians)
    x = 2.0 * math.pi * (t - 50400.0) / P

    # Vertical delay (seconds)
    if abs(x) < 1.57:
        F_v = 5.0e-9 + A * (1.0 - x * x / 2.0 + x ** 4 / 24.0)
    else:
        F_v = 5.0e-9

    # Obliquity (slant) factor
    F_obl = 1.0 + 16.0 * (0.53 - el_sc) ** 3

    # One-way L1 delay (metres)
    iono_delay_m = C * F_v * F_obl
    return max(0.0, iono_delay_m)


# ---------------------------------------------------------------------------
# Hopfield tropospheric correction
# ---------------------------------------------------------------------------

def hopfield_tropo(alt_m: float, el_rad: float) -> float:
    """Estimate tropospheric delay (metres) using the simplified Hopfield model.

    Uses standard atmosphere values; no meteorological measurements needed.

    Parameters
    ----------
    alt_m  : float  Receiver altitude above ellipsoid (m).  Use 0 if unknown.
    el_rad : float  Satellite elevation angle (radians).

    Returns
    -------
    tropo_delay_m : float  One-way tropospheric delay (metres, always ≥ 0).
    """
    T = _TROPO_T0          # temperature (K)
    P = _TROPO_P0          # pressure (hPa)
    e_hum = 11.691         # partial water-vapour pressure (hPa), ~50 % humidity

    # Dry and wet scale heights (m)
    hd = 40_136.0 + 148.72 * (T - 273.15)
    hw = 11_000.0

    # Dry and wet zenith delays (m)
    Nd = 77.64e-6 * P / T
    Nw = (3.73e5 * e_hum) / (T * T) * 1e-6   # convert N-units to dimensionless

    # Mapping function (simple 1/sin(el) for elevation > 5°)
    sin_el = math.sin(el_rad)
    if sin_el < 1e-3:
        sin_el = 1e-3

    # Hopfield quartic profile: integral from alt_m to h_top gives (h-alt)/5
    tropo_dry = Nd * (hd - alt_m) / sin_el / 5.0
    tropo_wet = Nw * hw / sin_el / 5.0

    return max(0.0, tropo_dry + tropo_wet)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def _unit_los(rx: np.ndarray, sv: np.ndarray) -> np.ndarray:
    """Unit vector from receiver to satellite."""
    diff = sv - rx
    norm = np.linalg.norm(diff)
    if norm < 1e-3:
        return np.zeros(3)
    return diff / norm


# ---------------------------------------------------------------------------
# WLS position solver
# ---------------------------------------------------------------------------

def solve_position(
    sv_ecef:        dict[str, np.ndarray],   # svn → [X, Y, Z]
    sv_clock_corr:  dict[str, float],         # svn → dT_sv (s)
    pseudoranges:   dict[str, float],         # svn → raw pseudorange (m)
    klobuchar_alpha: list[float],
    klobuchar_beta:  list[float],
    klobuchar_ok:   bool,
    t_gps_sow:      float,
    x0:             Optional[np.ndarray] = None,
) -> tuple[Optional[np.ndarray], np.ndarray, np.ndarray, int]:
    """Iterative WLS receiver position and clock bias solver.

    Parameters
    ----------
    sv_ecef          : dict  svn → satellite ECEF position array (m).
    sv_clock_corr    : dict  svn → satellite clock correction (s).
    pseudoranges     : dict  svn → raw pseudorange C1C (m).
    klobuchar_alpha  : list  Klobuchar alpha coefficients.
    klobuchar_beta   : list  Klobuchar beta coefficients.
    klobuchar_ok     : bool  Whether Klobuchar parameters are valid.
    t_gps_sow        : float GPS seconds of week.
    x0               : ndarray or None  Initial estimate [X, Y, Z, cdt].
                       If None, uses Earth's centre [0,0,0,0].

    Returns
    -------
    x_ecef   : ndarray [X, Y, Z, cdt] or None if < MIN_SATELLITES visible.
    H        : ndarray  Final design matrix (N×4).
    residuals: ndarray  Final pseudorange residuals (N,).
    n_sv     : int      Number of satellites used.
    """
    # Initial state.  Starting from [0,0,0] (Earth's centre) causes the WLS to
    # absorb the ~3 560 km "pseudorange − geometric_range" gap into a huge
    # negative clock bias instead of finding the true spatial position — a
    # degenerate local minimum.  Instead, project the mean satellite position
    # onto Earth's surface to get a rough initial receiver location; this is
    # typically within a few thousand km of the truth and the WLS converges
    # reliably from there.
    if x0 is None or np.any(np.isnan(x0)):
        sv_positions = list(sv_ecef.values())
        if sv_positions:
            mean_sv = np.mean(sv_positions, axis=0)
            n = np.linalg.norm(mean_sv)
            x = np.zeros(4)
            if n > 1e3:
                x[0:3] = mean_sv / n * 6_371_000.0   # point on Earth's surface
        else:
            x = np.zeros(4)
    else:
        x = x0.copy()

    # Common SVs: must have valid pseudorange and satellite position
    common_svs = [
        svn for svn in pseudoranges
        if (not math.isnan(pseudoranges[svn])
            and svn in sv_ecef
            and svn in sv_clock_corr)
    ]

    if len(common_svs) < MIN_SATELLITES:
        return None, np.empty((0, 4)), np.empty(0), 0

    H_final = np.empty((0, 4))
    res_final = np.empty(0)

    for iteration in range(MAX_ITERATIONS):
        # Approximate receiver geodetic position for corrections
        if np.linalg.norm(x[0:3]) > 1000.0:
            lat_rx, lon_rx, alt_rx = ecef_to_geodetic(x[0], x[1], x[2])
        else:
            # Earth centre guess: use equatorial defaults for iono/tropo
            lat_rx, lon_rx, alt_rx = 0.0, 0.0, 0.0

        H_rows  = []
        dP_rows = []
        W_diag  = []
        used_svs = []

        for svn in common_svs:
            P_obs = pseudoranges[svn]
            sv_pos = sv_ecef[svn]
            dT_sv  = sv_clock_corr[svn]

            # Geometric range from current estimate to satellite
            diff = sv_pos - x[0:3]
            rho = np.linalg.norm(diff)
            if rho < 1000.0:
                continue   # satellite too close (numerical guard)

            # Elevation angle
            el_rad, az_rad = elevation_azimuth(x[0:3].tolist(), sv_pos.tolist())
            # Skip elevation mask while the position estimate is still near
            # Earth's centre (‖x‖ < 6 000 km).  Applying it from [0,0,0]
            # causes wrong satellites to be rejected and the solver to diverge.
            if (np.linalg.norm(x[0:3]) > 6_000_000.0
                    and math.degrees(el_rad) < MIN_ELEVATION_DEG):
                continue

            # --- Pseudorange corrections ---
            # Satellite clock correction: the satellite clock error dT_sv > 0
            # means the satellite is FAST (ahead of GPS time), which makes the
            # apparent pseudorange SHORTER than the true range.
            # Correct by adding:  P_corr = P_obs + c * dT_sv
            # (std of clock-bias residuals drops from ~765 km to ~21 km)
            P_corr = P_obs + C * dT_sv

            # Ionospheric correction (L1 single-frequency)
            if klobuchar_ok and np.linalg.norm(x[0:3]) > 1000.0:
                iono = klobuchar(
                    klobuchar_alpha, klobuchar_beta,
                    lat_rx, lon_rx, el_rad, az_rad, t_gps_sow,
                )
                P_corr -= iono

            # Tropospheric correction
            tropo = hopfield_tropo(alt_rx, el_rad)
            P_corr -= tropo

            # --- Design matrix row ---
            los = diff / rho   # unit vector satellite→receiver (actually rx→sv)
            # H row:  [-ux, -uy, -uz, 1]   (partials of rho w.r.t. [X,Y,Z,cdt])
            H_row = np.array([-los[0], -los[1], -los[2], 1.0])

            # --- Residual ---
            dP = P_corr - (rho + x[3])

            # Elevation-based weight:  w = sin²(el)
            w = math.sin(el_rad) ** 2

            H_rows.append(H_row)
            dP_rows.append(dP)
            W_diag.append(w)
            used_svs.append(svn)

        n_sv = len(used_svs)
        if n_sv < MIN_SATELLITES:
            return None, np.empty((0, 4)), np.empty(0), 0

        H   = np.array(H_rows)             # N×4
        dP  = np.array(dP_rows)            # N
        W   = np.diag(W_diag)              # N×N diagonal weight matrix

        # WLS solution: δx = (HᵀWH)⁻¹ Hᵀ W δρ
        HtW  = H.T @ W                     # 4×N
        HtWH = HtW @ H                     # 4×4
        try:
            dx = np.linalg.solve(HtWH, HtW @ dP)
        except np.linalg.LinAlgError:
            return None, H, dP, n_sv

        x += dx
        H_final  = H
        res_final = dP

        # Convergence check (position components only)
        if np.linalg.norm(dx[0:3]) < CONVERGENCE_M:
            break

    return x, H_final, res_final, n_sv


def compute_hdop(H: np.ndarray) -> float:
    """Compute Horizontal Dilution of Precision from the design matrix.

    Parameters
    ----------
    H : ndarray  Design matrix (N×4) from WLS solution.

    Returns
    -------
    hdop : float  HDOP value (dimensionless).  Returns NaN if singular.
    """
    try:
        HtH_inv = np.linalg.inv(H.T @ H)
        # Diagonal elements 0, 1 correspond to X, Y in ECEF;
        # their sum approximates horizontal precision for rough HDOP.
        hdop = math.sqrt(HtH_inv[0, 0] + HtH_inv[1, 1])
        return hdop
    except np.linalg.LinAlgError:
        return float("nan")
