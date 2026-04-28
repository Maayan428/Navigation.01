"""
velocity_solver.py
------------------
Receiver velocity estimation from GNSS Doppler measurements.

Method
------
The Doppler shift on the L1 carrier equals the range-rate between receiver
and satellite divided by the wavelength:

    D = -rdot / λ                (cycles/s, sign convention: positive → approaching)

Rearranging:
    rdot_obs = -λ × D            (range rate, m/s)

The range rate can be modelled as:

    rdot_model = (sv_vel - rx_vel) · û_los  +  c × Vclk

where û_los is the unit line-of-sight vector from receiver to satellite,
Vclk is the receiver frequency drift (m/s equivalent).

Building this for all visible satellites with valid Doppler gives a WLS system:

    [−û₁ᵀ  1]   [Vx]   [rdot_obs₁ − sv_vel₁ · û₁]
    [−û₂ᵀ  1] × [Vy] = [rdot_obs₂ − sv_vel₂ · û₂]
        ...      [Vz]           ...
                 [c·Vclk]

Solve:  [Vx, Vy, Vz, c·Vclk] = (HᵀWH)⁻¹ Hᵀ W b

References
----------
Misra & Enge, "Global Positioning System", 2nd ed., Section 4.5.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from satellite_position import C

# ---------------------------------------------------------------------------
# L1 carrier constants
# ---------------------------------------------------------------------------

L1_FREQ_HZ = 1_575_420_000.0          # GPS / Galileo L1 frequency (Hz)
L1_LAMBDA   = C / L1_FREQ_HZ          # L1 wavelength ≈ 0.19029 m

MIN_SATELLITES_VEL = 4                 # minimum satellites for velocity fix
MIN_ELEVATION_DEG  = 5.0


def solve_velocity(
    rx_ecef:       np.ndarray,          # receiver ECEF position [X, Y, Z] (m)
    sv_ecef:       dict[str, np.ndarray],   # svn → [X, Y, Z] satellite pos (m)
    sv_velocity:   dict[str, np.ndarray],   # svn → [Vx, Vy, Vz] satellite vel (m/s)
    doppler_obs:   dict[str, float],         # svn → D1C Doppler (Hz, receiver convention)
) -> tuple[Optional[np.ndarray], int]:
    """Solve for receiver ECEF velocity and clock drift using Doppler measurements.

    Parameters
    ----------
    rx_ecef     : ndarray  Receiver ECEF position [X, Y, Z] (m).
    sv_ecef     : dict     svn → satellite ECEF position (m).
    sv_velocity : dict     svn → satellite ECEF velocity (m/s).
    doppler_obs : dict     svn → D1C Doppler value (Hz).
                           Sign convention from RINEX: positive = satellite
                           moving towards receiver (frequency increase).

    Returns
    -------
    vel : ndarray [Vx, Vy, Vz, Vclk] in m/s (ECEF + clock-drift equivalent)
          or None if insufficient satellites.
    n_sv : int  Number of satellites used.
    """
    from coordinate_utils import elevation_azimuth

    common_svs = [
        svn for svn in doppler_obs
        if (not math.isnan(doppler_obs[svn])
            and svn in sv_ecef
            and svn in sv_velocity)
    ]

    H_rows = []
    b_rows = []
    W_diag = []

    for svn in common_svs:
        D1C    = doppler_obs[svn]
        sv_pos = sv_ecef[svn]
        sv_vel = sv_velocity[svn]

        # Elevation cut-off
        el_rad, _ = elevation_azimuth(rx_ecef.tolist(), sv_pos.tolist())
        if math.degrees(el_rad) < MIN_ELEVATION_DEG:
            continue

        # Unit line-of-sight vector (receiver → satellite)
        diff = sv_pos - rx_ecef
        rho  = np.linalg.norm(diff)
        if rho < 1000.0:
            continue
        los = diff / rho

        # Observed range rate:  rdot_obs = -λ × D
        # (positive Doppler in RINEX = satellite approaching = decreasing range)
        rdot_obs = -L1_LAMBDA * D1C

        # Satellite range rate contribution to the residual
        sv_rdot = float(np.dot(sv_vel, los))

        # Right-hand side: observed minus satellite contribution
        b = rdot_obs - sv_rdot

        # Design matrix row: [-los_x, -los_y, -los_z, 1]
        # (partials of rdot w.r.t. [Vx, Vy, Vz, c·Vclk])
        H_row = np.array([-los[0], -los[1], -los[2], 1.0])

        # Elevation weight
        w = math.sin(el_rad) ** 2

        H_rows.append(H_row)
        b_rows.append(b)
        W_diag.append(w)

    n_sv = len(H_rows)
    if n_sv < MIN_SATELLITES_VEL:
        return None, 0

    H = np.array(H_rows)   # N×4
    b = np.array(b_rows)   # N
    W = np.diag(W_diag)    # N×N

    HtW  = H.T @ W
    HtWH = HtW @ H

    try:
        vel = np.linalg.solve(HtWH, HtW @ b)
    except np.linalg.LinAlgError:
        return None, n_sv

    return vel, n_sv
