"""
satellite_position.py
---------------------
GPS / Galileo satellite position and velocity computation from broadcast ephemeris.

Algorithm: ICD-GPS-200 Table 20-IV (GPS) / Galileo OS SIS ICD (Galileo).
Both use identical Keplerian orbit mechanics with slightly different constants.

References
----------
IS-GPS-200N, Section 20.3.3.4.3.1 (Table 20-IV)
Galileo OS SIS ICD v2.1, Section 5.1.1
"""

from __future__ import annotations

import math

from rinex_parser import Ephemeris

# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------

C       = 299_792_458.0        # speed of light (m/s)
MU_GPS  = 3.986005e14          # Earth gravitational constant — GPS value (m³/s²)
MU_GAL  = 3.986004418e14       # Earth gravitational constant — Galileo value (m³/s²)
OMEGA_E = 7.2921151467e-5      # Earth rotation rate (rad/s)
F_REL   = -4.442807633e-10     # Relativistic correction coefficient (s / m^0.5)
PI      = math.pi


def _mu_for(constellation: str) -> float:
    """Return the gravitational constant for the given constellation."""
    return MU_GAL if constellation == "E" else MU_GPS


# ---------------------------------------------------------------------------
# Kepler's equation solver
# ---------------------------------------------------------------------------

def _solve_kepler(M: float, e: float, tol: float = 1e-12, max_iter: int = 50) -> float:
    """Solve Kepler's equation  M = E - e*sin(E)  for eccentric anomaly E.

    Uses Newton-Raphson iteration, which converges in ~5 steps for typical
    GPS/Galileo eccentricities (e < 0.02).

    Parameters
    ----------
    M   : float  Mean anomaly (radians).
    e   : float  Orbital eccentricity.
    tol : float  Convergence tolerance (radians).

    Returns
    -------
    E : float  Eccentric anomaly (radians).
    """
    # Initial estimate
    E = M + e * math.sin(M) * (1.0 + e * math.cos(M))

    for _ in range(max_iter):
        dE = (M - E + e * math.sin(E)) / (1.0 - e * math.cos(E))
        E += dE
        if abs(dE) < tol:
            break

    return E


# ---------------------------------------------------------------------------
# Main ephemeris computation
# ---------------------------------------------------------------------------

def compute_satellite_ecef(
    eph: Ephemeris,
    t_sv: float,
) -> tuple[float, float, float, float]:
    """Compute satellite ECEF position and clock correction from broadcast ephemeris.

    Follows IS-GPS-200 Table 20-IV step by step.  Earth rotation (Sagnac)
    is already incorporated through the GMST-based longitude of ascending node.

    Parameters
    ----------
    eph  : Ephemeris  Broadcast ephemeris record.
    t_sv : float      GPS seconds-of-week at signal reception (s).
                      The caller should apply the rough light-travel correction
                      (t_sv ≈ t_rx - pseudorange / c) before calling.

    Returns
    -------
    X, Y, Z : float   Satellite ECEF position (m), at signal transmission time.
    dT_sv   : float   Total satellite clock correction (s).
                      Apply as:  P_corr = P_obs - c * dT_sv
    """
    mu = _mu_for(eph.constellation)

    # ---- Semi-major axis ----
    A = eph.sqrt_A * eph.sqrt_A          # semi-major axis (m)

    # ---- Computed mean motion (rad/s) ----
    n0 = math.sqrt(mu / (A ** 3))

    # ---- Corrected mean motion ----
    n = n0 + eph.delta_n

    # ---- Time from ephemeris reference epoch ----
    tk = t_sv - eph.Toe
    # Handle week cross-over (±302400 s = half week)
    if tk > 302400.0:
        tk -= 604800.0
    elif tk < -302400.0:
        tk += 604800.0

    # ---- Mean anomaly ----
    Mk = eph.M0 + n * tk

    # ---- Eccentric anomaly (Newton-Raphson) ----
    Ek = _solve_kepler(Mk, eph.e)

    # ---- True anomaly ----
    sin_Ek = math.sin(Ek)
    cos_Ek = math.cos(Ek)
    sqrt_1_e2 = math.sqrt(1.0 - eph.e * eph.e)
    nu_k = math.atan2(sqrt_1_e2 * sin_Ek, cos_Ek - eph.e)

    # ---- Argument of latitude ----
    Phi_k = nu_k + eph.omega

    # ---- Second-harmonic corrections ----
    sin2Phi = math.sin(2.0 * Phi_k)
    cos2Phi = math.cos(2.0 * Phi_k)

    du = eph.Cus * sin2Phi + eph.Cuc * cos2Phi   # argument of latitude correction
    dr = eph.Crs * sin2Phi + eph.Crc * cos2Phi   # radius correction
    di = eph.Cis * sin2Phi + eph.Cic * cos2Phi   # inclination correction

    # ---- Corrected argument of latitude, radius, and inclination ----
    uk = Phi_k + du
    rk = A * (1.0 - eph.e * cos_Ek) + dr
    ik = eph.i0 + di + eph.IDOT * tk

    # ---- Position in orbital plane ----
    xk_prime = rk * math.cos(uk)
    yk_prime = rk * math.sin(uk)

    # ---- Corrected longitude of ascending node ----
    # OMEGA_E * Toe accounts for Earth's rotation during signal travel from epoch.
    OMEGA_k = (
        eph.OMEGA0
        + (eph.OMEGA_dot - OMEGA_E) * tk
        - OMEGA_E * eph.Toe
    )

    # ---- ECEF position ----
    cos_ik     = math.cos(ik)
    cos_OMEGA  = math.cos(OMEGA_k)
    sin_OMEGA  = math.sin(OMEGA_k)

    X = xk_prime * cos_OMEGA - yk_prime * cos_ik * sin_OMEGA
    Y = xk_prime * sin_OMEGA + yk_prime * cos_ik * cos_OMEGA
    Z = yk_prime * math.sin(ik)

    # ---- Satellite clock correction ----
    # Time from clock reference epoch
    dt_clock = t_sv - eph.toc_gps_sow
    if dt_clock > 302400.0:
        dt_clock -= 604800.0
    elif dt_clock < -302400.0:
        dt_clock += 604800.0

    # Relativistic correction: ΔtR = F × e × √A × sin(Ek)
    dT_rel = F_REL * eph.e * eph.sqrt_A * sin_Ek

    # Total clock correction (TGD already subtracted for single-frequency users)
    dT_sv = (
        eph.af0
        + eph.af1 * dt_clock
        + eph.af2 * dt_clock ** 2
        + dT_rel
        - eph.TGD
    )

    return X, Y, Z, dT_sv


def compute_satellite_velocity(
    eph: Ephemeris,
    t_sv: float,
    dt: float = 0.5,
) -> tuple[float, float, float]:
    """Compute satellite ECEF velocity by numerical differentiation.

    Uses central differences:  V = [pos(t+dt) - pos(t-dt)] / (2*dt)

    Parameters
    ----------
    eph  : Ephemeris  Broadcast ephemeris record.
    t_sv : float      GPS seconds-of-week (s).
    dt   : float      Half-interval for differencing (s).  Default 0.5 s.

    Returns
    -------
    Vx, Vy, Vz : float  Satellite velocity in ECEF (m/s).
    """
    X_plus,  Y_plus,  Z_plus,  _ = compute_satellite_ecef(eph, t_sv + dt)
    X_minus, Y_minus, Z_minus, _ = compute_satellite_ecef(eph, t_sv - dt)

    two_dt = 2.0 * dt
    Vx = (X_plus - X_minus) / two_dt
    Vy = (Y_plus - Y_minus) / two_dt
    Vz = (Z_plus - Z_minus) / two_dt

    return Vx, Vy, Vz
