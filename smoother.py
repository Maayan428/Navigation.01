"""
smoother.py
-----------
Kinematic smoothing for GNSS trajectories.

Method 1: Constant-velocity Kalman Filter in ECEF coordinates.
    State vector: [x, y, z, vx, vy, vz]
    Handles 1 Hz data; tuned for pedestrian/vehicle motion.

Method 2: Savitzky-Golay filter applied to geodetic coordinates.
    Uses scipy.signal.savgol_filter with configurable window and polynomial order.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Method 1: Constant-velocity Kalman Filter
# ---------------------------------------------------------------------------

def kalman_smooth(
    ecef_positions: list[np.ndarray],
    timestamps:     list[float],
    sigma_acc:      float = 0.5,
    sigma_pos:      float = 5.0,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Smooth ECEF positions with a constant-velocity Kalman filter.

    State vector: x = [X, Y, Z, Vx, Vy, Vz]

    Matrices
    --------
    F (6×6) : state transition — integrates velocity into position over dt.
    H (3×6) : observation — extracts [X, Y, Z] from the state.
    Q (6×6) : process noise — constant-velocity model with acceleration std σ_acc.
    R (3×3) : measurement noise — diagonal, variance = σ_pos².
    P (6×6) : state covariance — initialised to 100·I.

    Parameters
    ----------
    ecef_positions : list of ndarray [X, Y, Z]  Raw ECEF positions (m).
    timestamps     : list of float              UTC epoch timestamps (seconds).
    sigma_acc      : float   Acceleration noise std (m/s²).  0.5 suits walking/car.
    sigma_pos      : float   Measurement position noise std (m).  5.0 for single-freq GPS.

    Returns
    -------
    positions  : list of ndarray [X, Y, Z]   Smoothed ECEF positions.
    velocities : list of ndarray [Vx, Vy, Vz] Smoothed ECEF velocities (m/s),
                 taken directly from the KF velocity state — no noisy differencing.
    """
    n = len(ecef_positions)
    if n < 2:
        return ([p.copy() for p in ecef_positions],
                [np.zeros(3) for _ in ecef_positions])

    # --- Fixed matrices ---
    # Observation: maps state → [X, Y, Z]
    H = np.zeros((3, 6))
    H[0, 0] = H[1, 1] = H[2, 2] = 1.0

    # Measurement noise covariance
    R = np.eye(3) * (sigma_pos ** 2)

    # --- Initialise state from first two epochs ---
    p0  = ecef_positions[0].astype(float)
    dt0 = max(timestamps[1] - timestamps[0], 1e-3)
    v0  = (ecef_positions[1].astype(float) - p0) / dt0

    x = np.concatenate([p0, v0])   # [6]
    P = np.eye(6) * 100.0           # initial covariance
    I6 = np.eye(6)

    smoothed_pos: list[np.ndarray] = []
    smoothed_vel: list[np.ndarray] = []

    for i in range(n):
        # --- Time step ---
        if i == 0:
            dt = timestamps[1] - timestamps[0] if n > 1 else 1.0
        else:
            dt = timestamps[i] - timestamps[i - 1]
        dt = max(dt, 1e-3)   # guard against duplicate timestamps

        # --- State transition matrix F ---
        F = np.eye(6)
        F[0, 3] = F[1, 4] = F[2, 5] = dt

        # --- Process noise Q (discrete constant-velocity model) ---
        dt2, dt3, dt4 = dt ** 2, dt ** 3, dt ** 4
        q = sigma_acc ** 2
        Q = q * np.array([
            [dt4 / 4, 0,       0,       dt3 / 2, 0,       0      ],
            [0,       dt4 / 4, 0,       0,       dt3 / 2, 0      ],
            [0,       0,       dt4 / 4, 0,       0,       dt3 / 2],
            [dt3 / 2, 0,       0,       dt2,     0,       0      ],
            [0,       dt3 / 2, 0,       0,       dt2,     0      ],
            [0,       0,       dt3 / 2, 0,       0,       dt2    ],
        ])

        # --- Predict ---
        x_pred = F @ x
        P_pred = F @ P @ F.T + Q

        # --- Update ---
        z     = ecef_positions[i].astype(float)          # measurement [X, Y, Z]
        S     = H @ P_pred @ H.T + R                      # innovation covariance [3×3]
        K     = P_pred @ H.T @ np.linalg.inv(S)           # Kalman gain [6×3]
        innov = z - H @ x_pred                            # innovation [3]
        x     = x_pred + K @ innov
        P     = (I6 - K @ H) @ P_pred

        smoothed_pos.append(x[0:3].copy())
        smoothed_vel.append(x[3:6].copy())   # velocity direct from KF state

    return smoothed_pos, smoothed_vel


# ---------------------------------------------------------------------------
# Method 2: Savitzky-Golay filter
# ---------------------------------------------------------------------------

def savgol_smooth(
    latitudes:     list[float],
    longitudes:    list[float],
    altitudes:     list[float],
    window_length: int = 11,
    polyorder:     int = 3,
) -> tuple[list[float], list[float], list[float]]:
    """Smooth geodetic coordinates with a Savitzky-Golay filter.

    Applies scipy.signal.savgol_filter independently to latitude, longitude,
    and altitude.  The window is clamped to the data length and forced odd.

    Parameters
    ----------
    latitudes, longitudes, altitudes : coordinate sequences to smooth.
    window_length : int   Filter window size (must be odd, ≥ polyorder + 1).
    polyorder     : int   Polynomial order for local fitting.

    Returns
    -------
    (lat_smooth, lon_smooth, alt_smooth) as lists of floats.
    """
    from scipy.signal import savgol_filter

    n = len(latitudes)

    # Clamp window to data length, ensure odd and > polyorder
    wl = min(window_length, n)
    if wl % 2 == 0:
        wl -= 1
    wl = max(wl, polyorder + 1)
    if wl % 2 == 0:
        wl += 1  # polyorder+1 was even; bump to next odd

    lat_s = savgol_filter(latitudes,  wl, polyorder).tolist()
    lon_s = savgol_filter(longitudes, wl, polyorder).tolist()
    alt_s = savgol_filter(altitudes,  wl, polyorder).tolist()

    return lat_s, lon_s, alt_s
