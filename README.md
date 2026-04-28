# Ex0 - GNSS Navigation: RINEX 4.0 → KML/CSV Path

A complete Python implementation of an offline GNSS positioning pipeline that reads
**RINEX 4.01 observation files** (Android raw GNSS measurements) and a **broadcast
navigation file**, then computes a 1 Hz path with 3D position, velocity, and UTC
time. Results are exported as KML (viewable in Google Earth) and CSV files, in both
raw and kinematically smoothed forms.

---

## Algorithm Description

### What is RINEX 4.0?

RINEX (Receiver Independent Exchange Format) 4.01 is the standard file format for
raw GNSS measurements. In this project the observation files are produced by the
**Android GnssLogger** app, which records raw pseudorange and Doppler measurements
from the phone's GNSS chipset and converts them to RINEX format.

Each 1 Hz epoch contains:

| Code | Meaning |
|------|---------|
| `C1C` | L1 C/A pseudorange (metres) — primary positioning observable |
| `D1C` | L1 Doppler (Hz) — used for velocity estimation |
| `S1C` | L1 signal strength (dBHz) |

The navigation file (`.26n`) is a RINEX 3.04 broadcast ephemeris file containing
GPS and Galileo satellite clock and orbital parameters.

---

### Pseudorange Positioning — Weighted Least Squares (WLS)

For each 1 Hz epoch the pipeline:

1. **Selects satellites** with a valid L1 pseudorange (`C1C`) and a matching
   broadcast ephemeris within 2 hours of the epoch.
2. **Computes satellite ECEF positions** from the GPS Keplerian ephemeris
   (IS-GPS-200 Table 20-IV), including second-harmonic orbit corrections and
   Earth-rotation compensation via the longitude of ascending node.
3. **Applies pseudorange corrections**:
   - Satellite clock bias, relativistic correction, and group delay (TGD)
   - Ionospheric delay — Klobuchar 8-coefficient model (IS-GPS-200 §20.3.3.5.2.5)
   - Tropospheric delay — simplified Hopfield model with standard atmosphere
4. **Solves the linearised system** iteratively using elevation-weighted WLS:

   ```
   δx = (HᵀWH)⁻¹ Hᵀ W δρ       w_i = sin²(el_i)
   ```

   Iterates until ‖δx[0:3]‖ < 0.1 mm (max 15 iterations). Output: `[X, Y, Z, c·dt]` in ECEF.
5. **Converts** ECEF → WGS-84 geodetic using Bowring's iterative method.

#### Why GPS-only? (Galileo excluded)

During development, combining GPS and Galileo measurements produced systematic
altitude errors of −350 m to −1 800 m. Diagnostic analysis showed that corrected
Galileo pseudoranges had a **420–550 m inter-system bias** relative to GPS
(equivalent to ~1.5 µs), compared to GPS residuals of < 60 m. The root cause is
likely an uncompensated code-phase bias in the Android GnssLogger RINEX conversion
between GPS time and Galileo System Time (GST). GPS-only solutions give correct
altitudes (0–260 m, consistent with the Herzliya area).

---

### Klobuchar Ionospheric Correction

The ionospheric delay on the L1 signal is estimated using the Klobuchar broadcast
model (IS-GPS-200 §20.3.3.5.2.5). Eight coefficients (α₀–α₃, β₀–β₃) are read
from the navigation file header and applied per satellite based on the ionospheric
pierce-point latitude, local time, and satellite elevation:

```
T_iono = F × [5 × 10⁻⁹ + A × (1 − x²/2 + x⁴/24)]    |x| < 1.57
T_iono = F × 5 × 10⁻⁹                                   otherwise

x = 2π(t − 50400) / P
F = 1 + 16 × (0.53 − El)³          (obliquity factor)
```

The delay is subtracted from the corrected pseudorange: `P_corr -= c × T_iono`.

---

### Hopfield Tropospheric Correction

The tropospheric delay uses the simplified Hopfield model with standard-atmosphere
constants (P = 1013.25 hPa, T = 288.15 K, e = 11.691 hPa):

```
ΔD_dry = Nd × 10⁻⁶ × (hd − h_rx) / (5 × sin(El))     hd = 40 136 + 148.72(T − 273.15) m
ΔD_wet = Nw × 10⁻⁶ × hw          / (5 × sin(El))     hw = 11 000 m

Nd = 77.64 × P / T      Nw = 3.73 × 10⁵ × e / T²
```

Dry zenith delay ≈ 2.31 m; wet zenith delay ≈ 0.12 m at sea level.

---

### Kalman Filter Smoothing (primary)

After all epochs are solved, a **constant-velocity Kalman filter** is applied in
ECEF coordinates to produce a kinematically consistent, smooth trajectory.

**State vector:** `x = [X, Y, Z, Vx, Vy, Vz]` (6 elements)

**Matrices:**

| Matrix | Size | Definition |
|--------|------|-----------|
| F | 6×6 | State transition: integrates velocity → position over dt |
| H | 3×6 | Observation: extracts [X, Y, Z] from state |
| Q | 6×6 | Process noise: constant-velocity model, σ_acc = 3.0 m/s² |
| R | 3×3 | Measurement noise: diagonal, σ_pos = 2.0 m |
| P₀ | 6×6 | Initial covariance: 100 · I₆ |

**Filter steps per epoch:**

```
Predict:  x̂⁻ = F x̂,      P⁻ = F P Fᵀ + Q
Update:   K  = P⁻ Hᵀ (H P⁻ Hᵀ + R)⁻¹
          x̂  = x̂⁻ + K (z − H x̂⁻)
          P  = (I − KH) P⁻
```

Velocity in the smoothed output is taken directly from the KF state `x[3:6]`,
avoiding the noise amplification of finite position differences.

---

### Savitzky-Golay Filter (alternative / comparison)

A `scipy.signal.savgol_filter` is applied independently to latitude, longitude,
and altitude:

- **Window length:** 11 epochs
- **Polynomial order:** 3

This provides a simple, non-causal polynomial smoother as a comparison baseline.

---

## Installation

```bash
python3 -m venv venv
source venv/bin/activate

pip install -r requirements.txt
```

**Python ≥ 3.10** required. Key dependencies: `numpy`, `scipy`, `pandas`, `simplekml`.

---

## Running

```bash
python3 main.py --obs data/gnss_log_2026_03_21_17_17_57.26o \
                --nav data/brdc0800.26n \
                --out-dir out/
```

Smoothing is enabled by default. To disable:

```bash
python3 main.py --obs data/file.26o --nav data/brdc.26n --out-dir out/ --no-smooth
```

### CLI options

| Option | Default | Description |
|--------|---------|-------------|
| `--obs` | *(required)* | RINEX 4.x observation file (`.26o` / `.rnx`) |
| `--nav` | *(required)* | RINEX 3.x / 4.0 navigation file (`.nav` / `.rnx`) |
| `--out-dir` | `.` | Output directory |
| `--smooth` / `--no-smooth` | `True` | Enable/disable Kalman + SavGol smoothing |

---

## Output Files

| File | Description |
|------|-------------|
| `path_raw.kml` | Raw WLS solution — noisy but unprocessed |
| `path_raw.csv` | Raw WLS solution in tabular form |
| `path_smooth.kml` | Kalman-filtered trajectory — smooth, GPS-consistent |
| `path_smooth.csv` | Kalman-filtered trajectory in tabular form |
| `path_savgol.kml` | Savitzky-Golay filtered trajectory (comparison) |

All KML files use `altitudeMode: absolute`. In Google Earth, enable
**"Absolute altitude"** to see the correct height above the ellipsoid.

### CSV columns

| Column | Unit | Description |
|--------|------|-------------|
| `utc_time` | ISO 8601 | UTC epoch timestamp |
| `latitude_deg` | ° | WGS-84 geodetic latitude |
| `longitude_deg` | ° | WGS-84 geodetic longitude |
| `altitude_m` | m | Ellipsoidal height |
| `vx_mps` | m/s | ECEF velocity X (Doppler-derived) |
| `vy_mps` | m/s | ECEF velocity Y |
| `vz_mps` | m/s | ECEF velocity Z |
| `speed_mps` | m/s | 3D speed magnitude |
| `num_satellites` | — | Satellites used in position fix |
| `hdop` | — | Horizontal Dilution of Precision |

---

## Results

Computed from `gnss_log_2026_03_21_17_17_57.26o` + `brdc0800.26n`:

| Metric | Value |
|--------|-------|
| Total epochs | 280 |
| Epochs solved | **280 / 280 (100 %)** |
| Location | **Herzliya, Israel (32.17 °N, 34.81 °E)** |
| Altitude range (raw) | −10 m … 259 m |
| Altitude range (Kalman) | −2 m … 247 m |
| Mean satellites used | 6.5 (GPS only) |
| Mean HDOP | 2.10 |
| Max Kalman horizontal drift from raw | **15.1 m** |

The Kalman filter reduces altitude noise while keeping the horizontal position
within 15.1 m of the raw WLS solution.

---

## File Structure

```
gnss_navigation/
├── main.py               — Pipeline orchestrator, CLI entry point, smoothing integration
├── rinex_parser.py       — RINEX 4.01 observation + RINEX 3.04 navigation file parsers
├── satellite_position.py — GPS/Galileo Keplerian ephemeris → ECEF position & velocity
├── position_solver.py    — WLS position solver; Klobuchar & Hopfield correction models
├── velocity_solver.py    — Doppler WLS velocity solver
├── smoother.py           — Kalman filter (ECEF) and Savitzky-Golay smoother
├── coordinate_utils.py   — ECEF↔Geodetic, ECEF→ENU, GPS↔UTC time conversions
├── export.py             — KML and CSV export (simplekml + pandas)
├── requirements.txt      — Python package dependencies
└── data/                 — Observation (.26o) and navigation (.26n / .nav) files
```

---

## Known Limitations

| Limitation | Detail |
|------------|--------|
| **GPS-only** | Galileo satellites are excluded due to an unresolved ~460 m inter-system code bias in the Android GnssLogger RINEX output |
| **No multipath mitigation** | Urban/suburban multipath can cause metre-level pseudorange errors; no signal-quality weighting beyond elevation angle |
| **Single-frequency (L1 only)** | Dual-frequency iono-free combination (L1+L5) is not implemented |
| **Standard atmosphere** | Tropospheric model uses fixed sea-level P and T; no real-time meteorological input |
| **Hardcoded leap seconds** | 18 s (valid since 2017-01-01); update `GPS_LEAP_SECONDS` in `coordinate_utils.py` if a new leap second is announced |
| **GLONASS / BeiDou not supported** | Out of scope for this exercise |
