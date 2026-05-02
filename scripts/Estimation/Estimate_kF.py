"""
kF identification from logs
F_total = kF * sum(u_voltage_i^2)
where u_voltage_i = (pwm_i / 65535) * pm.vbat
and   F_total     = m * g * (az_G + 1)

Voltage preprocessing:
  - Raw pm.vbat is used for kF regression (load-dependent sag is physical signal)
  - Rolling median + polyfit are shown for visualisation only
  - Smoothed voltage is NOT used for kF calculation (destroys correlation, R²<0)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

MASS_KG = 0.029
G = 9.81
PWM_MAX = 65535
MIN_ROWS = 20
X_MIN = 10.0        # Minimum ΣV² to avoid near-zero division
MOTOR_COLS = ['motor.m1', 'motor.m2', 'motor.m3', 'motor.m4']


# ─────────────────────────────────────────────────────────────────────────────
def get_segments(df):
    active = df[MOTOR_COLS].sum(axis=1) > 0
    seg_id = (active != active.shift()).cumsum()
    return [df[active & (seg_id == s)].copy()
            for s in seg_id[active].unique()
            if (active & (seg_id == s)).sum() >= MIN_ROWS]


# ─────────────────────────────────────────────────────────────────────────────
def compute_vbat_trend(df):
    """
    Compute rolling median + polyfit trend for VISUALISATION only.
    This is NOT used for kF regression — see module docstring.
    """
    time = df['Timestamp'] / 1000
    vbat = df['pm.vbat']

    vbat_clipped = vbat.clip(lower=vbat.quantile(0.05),
                             upper=vbat.quantile(0.95))
    vbat_smooth = vbat_clipped.rolling(window=50, center=True).median()

    mask = vbat_smooth.notna()
    t_clean = time[mask].values
    v_clean = vbat_smooth[mask].values

    coeffs = np.polyfit(t_clean, v_clean, deg=2)
    vbat_trend = pd.Series(np.polyval(coeffs, time.values), index=df.index)

    return vbat_trend, vbat_smooth, mask


# ─────────────────────────────────────────────────────────────────────────────
def main():
    file_name = 'data/kF_ident_20260424_175837.csv'
    df = pd.read_csv(file_name)
    has_vbat = 'pm.vbat' in df.columns

    print(f"\nAnalyzing log '{file_name}'\n")

    # ── Voltage diagnostics ──────────────────────────────────────────────────
    if has_vbat:
        vbat_diff = np.abs(np.diff(df['pm.vbat']))
        print(f"vbat max step  : {vbat_diff.max():.3f} V")
        print(f"vbat mean step : {vbat_diff.mean():.4f} V")
        print(f"vbat std       : {df['pm.vbat'].std():.3f} V")

        # Trend for visualisation only — not used in regression
        vbat_trend, vbat_smooth, smooth_mask = compute_vbat_trend(df)

    # ── Segment extraction ───────────────────────────────────────────────────
    segments = get_segments(df)
    print(f"\n  Active segments: {len(segments)}")

    # ── Regression data assembly ─────────────────────────────────────────────
    all_X, all_y = [], []

    for i, seg in enumerate(segments):
        before = len(seg)

        # Use RAW pm.vbat — load-dependent sag is a physical signal, not noise
        vbat = seg['pm.vbat'].values if has_vbat else 4.2
        u_norm = seg[MOTOR_COLS].values / PWM_MAX
        u_volt = u_norm * vbat[:, None] if has_vbat else u_norm * vbat

        X = (u_volt ** 2).sum(axis=1)
        y = MASS_KG * G * (1 + seg['stateEstimate.az'].values)

        # Drop low-excitation samples
        mask = X > X_MIN
        X, y = X[mask], y[mask]

        if len(X) < 10:
            continue

        # IQR outlier removal on ratio y/X
        ratio = y / X
        q1, q3 = np.percentile(ratio, [25, 75])
        iqr = q3 - q1
        clean = (ratio > q1 - 1.5 * iqr) & (ratio < q3 + 1.5 * iqr)

        print(f"  Seg {i+1}: {before} → {clean.sum()} samples "
              f"({before - clean.sum()} outliers removed)")

        all_X.append(X[clean])
        all_y.append(y[clean])

    if not all_X:
        print("No valid data.")
        return

    X = np.concatenate(all_X)
    y = np.concatenate(all_y)

    # ── Least-squares through origin ─────────────────────────────────────────
    kF = np.dot(X, y) / np.dot(X, X)

    ss_res = np.sum((y - kF * X) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot

    print(f"\n{'='*40}")
    print(f"kF      = {kF:.6f}  N/V²")
    print(f"R²      = {r2:.4f}")
    print(f"Samples = {len(X)}")
    print(f"{'='*40}")

    # ── Plots ────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    time = df['Timestamp'] / 1000
    vbat = df['pm.vbat']

    # ── Plot 1: Thrust vs Voltage² scatter ───────────────────────────────────
    axes[0].scatter(X, y, alpha=0.5, s=10, label='Data')
    x_line = np.linspace(X.min(), X.max(), 200)
    axes[0].plot(x_line, kF * x_line, 'r-',
                 linewidth=2, label=f'kF={kF:.5f}  R²={r2:.3f}')
    axes[0].set_xlabel('Σ(u_voltage²) [V²]')
    axes[0].set_ylabel('Estimated Thrust [N]')
    axes[0].set_title('Thrust vs Voltage²')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # ── Plot 2: Time-series thrust comparison ────────────────────────────────
    axes[1].plot(y,       label='F_z (measured)',  linewidth=1)
    axes[1].plot(kF * X,  label='kF · ΣV² (predicted)', linewidth=1)
    axes[1].set_xlabel('Sample')
    axes[1].set_ylabel('Thrust [N]')
    axes[1].set_title('Time series comparison')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('docs/Varying_Altitude_kF.png', dpi=150)

    fig, axes = plt.subplots(figsize=(12, 5))
    # ── Plot 1: Battery voltage with trend (visualisation only) ──────────────
    axes.scatter(time, vbat, alpha=0.3, s=8,
                 color='steelblue', label='Raw Vbat (used for kF)')
    axes.plot(time[smooth_mask], vbat_smooth[smooth_mask],
              color='orange', linewidth=1.2, alpha=0.7,
              label='Rolling median')
    axes.plot(time, vbat_trend, color='red', linewidth=2.0,
              linestyle='--', label='Discharge trend (deg=2) — visualisation only')
    axes.axhline(np.median(vbat), color='gray',
                 linestyle=':', linewidth=1, label='Median')
    axes.set_xlabel('Time [s]')
    axes.set_ylabel('Battery Voltage [V]')
    axes.set_title('Time vs Voltage')
    axes.legend()
    axes.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('docs/battery_variation.png', dpi=150)
    plt.show()


if __name__ == '__main__':
    main()
