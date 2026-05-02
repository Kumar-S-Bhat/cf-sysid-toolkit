"""
kM identification from Crazyflie yaw flight logs
Model: J_zz * alpha_z = kM * (-u1² + u2² - u3² + u4²)
where u_i = (pwm_i / 65535) * pm.vbat
alpha_z from filtered derivative of gyro.zRaw
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

J_ZZ = 2.92e-5   # kg·m²
PWM_MAX = 65535
TAU_D = 0.08        # derivative filter time constant
MIN_ROWS = 20
MOTOR_COLS = ['motor.m1', 'motor.m2', 'motor.m3', 'motor.m4']
MIN_OMEGA_RAD = 0.1   # rad/s
MIN_ALPHA_RAD = 0.05  # rad/s²


def get_segments(df):
    active = df[MOTOR_COLS].sum(axis=1) > 0
    seg_id = (active != active.shift()).cumsum()
    return [df[active & (seg_id == s)].copy().reset_index(drop=True)
            for s in seg_id[active].unique()
            if (active & (seg_id == s)).sum() >= MIN_ROWS]


def filtered_derivative(omega, dt, tau_d):
    alpha = dt / (tau_d + dt)
    out, filt = np.zeros(len(omega)), 0.0
    for k in range(1, len(omega)):
        raw = (omega[k] - omega[k-1]) / dt
        filt = (1 - alpha) * filt + alpha * raw
        out[k] = filt
    return out


def main():
    df = pd.read_csv('data/category2-log_config_2-20260424T18-37-54.csv')

    all_mix, all_tau = [], []

    for i, seg in enumerate(get_segments(df)):
        vbat = seg['pm.vbat'].values
        u_norm = seg[MOTOR_COLS].values / PWM_MAX
        u_volt = u_norm * vbat[:, None]

        # yaw mixing: CW motors subtract, CCW add
        # Crazyflie X config: m1=CW, m2=CCW, m3=CW, m4=CCW
        mix = (-u_volt[:, 0]**2 + u_volt[:, 1]**2
               - u_volt[:, 2]**2 + u_volt[:, 3]**2)

        # gyro.zRaw is in millidegrees/s → convert to rad/s
        omega_z = seg['gyro.zRaw'].values * (np.pi / 180.0) / 1000.0
        DT = np.diff(seg['Timestamp'].values).mean() / \
            1000.0  # if Timestamp is in ms
        alpha_z = filtered_derivative(omega_z, DT, TAU_D)
        tau_z = J_ZZ * alpha_z

        # skip first row (derivative = 0)
        mix = mix[1:]
        tau_z = tau_z[1:]

        # keep only rows with significant yaw dynamics
        omega_z_trimmed = omega_z[1:]
        dynamic_mask = (np.abs(omega_z_trimmed) > MIN_OMEGA_RAD) | \
                       (np.abs(alpha_z[1:]) > MIN_ALPHA_RAD)
        mix = mix[dynamic_mask]
        tau_z = tau_z[dynamic_mask]

        if len(mix) < MIN_ROWS:
            print(f"  Seg {i+1}: not enough dynamic rows, skipping")
            continue

        # outlier removal on tau_z
        q1, q3 = np.percentile(tau_z, [25, 75])
        iqr = q3 - q1
        mask = (tau_z > q1 - 1.5*iqr) & (tau_z < q3 + 1.5*iqr)

        print(
            f"Seg {i+1}: {len(seg)} rows → {dynamic_mask.sum()} dynamic → {mask.sum()} after outlier removal")

        all_mix.append(mix[mask])
        all_tau.append(tau_z[mask])

    if not all_mix:
        print("No valid data.")
        return

    X = np.concatenate(all_mix)
    y = np.concatenate(all_tau)

    # least squares through origin
    kM = np.dot(X, y) / np.dot(X, X)
    ss_res = np.sum((y - kM*X)**2)
    ss_tot = np.sum((y - y.mean())**2)
    r2 = 1.0 - ss_res / ss_tot
    rho = np.corrcoef(y, X)[0, 1]

    print(f"\n{'='*40}")
    print(f"kM  = {kM:.6e}  N·m/V²")
    print(f"R²  = {r2:.4f}")
    print(f"rho = {rho:.4f}")
    print(f"J_zz used = {J_ZZ:.4e} kg·m²")
    print(f"{'='*40}")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].scatter(X, y, alpha=0.4, s=10, label='Data')
    x_line = np.linspace(X.min(), X.max(), 100)
    axes[0].plot(x_line, kM * x_line, 'r-', linewidth=2, label=f'kM={kM:.4e}')
    axes[0].set_xlabel('Mix: Σ±u_voltage² [V²]')
    axes[0].set_ylabel('τ_z = J_zz · α_z [N·m]')
    axes[0].set_title('Yaw torque vs motor mix')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(y,     label='τ_z (measured)')
    axes[1].plot(kM*X,  label='kM · mix (predicted)')
    axes[1].set_xlabel('Sample')
    axes[1].set_ylabel('Torque [N·m]')
    axes[1].set_title('Time series comparison')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
