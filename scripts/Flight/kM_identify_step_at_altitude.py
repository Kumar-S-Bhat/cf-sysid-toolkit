"""
kM identification flight script for Crazyflie 2.1+
Takeoff (high-level) → hover in rate mode → inject yaw steps → land → save CSV

Model:  J_zz * alpha_z = kM * (-u1² + u2² - u3² + u4²)
where   u_i = (pwm_i / 65535) * pm.vbat

Yaw steps give cleaner alpha_z transients than PRBS for short flights.
Feed the saved CSV directly into Estimate_kM.py.

Usage:
    python fly_kM_ident.py

Requirements:
    pip install cflib
"""

import csv
import time
from datetime import datetime

import cflib.crtp
import numpy as np
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.high_level_commander import HighLevelCommander
from cflib.crazyflie.log import LogConfig
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie

# ── Configuration ─────────────────────────────────────────────────────────────
URI           = 'radio://0/80/2M/E7E7E7E7E7'   # ← change to your URI
LOG_PERIOD_MS = 10    # 100 Hz — critical for good alpha_z estimation

HOVER_HEIGHT  = 0.3   # metres

# Hover voltage derived from thrust-stand data:
#   average pwm*vbat for 29g thrust rows = 154161
#   u_hover = 154161 / 65535 ≈ 2.352 V per motor
U_HOVER  = 154161 / 65535   # V — corrected live for battery sag each step
PWM_MAX  = 65535

# Yaw step sequence — list of (yaw_rate_cmd, hold_s).
# Alternating sign ensures the drone stays roughly on heading.
# Start conservative; increase amplitude if R² is low.
YAW_STEPS = [
    ( 20000, 0.4),   # positive step
    (     0, 0.3),   # pause — let drone settle
    (-20000, 0.4),   # negative step
    (     0, 0.3),
    ( 30000, 0.4),
    (     0, 0.3),
    (-30000, 0.4),
    (     0, 0.3),
    ( 20000, 0.4),
    (     0, 0.3),
    (-20000, 0.4),
    (     0, 0.3),
]
CMD_DT = 0.02   # 50 Hz command loop

LOG_HEADERS = [
    'Timestamp',
    'motor.m1', 'motor.m2', 'motor.m3', 'motor.m4',
    'pm.vbat',
    'gyro.zRaw',
    'stateEstimate.az',
]


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    cflib.crtp.init_drivers()

    log_data  = []
    live_vbat = [4.0]   # updated live from log callback

    def log_callback(timestamp, data, logconf):
        live_vbat[0] = data.get('pm.vbat', live_vbat[0])
        log_data.append([
            timestamp,
            data.get('motor.m1',         0),
            data.get('motor.m2',         0),
            data.get('motor.m3',         0),
            data.get('motor.m4',         0),
            data.get('pm.vbat',          0.0),
            data.get('gyro.zRaw',        0.0),
            data.get('stateEstimate.az', 0.0),
        ])

    total_excitation = sum(h for _, h in YAW_STEPS) + \
                       len(YAW_STEPS) * CMD_DT  # approx

    print("\nkM identification flight — yaw steps")
    print(f"  URI              : {URI}")
    print(f"  Hover height     : {HOVER_HEIGHT} m")
    print(f"  u_hover          : {U_HOVER:.4f} V  (thrust-stand 29g average)")
    print(f"  Log rate         : {1000 // LOG_PERIOD_MS} Hz")
    print(f"  Yaw steps        : {len(YAW_STEPS)}  "
          f"(≈{total_excitation:.1f}s excitation)")
    print()
    input("Press Enter to arm and start...")

    with SyncCrazyflie(URI, cf=Crazyflie(rw_cache='./cache')) as scf:
        cf = scf.cf

        # ── Logging ────────────────────────────────────────────────────────
        lconf = LogConfig(name='kM_ident', period_in_ms=LOG_PERIOD_MS)
        lconf.add_variable('motor.m1',         'uint16_t')
        lconf.add_variable('motor.m2',         'uint16_t')
        lconf.add_variable('motor.m3',         'uint16_t')
        lconf.add_variable('motor.m4',         'uint16_t')
        lconf.add_variable('pm.vbat',          'float')
        lconf.add_variable('gyro.zRaw',        'int16_t')
        lconf.add_variable('stateEstimate.az', 'float')
        cf.log.add_config(lconf)
        lconf.data_received_cb.add_callback(log_callback)
        lconf.start()

        hlc = HighLevelCommander(cf)

        # ── Takeoff ────────────────────────────────────────────────────────
        print(f"Taking off to {HOVER_HEIGHT} m...")
        hlc.takeoff(HOVER_HEIGHT, 2.0)
        time.sleep(3.5)
        print("Stabilised — switching to rate mode...\n")

        # Hand control from HLC to low-level commander
        cf.commander.send_setpoint(0, 0, 0, 0)
        time.sleep(0.1)

        # ── Yaw step excitation ────────────────────────────────────────────
        print(f"{'Step':<6} {'Yaw cmd':>9} {'Hold':>6}   vbat    pwm_hover")
        print('-' * 48)

        for idx, (yaw_rate, hold_s) in enumerate(YAW_STEPS):

            n_cmds = max(1, int(hold_s / CMD_DT))

            # Recompute hover PWM from live vbat once per step
            pwm_hover = int(np.clip(
                U_HOVER / live_vbat[0] * PWM_MAX, 0, PWM_MAX))

            print(f"  {idx+1:<4} {yaw_rate:>+9d}  {hold_s:.2f}s  "
                  f"{live_vbat[0]:.3f}V  {pwm_hover}")

            for _ in range(n_cmds):
                # roll=0, pitch=0, yawrate=step, thrust=hover
                cf.commander.send_setpoint(0, 0, yaw_rate, pwm_hover)
                time.sleep(CMD_DT)

        # ── Land ───────────────────────────────────────────────────────────
        print("\nExcitation done — landing...")
        hlc.land(0.0, 2.0)
        time.sleep(3.0)

        lconf.stop()
        cf.commander.send_setpoint(0, 0, 0, 0)

    # ── Save CSV ───────────────────────────────────────────────────────────
    out = f'kM_ident_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
    with open(out, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(LOG_HEADERS)
        writer.writerows(log_data)

    print(f"\nSaved {len(log_data)} rows  →  '{out}'")
    print(f"Run:  python Estimate_kM.py   (point it at '{out}')")


if __name__ == '__main__':
    main()