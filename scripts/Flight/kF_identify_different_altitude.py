"""
kF identification flight script for Crazyflie 2.1+
Takeoff → step through heights (varying thrust) → land → save CSV

Model:  F_total = kF * sum(u_voltage_i²)
where   u_i     = (pwm_i / 65535) * pm.vbat
and     F_total = m * g * (az_G + 1)

Feed the saved CSV directly into Estimate_kF.py.

Usage:
    python fly_kF_ident.py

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
URI = 'radio://0/80/2M/E7E7E7E7E7'   # ← change to your URI
LOG_PERIOD_MS = 10    # 100 Hz — same as fly_kM_ident.py

# Height sequence: alternating high/low maximises thrust variation.
# Each entry is (height_m, dwell_s).  Transition duration is fixed below.
HEIGHT_STEPS = [
    (0.3, 2.0),   # base hover
    (0.5, 2.5),   # climb  → high thrust
    (0.2, 2.5),   # sink   → low thrust
    (0.6, 2.5),   # climb
    (0.2, 2.5),   # sink
    (0.5, 2.5),   # climb
    (0.3, 2.0),   # back to base
]
TRANSITION_S = 2.0   # duration passed to go_to()

LOG_HEADERS = [
    'Timestamp',
    'motor.m1', 'motor.m2', 'motor.m3', 'motor.m4',
    'pm.vbat',
    'stateEstimate.az',
]


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    cflib.crtp.init_drivers()

    log_data = []

    def log_callback(timestamp, data, logconf):
        log_data.append([
            timestamp,
            data.get('motor.m1',         0),
            data.get('motor.m2',         0),
            data.get('motor.m3',         0),
            data.get('motor.m4',         0),
            data.get('pm.vbat',          0.0),
            data.get('stateEstimate.az', 0.0),
        ])

    print("\nkF identification flight")
    print(f"  URI            : {URI}")
    print(f"  Log rate       : {1000 // LOG_PERIOD_MS} Hz")
    print(f"  Height steps   : {[h for h, _ in HEIGHT_STEPS]} m")
    print()
    input("Press Enter to arm and start...")

    with SyncCrazyflie(URI, cf=Crazyflie(rw_cache='./cache')) as scf:
        cf = scf.cf

        # ── Logging ────────────────────────────────────────────────────────
        lconf = LogConfig(name='kF_ident', period_in_ms=LOG_PERIOD_MS)
        lconf.add_variable('motor.m1',         'uint16_t')
        lconf.add_variable('motor.m2',         'uint16_t')
        lconf.add_variable('motor.m3',         'uint16_t')
        lconf.add_variable('motor.m4',         'uint16_t')
        lconf.add_variable('pm.vbat',          'float')
        lconf.add_variable('stateEstimate.az', 'float')
        cf.log.add_config(lconf)
        lconf.data_received_cb.add_callback(log_callback)
        lconf.start()

        hlc = HighLevelCommander(cf)

        # ── Takeoff ────────────────────────────────────────────────────────
        initial_height, initial_dwell = HEIGHT_STEPS[0]
        print(f"Taking off to {initial_height} m...")
        hlc.takeoff(initial_height, TRANSITION_S)
        time.sleep(TRANSITION_S + initial_dwell)

        # ── Height sweep ───────────────────────────────────────────────────
        for step, (height, dwell) in enumerate(HEIGHT_STEPS[1:], start=1):
            print(f"  Step {step}/{len(HEIGHT_STEPS)-1}: "
                  f"go_to {height:.1f} m  (dwell {dwell}s)")
            hlc.go_to(0, 0, height, 0, TRANSITION_S)
            time.sleep(TRANSITION_S + dwell)

        # ── Land ───────────────────────────────────────────────────────────
        print("\nLanding...")
        hlc.land(0.0, TRANSITION_S)
        time.sleep(TRANSITION_S + 1.0)

        lconf.stop()

    # ── Save CSV ───────────────────────────────────────────────────────────
    out = f'kF_ident_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
    with open(out, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(LOG_HEADERS)
        writer.writerows(log_data)

    print(f"\nSaved {len(log_data)} rows  →  '{out}'")
    print(f"Run:  python Estimate_kF.py   (point it at '{out}')")


if __name__ == '__main__':
    main()
