"""Record a real Go2 or A2 while you walk it with its remote, to measure the numbers the sim
has to estimate: idle power, motor winding resistance, motor heating, battery behaviour.

READ ONLY: this only listens to the robot's state stream ("rt/lowstate"); it sends no
commands. Walk the robot normally with the remote (stand, walk, trot, turn) for 10 to 30
minutes, ideally starting from cold motors. Note the air temperature.

Needs Unitree's Python SDK (https://github.com/unitreerobotics/unitree_sdk2_python) on a
computer wired to the robot:

    pip install unitree_sdk2py
    python tools/real_robot/log_lowstate.py --iface eth0 --out go2_walk.csv --air-temp 21

Then fit the sim to it:

    uv run python tools/real_robot/fit_from_log.py go2_walk.csv --robot go2

Not yet tested on hardware: message field names follow unitree_sdk2's Go2 LowState
(unitree_go/msg/LowState_). If the A2 publishes a different message type, change the import.
"""

import argparse
import csv
import time

N_MOTORS = 12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iface", default="eth0", help="network interface wired to the robot")
    ap.add_argument("--out", default="robot_log.csv")
    ap.add_argument("--rate", type=float, default=50.0, help="rows per second")
    ap.add_argument("--air-temp", type=float, required=True, help="air temperature, C")
    a = ap.parse_args()

    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_

    latest = {}

    def on_state(msg):
        latest["msg"] = msg

    ChannelFactoryInitialize(0, a.iface)
    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(on_state, 10)

    header = ["t", "air_temp", "power_v", "power_a", "soc"]
    for i in range(N_MOTORS):
        header += [f"q{i}", f"dq{i}", f"tau{i}", f"temp{i}"]
    t0 = time.time()
    rows = 0
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        print(f"logging to {a.out}; Ctrl+C to stop")
        try:
            while True:
                time.sleep(1.0 / a.rate)
                msg = latest.get("msg")
                if msg is None:
                    continue
                row = [round(time.time() - t0, 3), a.air_temp, msg.power_v, msg.power_a,
                       getattr(msg.bms_state, "soc", "")]
                for i in range(N_MOTORS):
                    ms = msg.motor_state[i]
                    row += [ms.q, ms.dq, ms.tau_est, ms.temperature]
                w.writerow(row)
                rows += 1
                if rows % int(10 * a.rate) == 0:
                    temps = [msg.motor_state[i].temperature for i in range(N_MOTORS)]
                    print(f"{time.time() - t0:7.0f} s  {msg.power_v:5.1f} V  {msg.power_a:5.2f} A  "
                          f"hottest motor {max(temps)} C", flush=True)
        except KeyboardInterrupt:
            pass
    print(f"saved {rows} rows to {a.out}")


if __name__ == "__main__":
    main()
