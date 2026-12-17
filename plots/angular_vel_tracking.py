#!/usr/bin/env python3
"""
Run a /cmd_vel test script, record commanded vs. measured angular velocity,
and plot them.

By default this launches python-tests/step_cmd_test.py as a subprocess, so
whatever move() sequence is in that file is what gets executed. Recording
starts before the test script and stops ~1 s after it exits.

Topics recorded:
  /cmd_vel   (geometry_msgs/Twist)  -> angular.z              (commanded wz)
  /odom      (nav_msgs/Odometry)    -> twist.twist.angular.z  (encoder wz)
                                       pose.pose.orientation.y (odom theta, rad)
  /gyroodom  (nav_msgs/Odometry)    -> twist.twist.angular.z  (IMU gyro z, rad/s)
                                       pose.pose.orientation.y (gyrodom theta, rad)
  NOTE: the firmware currently stores raw theta in orientation.y as a debug
  hack (see src/mbot_classic_ros.c); that is what this script reads.

Usage (source ROS first: `source /opt/ros/jazzy/setup.bash`):
  python3 plots/angular_vel_tracking.py
  python3 plots/angular_vel_tracking.py --script path/to/other_cmd_script.py

Each run creates a new folder (never overwrites an earlier one):
  plots/logs/run_<timestamp>/
    angular_vel.csv         raw samples
    angular_vel.png         angular velocity: cmd vs odom vs gyro
    orientation.png         heading: ideal (integrated cmd) vs odom vs gyrodom
    mbot_classic_pid.yaml   copy of include/config/mbot_classic_pid.yaml
    live_params.yaml        gains actually running on the robot
                            (`ros2 param dump /mbot_control_node`)
    summary.txt             tracking stats + any YAML/live mismatch
"""

import argparse
import csv
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless on the Pi; we save to PNG
import matplotlib.pyplot as plt

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
DEFAULT_SCRIPT = os.path.join(REPO, "python-tests", "step_cmd_test.py")
PID_YAML = os.path.join(REPO, "include", "config", "mbot_classic_pid.yaml")
DEFAULT_LOG_ROOT = os.path.join(HERE, "logs")
PARAM_NODE = "/mbot_control_node"

# Firmware zeroes the motors if no /cmd_vel arrives within this window
# (MBOT_TIMEOUT_US in mbot/include/mbot/defs/mbot_params.h).
CMD_TIMEOUT_S = 1.0

# Time to let subscriptions match publishers before starting the test,
# and to keep recording after it ends (captures the coast-down).
PRE_ROLL_S = 1.5
POST_ROLL_S = 1.0


class AngularVelRecorder(Node):
    def __init__(self):
        super().__init__("angular_vel_recorder")
        self.t0 = time.monotonic()
        self.cmd = []    # (t, wz)
        self.odom = []   # (t, wz, theta)
        self.gyro = []   # (t, wz, theta)

        # Best-effort subscriptions are compatible with both reliable and
        # best-effort publishers.
        self.create_subscription(Twist, "/cmd_vel", self._cmd_cb, 10)
        self.create_subscription(Odometry, "/odom", self._odom_cb, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/gyroodom", self._gyro_cb, qos_profile_sensor_data)

        # Only used to send a stop command if the run is aborted.
        self.stop_pub = self.create_publisher(Twist, "/cmd_vel", 10)

    def now(self):
        return time.monotonic() - self.t0

    def _cmd_cb(self, msg: Twist):
        self.cmd.append((self.now(), msg.angular.z))

    def _odom_cb(self, msg: Odometry):
        self.odom.append((self.now(), msg.twist.twist.angular.z,
                          msg.pose.pose.orientation.y))

    def _gyro_cb(self, msg: Odometry):
        self.gyro.append((self.now(), msg.twist.twist.angular.z,
                          msg.pose.pose.orientation.y))

    def spin_for(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.02)


def cmd_zoh(cmd_t, cmd_v, t):
    """Commanded wz as the firmware sees it: zero-order hold of the latest
    /cmd_vel, falling to 0 once it is older than CMD_TIMEOUT_S."""
    out = np.zeros_like(t)
    if len(cmd_t) == 0:
        return out
    idx = np.searchsorted(cmd_t, t, side="right") - 1
    valid = idx >= 0
    out[valid] = cmd_v[idx[valid]]
    stale = valid & ((t - cmd_t[np.clip(idx, 0, None)]) > CMD_TIMEOUT_S)
    out[stale] = 0.0
    return out


def save_csv(path, rec):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["topic", "t_s", "angular_z", "theta"])
        for t, v in rec.cmd:
            w.writerow(["cmd_vel", f"{t:.4f}", f"{v:.5f}", ""])
        for name, data in (("odom", rec.odom), ("gyroodom", rec.gyro)):
            for t, v, th in data:
                w.writerow([name, f"{t:.4f}", f"{v:.5f}", f"{th:.5f}"])


def stats(label, t, meas, cmd_t, cmd_v):
    if len(t) == 0:
        return f"  {label:9s}: no data"
    ref = cmd_zoh(cmd_t, cmd_v, t)
    err = meas - ref
    moving = np.abs(ref) > 1e-3
    rms = np.sqrt(np.mean(err ** 2))
    line = f"  {label:9s}: RMS error {rms:.3f} rad/s"
    if moving.any():
        ratio = np.mean(meas[moving] / ref[moving])
        line += f" | mean measured/cmd while commanded {ratio:.2f}"
    return line


def plot(path, rec, title_suffix=""):
    cmd = np.array(rec.cmd) if rec.cmd else np.empty((0, 2))
    odom = np.array(rec.odom) if rec.odom else np.empty((0, 3))
    gyro = np.array(rec.gyro) if rec.gyro else np.empty((0, 3))
    cmd_t, cmd_v = cmd[:, 0], cmd[:, 1]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})

    # Top: command vs. measurements
    if len(odom) or len(gyro) or len(cmd):
        t_end = max(a[-1, 0] for a in (cmd, odom, gyro) if len(a))
        t_dense = np.linspace(0.0, t_end, 2000)
        ax1.plot(t_dense, cmd_zoh(cmd_t, cmd_v, t_dense), "k-", lw=2,
                 label="cmd_vel angular.z (as held by firmware)")
    if len(odom):
        ax1.plot(odom[:, 0], odom[:, 1], "-", color="tab:blue", lw=1.2,
                 label="/odom twist angular.z (encoders)")
    if len(gyro):
        ax1.plot(gyro[:, 0], gyro[:, 1], "-", color="tab:orange", lw=1.2,
                 label="/gyroodom twist angular.z (IMU gyro)")
    ax1.set_ylabel("angular velocity [rad/s]")
    ax1.set_title("Commanded vs. measured angular velocity" + title_suffix)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right")

    # Bottom: tracking error
    if len(odom):
        ax2.plot(odom[:, 0], odom[:, 1] - cmd_zoh(cmd_t, cmd_v, odom[:, 0]),
                 color="tab:blue", lw=1, label="odom − cmd")
    if len(gyro):
        ax2.plot(gyro[:, 0], gyro[:, 1] - cmd_zoh(cmd_t, cmd_v, gyro[:, 0]),
                 color="tab:orange", lw=1, label="gyro − cmd")
    ax2.axhline(0.0, color="k", lw=0.8)
    ax2.set_xlabel("time [s]")
    ax2.set_ylabel("error [rad/s]")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)

    return ["Tracking summary:",
            stats("odom", odom[:, 0], odom[:, 1], cmd_t, cmd_v),
            stats("gyroodom", gyro[:, 0], gyro[:, 1], cmd_t, cmd_v)]


def integrate_cmd(cmd_t, cmd_v, t):
    """Ideal heading change [rad] at times t: integral of the firmware-held
    command (zero-order hold + timeout), starting from 0 at t[0]."""
    if len(t) == 0:
        return np.zeros(0)
    dense = np.arange(t[0], t[-1] + 1e-3, 1e-3)
    wz = cmd_zoh(cmd_t, cmd_v, dense)
    theta = np.concatenate(([0.0], np.cumsum(wz[:-1] * np.diff(dense))))
    return np.interp(t, dense, theta)


def rel_unwrapped(theta):
    """Unwrap [-pi, pi] heading and make it relative to the first sample."""
    if len(theta) == 0:
        return theta
    u = np.unwrap(theta)
    return u - u[0]


def plot_orientation(path, rec, title_suffix=""):
    """Second figure: heading change vs. time, all relative to recording start."""
    cmd = np.array(rec.cmd) if rec.cmd else np.empty((0, 2))
    odom = np.array(rec.odom) if rec.odom else np.empty((0, 3))
    gyro = np.array(rec.gyro) if rec.gyro else np.empty((0, 3))
    cmd_t, cmd_v = cmd[:, 0], cmd[:, 1]

    series = [a for a in (odom, gyro) if len(a)]
    if not series:
        return ["Orientation: no /odom or /gyroodom data"]
    t0 = min(a[0, 0] for a in series)
    t_end = max(a[-1, 0] for a in series)
    t_dense = np.linspace(t0, t_end, 2000)
    ideal_dense = integrate_cmd(cmd_t, cmd_v, t_dense)

    curves = []  # (label, t, theta_rel_deg, style, color)
    if len(odom):
        curves.append(("/odom theta (encoders)", odom[:, 0],
                       np.degrees(rel_unwrapped(odom[:, 2])), "-", "tab:blue"))
    if len(gyro):
        curves.append(("/gyroodom theta (gyro-fused)", gyro[:, 0],
                       np.degrees(rel_unwrapped(gyro[:, 2])), "-", "tab:orange"))
        # Independent check: integrate the raw gyro rate we received.
        gt, gw = gyro[:, 0], gyro[:, 1]
        g_int = np.concatenate(([0.0], np.cumsum(0.5 * (gw[1:] + gw[:-1]) * np.diff(gt))))
        curves.append(("∫ IMU gyro rate (from /gyroodom twist, 25 Hz)", gt,
                       np.degrees(g_int), "--", "tab:green"))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    ax1.plot(t_dense, np.degrees(ideal_dense), "k-", lw=2,
             label="ideal (∫ cmd_vel angular.z)")
    for label, t, th, ls, c in curves:
        ax1.plot(t, th, ls, color=c, lw=1.4, label=label)
    ax1.set_ylabel("heading change [deg]")
    ax1.set_title("Heading: ideal vs. odometry" + title_suffix)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left")

    for label, t, th, ls, c in curves:
        ideal = np.degrees(integrate_cmd(cmd_t, cmd_v, np.concatenate(([t0], t))))[1:]
        ax2.plot(t, th - ideal, ls, color=c, lw=1.2, label=label.split(" (")[0] + " − ideal")
    ax2.axhline(0.0, color="k", lw=0.8)
    ax2.set_xlabel("time [s]")
    ax2.set_ylabel("error [deg]")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)

    lines = ["Total heading change over the run:",
             f"  {'ideal':9s}: {np.degrees(ideal_dense[-1]):8.1f} deg"]
    for label, t, th, _, _ in curves:
        name = label.split(" (")[0]
        lines.append(f"  {name:9s}: {th[-1]:8.1f} deg")
    return lines


def make_run_dir(root):
    """Create plots/logs/run_<timestamp>[_N] without touching existing runs."""
    os.makedirs(root, exist_ok=True)
    base = os.path.join(root, "run_" + time.strftime("%Y%m%d_%H%M%S"))
    path, n = base, 1
    while True:
        try:
            os.makedirs(path)  # fails if it already exists
            return path
        except FileExistsError:
            path = f"{base}_{n}"
            n += 1


def dump_live_params(path):
    """Save the gains currently on the robot. Returns parsed dict or None."""
    try:
        out = subprocess.run(["ros2", "param", "dump", PARAM_NODE],
                             capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired) as e:
        print(f"[WARN] could not dump live params: {e}")
        return None
    if out.returncode != 0 or not out.stdout.strip():
        print(f"[WARN] could not dump live params: {out.stderr.strip()}")
        return None
    with open(path, "w") as f:
        f.write(out.stdout)
    try:
        import yaml
        return yaml.safe_load(out.stdout)
    except Exception:
        return None


def flatten(d, prefix=""):
    """{'a': {'b': 1}} -> {'a.b': 1}"""
    flat = {}
    for k, v in (d or {}).items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            flat.update(flatten(v, key + "."))
        else:
            flat[key] = v
    return flat


def compare_params(yaml_path, live):
    """Lines describing YAML values that differ from what the robot runs."""
    if live is None or not os.path.isfile(yaml_path):
        return []
    try:
        import yaml
        with open(yaml_path) as f:
            file_params = yaml.safe_load(f)
    except Exception as e:
        return [f"[WARN] could not parse {yaml_path}: {e}"]
    want = flatten(next(iter(file_params.values()))["ros__parameters"])
    have = flatten(next(iter(live.values()))["ros__parameters"])
    diffs = []
    for k, v in sorted(want.items()):
        h = have.get(k)
        if h is None or abs(float(h) - float(v)) > 1e-6:
            diffs.append(f"  {k}: yaml={v} live={h}")
    if diffs:
        return ["[WARN] mbot_classic_pid.yaml does NOT match the gains on the robot "
                "(this run used the live values):"] + diffs
    return ["mbot_classic_pid.yaml matches the gains on the robot."]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--script", default=DEFAULT_SCRIPT,
                        help="cmd_vel test script to run (default: python-tests/step_cmd_test.py)")
    parser.add_argument("--log-root", default=DEFAULT_LOG_ROOT,
                        help="parent folder for per-run log folders (default: plots/logs)")
    args = parser.parse_args()

    script = os.path.abspath(args.script)
    if not os.path.isfile(script):
        sys.exit(f"Test script not found: {script}")

    run_dir = make_run_dir(args.log_root)
    print(f"Logging to {run_dir}")
    if os.path.isfile(PID_YAML):
        shutil.copy2(PID_YAML, os.path.join(run_dir, "mbot_classic_pid.yaml"))
    else:
        print(f"[WARN] {PID_YAML} not found; not copied")
    live = dump_live_params(os.path.join(run_dir, "live_params.yaml"))

    rclpy.init()
    rec = AngularVelRecorder()

    print(f"Recording /cmd_vel, /odom, /gyroodom; pre-roll {PRE_ROLL_S:.1f} s ...")
    rec.spin_for(PRE_ROLL_S)

    print(f"Running {script} — keep the robot clear! (Ctrl+C to abort)")
    proc = subprocess.Popen([sys.executable, script])
    aborted = False
    try:
        while proc.poll() is None:
            rclpy.spin_once(rec, timeout_sec=0.02)
        rec.spin_for(POST_ROLL_S)
    except KeyboardInterrupt:
        aborted = True
        print("\nAborted — stopping test script and robot.")
        proc.terminate()
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.kill()
        for _ in range(3):
            rec.stop_pub.publish(Twist())
            time.sleep(0.05)

    if not aborted and proc.returncode != 0:
        print(f"[WARN] test script exited with code {proc.returncode}")

    csv_path = os.path.join(run_dir, "angular_vel.csv")
    png_path = os.path.join(run_dir, "angular_vel.png")
    save_csv(csv_path, rec)
    lines = [f"script: {script}",
             f"samples: cmd_vel={len(rec.cmd)} odom={len(rec.odom)} gyroodom={len(rec.gyro)}"]
    if aborted:
        lines.append("run ABORTED with Ctrl+C")
    lines += plot(png_path, rec, title_suffix=f"  ({os.path.basename(script)})")
    lines += plot_orientation(os.path.join(run_dir, "orientation.png"), rec,
                              title_suffix=f"  ({os.path.basename(script)})")
    lines += compare_params(PID_YAML, live)
    with open(os.path.join(run_dir, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"Saved run to {run_dir}")

    rec.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
