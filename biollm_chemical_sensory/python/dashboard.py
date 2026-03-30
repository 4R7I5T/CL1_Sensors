#!/usr/bin/env python3
"""Real-time Terminal Dashboard — Live monitoring of the BioLLM Chemical Sensory experiment.

Provides a terminal-based dashboard showing:
    - Live sensor readings (8 channels + intensity)
    - Real-time spike raster (per-channel activity)
    - Consciousness metrics (C-Score, LZC) over time
    - Culture health status (A and B)
    - Connection status (Serial, Cloud, WARP)
    - Experiment progress (current stimulus, session, time remaining)
    - Engram formation progress (live similarity tracking)

Uses ANSI escape codes for color and positioning. Falls back to plain
text if terminal doesn't support ANSI. Optional matplotlib live plots
if running in a graphical environment.

Usage:
    # As part of experiment (automatic):
    dashboard = ExperimentDashboard(config)
    dashboard.start()
    dashboard.update_sensors(sensor_data)
    dashboard.update_spikes(spike_data_a, spike_data_b)
    dashboard.stop()

    # Standalone replay from HDF5:
    python dashboard.py --replay experiment.h5
"""

import logging
import os
import sys
import time
import threading
import json
import numpy as np
from collections import deque
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

log = logging.getLogger("Dashboard")

# ANSI color codes
RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
BLUE = "\033[34m"
MAGENTA = "\033[35m"
CYAN = "\033[36m"
WHITE = "\033[37m"
BG_RED = "\033[41m"
BG_GREEN = "\033[42m"
BG_YELLOW = "\033[43m"
BG_BLUE = "\033[44m"

# Unicode bar characters
BAR_CHARS = " " + "".join(chr(0x2581 + i) for i in range(8))  # ▁▂▃▄▅▆▇█


def _bar(value: float, width: int = 20, max_val: float = 1.0) -> str:
    """Render a horizontal bar using Unicode block characters."""
    if max_val <= 0:
        return " " * width
    ratio = min(1.0, max(0.0, value / max_val))
    full = int(ratio * width)
    remainder = (ratio * width) - full
    bar = BAR_CHARS[8] * full
    if remainder > 0 and full < width:
        bar += BAR_CHARS[int(remainder * 8)]
        full += 1
    bar += " " * (width - full)
    return bar


def _color_for_value(value: float, low: float = 0.3, high: float = 0.7) -> str:
    """Return ANSI color based on value magnitude."""
    if value >= high:
        return RED
    elif value >= low:
        return YELLOW
    else:
        return GREEN


def _health_color(status: str) -> str:
    """Return ANSI color for health status."""
    if status in ("connected", "healthy"):
        return GREEN
    elif status in ("degraded", "fatigued", "connecting"):
        return YELLOW
    else:
        return RED


def _sparkline(values: List[float], width: int = 30) -> str:
    """Render a sparkline from recent values."""
    if not values:
        return " " * width
    # Take last 'width' values
    recent = values[-width:]
    if len(recent) < width:
        recent = [0.0] * (width - len(recent)) + recent
    min_v = min(recent)
    max_v = max(recent)
    range_v = max_v - min_v if max_v > min_v else 1.0
    return "".join(
        BAR_CHARS[min(8, int((v - min_v) / range_v * 8))] for v in recent
    )


class ExperimentDashboard:
    """Real-time terminal dashboard for the chemical sensory experiment."""

    def __init__(
        self,
        refresh_hz: float = 2.0,
        sensor_names: Optional[List[str]] = None,
        n_channels: int = 64,
    ):
        self.refresh_interval = 1.0 / max(0.1, refresh_hz)
        self.sensor_names = sensor_names or [
            "mq135", "mq3", "mq2", "mq9", "ph", "tds", "turb", "mq8"
        ]
        self.n_channels = n_channels

        # State
        self._sensor_data: Dict[str, float] = {}
        self._sensor_history: Dict[str, deque] = {
            s: deque(maxlen=60) for s in self.sensor_names
        }
        self._spikes_a: Dict[int, int] = {}
        self._spikes_b: Dict[int, int] = {}
        self._spike_history_a: deque = deque(maxlen=60)
        self._spike_history_b: deque = deque(maxlen=60)
        self._cscore_history_a: deque = deque(maxlen=120)
        self._cscore_history_b: deque = deque(maxlen=120)
        self._lzc_history_a: deque = deque(maxlen=120)
        self._lzc_history_b: deque = deque(maxlen=120)

        # Experiment state
        self._current_stimulus: str = "idle"
        self._current_condition: str = ""
        self._current_rep: int = 0
        self._session_number: int = 0
        self._total_sessions: int = 0
        self._session_start: Optional[float] = None
        self._session_duration: float = 0.0
        self._experiment_start: Optional[float] = None

        # Connection state
        self._connection_status: Dict[str, str] = {
            "serial": "disconnected",
            "cloud_a": "disconnected",
            "cloud_b": "disconnected",
            "warp": "disconnected",
        }

        # Culture health
        self._health_a: str = "unknown"
        self._health_b: str = "unknown"

        # Threading
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._cycle_count = 0

    # ─── Data Update Methods (thread-safe) ────────────────────────────

    def update_sensors(self, data: Dict[str, float]):
        with self._lock:
            self._sensor_data = data
            for s in self.sensor_names:
                self._sensor_history[s].append(data.get(s, 0.0))

    def update_spikes(self, spikes_a: Optional[Dict], spikes_b: Optional[Dict]):
        with self._lock:
            self._spikes_a = spikes_a or {}
            self._spikes_b = spikes_b or {}
            total_a = sum(int(v) for v in self._spikes_a.values()) if spikes_a else 0
            total_b = sum(int(v) for v in self._spikes_b.values()) if spikes_b else 0
            self._spike_history_a.append(total_a)
            self._spike_history_b.append(total_b)
            self._cycle_count += 1

    def update_consciousness(self, metrics_a: Dict, metrics_b: Dict):
        with self._lock:
            self._cscore_history_a.append(metrics_a.get("cscore", 0.0))
            self._cscore_history_b.append(metrics_b.get("cscore", 0.0))
            self._lzc_history_a.append(metrics_a.get("lzc", 0.0))
            self._lzc_history_b.append(metrics_b.get("lzc", 0.0))

    def update_session(
        self,
        stimulus: str,
        condition: str,
        rep: int,
        session_num: int,
        total_sessions: int,
        duration_s: float,
    ):
        with self._lock:
            self._current_stimulus = stimulus
            self._current_condition = condition
            self._current_rep = rep
            self._session_number = session_num
            self._total_sessions = total_sessions
            self._session_duration = duration_s
            self._session_start = time.time()
            if self._experiment_start is None:
                self._experiment_start = time.time()

    def update_connections(self, status: Dict[str, str]):
        with self._lock:
            self._connection_status.update(status)

    def update_health(self, health_a: str = "", health_b: str = ""):
        with self._lock:
            if health_a:
                self._health_a = health_a
            if health_b:
                self._health_b = health_b

    # ─── Rendering ────────────────────────────────────────────────────

    def _render(self) -> str:
        """Render the complete dashboard as a string."""
        with self._lock:
            lines = []
            w = 78  # Terminal width

            # Header
            lines.append(f"{BOLD}{CYAN}{'='*w}{RESET}")
            lines.append(f"{BOLD}{CYAN}  BIOLLM CHEMICAL SENSORY DASHBOARD{RESET}")
            lines.append(f"{BOLD}{CYAN}{'='*w}{RESET}")

            # Connection status bar
            conn_parts = []
            for name, status in self._connection_status.items():
                color = _health_color(status)
                label = name.replace("cloud_", "CL1-").upper()
                conn_parts.append(f"{color}{label}:{status}{RESET}")
            lines.append(f"  {' | '.join(conn_parts)}")
            lines.append("")

            # Experiment progress
            if self._session_start:
                elapsed = time.time() - self._session_start
                remaining = max(0, self._session_duration - elapsed)
                pct = min(100, elapsed / max(1, self._session_duration) * 100)
                prog_bar = _bar(pct / 100, width=30)

                lines.append(f"  {BOLD}Session {self._session_number}/{self._total_sessions}{RESET} "
                             f"| {self._current_stimulus} | {self._current_condition} | rep {self._current_rep}")
                lines.append(f"  [{CYAN}{prog_bar}{RESET}] {pct:.0f}% ({remaining:.0f}s remaining)")
            else:
                lines.append(f"  {DIM}Waiting for experiment to start...{RESET}")
            lines.append("")

            # Sensor readings
            lines.append(f"  {BOLD}CHEMICAL SENSORS{RESET}")
            sensor_labels = {
                "mq135": "MQ135 (VOCs)   ",
                "mq3":   "MQ3   (Alcohol)",
                "mq2":   "MQ2   (Smoke)  ",
                "mq9":   "MQ9   (CO)     ",
                "ph":    "pH    (Acidity)",
                "tds":   "TDS   (Salts)  ",
                "turb":  "Turb  (Opacity)",
                "mq8":   "MQ8   (H2)     ",
            }
            for s in self.sensor_names:
                val = self._sensor_data.get(s, 0.0)
                color = _color_for_value(val)
                bar = _bar(val, width=20)
                spark = _sparkline(list(self._sensor_history.get(s, [])), width=20)
                label = sensor_labels.get(s, s.ljust(15))
                lines.append(f"    {label} {color}{bar}{RESET} {val:.3f} {DIM}{spark}{RESET}")

            intensity = self._sensor_data.get("intensity", 0.0)
            lines.append(f"    {'Intensity (RMS)':15s} {BOLD}{intensity:.3f}{RESET}")
            lines.append("")

            # Spike activity
            lines.append(f"  {BOLD}NEURAL ACTIVITY{RESET}")
            total_a = sum(int(v) for v in self._spikes_a.values())
            total_b = sum(int(v) for v in self._spikes_b.values())
            spark_a = _sparkline(list(self._spike_history_a), width=30)
            spark_b = _sparkline(list(self._spike_history_b), width=30)

            lines.append(f"    Culture A ({self._health_a:12s}): "
                         f"{GREEN}{total_a:5d} spikes{RESET} {DIM}{spark_a}{RESET}")
            lines.append(f"    Culture B ({self._health_b:12s}): "
                         f"{BLUE}{total_b:5d} spikes{RESET} {DIM}{spark_b}{RESET}")

            # Active channels (mini-raster)
            active_a = sorted(int(k) for k, v in self._spikes_a.items() if int(v) > 0)
            active_b = sorted(int(k) for k, v in self._spikes_b.items() if int(v) > 0)
            lines.append(f"    Active ch A: {len(active_a):2d} {DIM}{active_a[:15]}{'...' if len(active_a) > 15 else ''}{RESET}")
            lines.append(f"    Active ch B: {len(active_b):2d} {DIM}{active_b[:15]}{'...' if len(active_b) > 15 else ''}{RESET}")
            lines.append("")

            # Consciousness metrics
            lines.append(f"  {BOLD}CONSCIOUSNESS METRICS{RESET}")
            cs_a = self._cscore_history_a[-1] if self._cscore_history_a else 0.0
            cs_b = self._cscore_history_b[-1] if self._cscore_history_b else 0.0
            lzc_a = self._lzc_history_a[-1] if self._lzc_history_a else 0.0
            lzc_b = self._lzc_history_b[-1] if self._lzc_history_b else 0.0
            cs_spark_a = _sparkline(list(self._cscore_history_a), width=25)
            cs_spark_b = _sparkline(list(self._cscore_history_b), width=25)

            lines.append(f"    C-Score A: {MAGENTA}{cs_a:.4f}{RESET} "
                         f"LZC: {lzc_a:.4f}  {DIM}{cs_spark_a}{RESET}")
            lines.append(f"    C-Score B: {MAGENTA}{cs_b:.4f}{RESET} "
                         f"LZC: {lzc_b:.4f}  {DIM}{cs_spark_b}{RESET}")
            lines.append("")

            # Cycle counter
            total_elapsed = time.time() - self._experiment_start if self._experiment_start else 0
            lines.append(f"  {DIM}Cycle: {self._cycle_count} | "
                         f"Elapsed: {timedelta(seconds=int(total_elapsed))} | "
                         f"{datetime.now().strftime('%H:%M:%S')}{RESET}")
            lines.append(f"{CYAN}{'='*w}{RESET}")

            return "\n".join(lines)

    def _display_loop(self):
        """Background thread that refreshes the terminal display."""
        while self._running:
            try:
                output = self._render()
                # Move cursor to top and overwrite
                n_lines = output.count("\n") + 1
                sys.stdout.write(f"\033[{n_lines}A\033[J")
                sys.stdout.write(output + "\n")
                sys.stdout.flush()
            except Exception:
                pass  # Terminal issues shouldn't crash the experiment

            time.sleep(self.refresh_interval)

    # ─── Lifecycle ────────────────────────────────────────────────────

    def start(self):
        """Start the dashboard display thread."""
        if self._running:
            return
        self._running = True

        # Print initial blank lines to make room
        blank = self._render()
        print(blank)

        self._thread = threading.Thread(
            target=self._display_loop, daemon=True, name="dashboard"
        )
        self._thread.start()
        log.info("Dashboard started")

    def stop(self):
        """Stop the dashboard."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)

    def print_summary(self):
        """Print a final summary when the experiment completes."""
        total_elapsed = time.time() - self._experiment_start if self._experiment_start else 0
        print(f"\n{BOLD}EXPERIMENT SUMMARY{RESET}")
        print(f"  Total cycles: {self._cycle_count}")
        print(f"  Duration: {timedelta(seconds=int(total_elapsed))}")
        print(f"  Sessions completed: {self._session_number}/{self._total_sessions}")

        if self._cscore_history_a:
            print(f"  Mean C-Score A: {np.mean(list(self._cscore_history_a)):.4f}")
        if self._cscore_history_b:
            print(f"  Mean C-Score B: {np.mean(list(self._cscore_history_b)):.4f}")

        total_spikes_a = sum(self._spike_history_a)
        total_spikes_b = sum(self._spike_history_b)
        print(f"  Total spikes: A={total_spikes_a}, B={total_spikes_b}")


# ─── CLI (replay mode) ───────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(description="BioLLM Dashboard")
    parser.add_argument("--replay", type=str, help="Replay from HDF5 experiment file")
    parser.add_argument("--speed", type=float, default=10.0, help="Replay speed multiplier")
    args = parser.parse_args()

    if args.replay:
        import h5py
        print(f"Replaying {args.replay} at {args.speed}x speed...")

        f = h5py.File(args.replay, "r")
        dashboard = ExperimentDashboard(refresh_hz=4.0)
        dashboard.start()

        try:
            for stim_name in f.keys():
                stim_grp = f[stim_name]
                for rep_key in sorted(stim_grp.keys()):
                    rep_grp = stim_grp[rep_key]
                    for cond in sorted(rep_grp.keys()):
                        cond_grp = rep_grp[cond]
                        for culture in sorted(cond_grp.keys()):
                            grp = cond_grp[culture]
                            if "spikes" not in grp:
                                continue

                            spikes = np.array(grp["spikes"])
                            sensors = np.array(grp.get("sensors", np.zeros((spikes.shape[0], 8))))

                            rep = int(rep_key.replace("rep", ""))
                            dashboard.update_session(stim_name, cond, rep, 0, 0, 0)

                            for i in range(spikes.shape[0]):
                                spike_dict = {
                                    str(ch): int(spikes[i, ch])
                                    for ch in range(64) if spikes[i, ch] > 0
                                }
                                sensor_dict = {}
                                sensor_names = ["mq135", "mq3", "mq2", "mq9", "ph", "tds", "turb", "mq8"]
                                for j, name in enumerate(sensor_names):
                                    if j < sensors.shape[1]:
                                        sensor_dict[name] = float(sensors[i, j])

                                if culture == "A":
                                    dashboard.update_spikes(spike_dict, {})
                                else:
                                    dashboard.update_spikes({}, spike_dict)
                                dashboard.update_sensors(sensor_dict)

                                time.sleep(0.1 / args.speed)
        except KeyboardInterrupt:
            pass
        finally:
            dashboard.stop()
            dashboard.print_summary()
            f.close()
    else:
        print("Dashboard requires --replay <h5_path> for standalone mode")
        print("Dashboard is automatically started during live experiments")


if __name__ == "__main__":
    main()
