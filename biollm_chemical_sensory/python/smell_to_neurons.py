#!/usr/bin/env python3
"""Smell-to-Neurons Bridge — Arduino sensors → CL1 biological neural stimulation.

Reads MQ-3 (alcohol) and MQ-135 (VOCs) from Arduino, connects to Cortical
Labs CL1 via Cloudflare WARP, and stimulates biological neurons ONLY when
sensor readings are RISING (rate of change > 0).

- Flat or falling → NO stimulation (neurons rest)
- Rising → stimulate proportionally to rate of increase
- Faster rise → more channels (up to 25) at higher amplitude (up to 3µA)

Usage:
    python smell_to_neurons.py --test        # Sensors only
    python smell_to_neurons.py               # Live with CL1
    python smell_to_neurons.py --calibrate   # Calibrate first
"""

import argparse
import json
import logging
import os
import random
import serial
import serial.tools.list_ports
import sys
import time
import numpy as np
from collections import deque

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("SmellToNeurons")

# ─── Config ──────────────────────────────────────────────────────────────

CL1_HOST = "cl1-2544-144.device.cloud.corticallabs.com"

MAX_AMPLITUDE_UA = 3.0
MIN_AMPLITUDE_UA = 0.1
STIM_PHASE_US = 180
STIM_FREQ_HZ = 20.0
READ_DURATION_S = 0.1
MAX_STIM_CHANNELS = 25

ALL_CHANNELS = [ch for ch in range(64) if ch not in {0, 4, 7, 56, 63}]

# Rate-of-change window: how many recent readings to track
RATE_WINDOW = 5


# ─── Arduino ─────────────────────────────────────────────────────────────

def find_arduino():
    for p in serial.tools.list_ports.comports():
        if p.vid == 0x1A86:
            return p.device
    for p in serial.tools.list_ports.comports():
        if "usbserial" in p.device.lower():
            return p.device
    return None


def read_sensors(ser):
    try:
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        if line.startswith("{") and "mq3" in line:
            return json.loads(line)
    except (json.JSONDecodeError, UnicodeDecodeError):
        pass
    return None


# ─── Rate-of-Change Tracker ─────────────────────────────────────────────

class RateTracker:
    """Tracks sensor values and computes rate of change."""

    def __init__(self, window=RATE_WINDOW):
        self.mq3_history = deque(maxlen=window)
        self.mq135_history = deque(maxlen=window)

    def update(self, mq3, mq135):
        self.mq3_history.append(mq3)
        self.mq135_history.append(mq135)

    def get_rate(self):
        """Compute rate of change for each sensor.

        Returns (mq3_rate, mq135_rate, combined_rate).
        Positive = rising, negative = falling, zero = flat.
        """
        mq3_rate = self._slope(self.mq3_history)
        mq135_rate = self._slope(self.mq135_history)
        combined = 0.7 * mq3_rate + 0.3 * mq135_rate
        return mq3_rate, mq135_rate, combined

    def _slope(self, hist):
        if len(hist) < 3:
            return 0.0
        vals = list(hist)
        x = np.arange(len(vals))
        slope = np.polyfit(x, vals, 1)[0]
        return float(slope)

    def is_rising(self):
        _, _, combined = self.get_rate()
        return combined > 0.0001  # Small threshold to ignore noise


# ─── Stim Plan ───────────────────────────────────────────────────────────

def compute_stim_plan(rate):
    """Map rate of increase to stimulation plan.

    rate ≤ 0 → no stimulation
    rate > 0 → channels and amplitude scale with rate magnitude
    """
    if rate <= 0.0001:
        return {}

    # Normalize rate: typical sensor rate-of-change is 0.001-0.05 per tick
    # Scale to 0-1 range
    intensity = min(1.0, rate / 0.02)

    n_channels = max(1, int(intensity * MAX_STIM_CHANNELS))
    base_amp = MIN_AMPLITUDE_UA + intensity * (MAX_AMPLITUDE_UA - MIN_AMPLITUDE_UA)

    channels = random.sample(ALL_CHANNELS, min(n_channels, len(ALL_CHANNELS)))

    plan = {}
    for ch in channels:
        amp = min(MAX_AMPLITUDE_UA, base_amp * random.uniform(0.8, 1.2))
        plan[ch] = round(amp, 3)

    return plan


# ─── CL1 Bridge ──────────────────────────────────────────────────────────

class CL1Bridge:
    def __init__(self, host):
        self.host = host
        self._bridge = None

    def connect(self):
        sys.path.insert(0, os.path.expanduser(
            "~/Documents/Dev/BioLLM_MC/minecraft_CL1"
        ))
        from minecraft_ai.cl1.cloud_bridge import CL1CloudBridge
        self._bridge = CL1CloudBridge(host=self.host)
        self._bridge.connect()
        log.info(f"CL1 connected: {self.host}")
        return True

    def stimulate(self, channel_amps):
        if self._bridge is None or not channel_amps:
            return {}

        stim_lines = []
        for ch, amp in channel_amps.items():
            amp = min(amp, MAX_AMPLITUDE_UA)
            if amp < MIN_AMPLITUDE_UA:
                continue
            stim_lines.append(
                f"_n.stim(cl.ChannelSet({ch}),"
                f"cl.StimDesign({STIM_PHASE_US},-{amp:.3f},{STIM_PHASE_US},{amp:.3f}),"
                f"cl.BurstDesign({max(1, int(STIM_FREQ_HZ * READ_DURATION_S))},{STIM_FREQ_HZ}))"
            )

        if not stim_lines:
            return {}

        stim_block = "\n".join(stim_lines)
        code = (
            f"import json\n_r={{}}\n{stim_block}\n"
            f"for _t in _n.loop(500,stop_after_seconds={READ_DURATION_S},ignore_jitter=True):\n"
            f"  for _s in _t.analysis.spikes:\n"
            f"    _r[_s.channel]=_r.get(_s.channel,0)+1\n"
            f"print('SPIKES|'+json.dumps(_r))\n"
        )

        try:
            result = self._bridge._execute(code, timeout=15)
            if "SPIKES|" in result:
                return {int(k): int(v) for k, v in
                        json.loads(result.split("SPIKES|", 1)[1].strip()).items()}
        except Exception as e:
            log.warning(f"Stim error: {e}")
        return {}

    def disconnect(self):
        if self._bridge:
            try:
                self._bridge.disconnect()
            except:
                pass


# ─── Main ────────────────────────────────────────────────────────────────

def run(port=None, test_mode=False, calibrate=False, host=CL1_HOST):
    if port is None:
        port = find_arduino()
    if port is None:
        log.error("No Arduino found.")
        return

    log.info(f"Opening {port}...")
    ser = serial.Serial(port, 115200, timeout=2.0)
    time.sleep(3.0)
    ser.reset_input_buffer()

    # Wait for data
    for _ in range(20):
        if read_sensors(ser):
            break
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        if line:
            log.info(f"Arduino: {line}")

    ser.write(b"RST\n")
    ser.flush()
    time.sleep(0.3)

    # Calibrate
    if calibrate:
        log.info("Calibrating (2s)...")
        time.sleep(2.0)
        ser.write(b"CAL\n")
        ser.flush()
        time.sleep(0.5)
        log.info("Baselines captured.")

    # CL1
    cl1 = None
    if not test_mode:
        try:
            cl1 = CL1Bridge(host)
            cl1.connect()
        except Exception as e:
            log.warning(f"CL1 failed: {e} — sensor-only mode")
            cl1 = None

    tracker = RateTracker()

    log.info("")
    log.info("=" * 70)
    log.info("  SMELL → NEURONS  |  Rate-of-change driven stimulation")
    log.info("  Rising sensors → stimulate  |  Flat/falling → neurons rest")
    log.info("  MQ-3 (alcohol) + MQ-135 (VOCs) → up to 25 channels @ 3µA")
    if cl1:
        log.info(f"  CL1: {host} (LIVE via Cloudflare WARP)")
    else:
        log.info("  Mode: SENSOR TEST (no CL1)")
    log.info("=" * 70)
    log.info("")

    cycle = 0
    total_spikes = 0

    try:
        while True:
            data = read_sensors(ser)
            if data is None:
                continue

            cycle += 1
            mq3 = max(0.0, data.get("mq3", 0.0))
            mq135 = max(0.0, data.get("mq135", 0.0))

            tracker.update(mq3, mq135)
            mq3_rate, mq135_rate, combined_rate = tracker.get_rate()
            rising = tracker.is_rising()

            if not rising:
                # No stimulation — sensors flat or falling
                direction = "FLAT" if abs(combined_rate) < 0.0001 else "DOWN"
                log.info(
                    f"[{cycle:4d}] MQ3={mq3:.4f} MQ135={mq135:.4f} "
                    f"rate={combined_rate:+.5f} [{direction}] → rest"
                )
                continue

            # Rising — compute stimulation
            plan = compute_stim_plan(combined_rate)
            n_ch = len(plan)
            mean_amp = np.mean(list(plan.values())) if plan else 0.0

            if cl1 and plan:
                spikes = cl1.stimulate(plan)
                ns = sum(spikes.values())
                total_spikes += ns
                top = sorted(spikes.items(), key=lambda x: x[1], reverse=True)[:3]
                top_str = " ".join(f"ch{k}:{v}" for k, v in top)
                log.info(
                    f"[{cycle:4d}] MQ3={mq3:.4f} MQ135={mq135:.4f} "
                    f"rate={combined_rate:+.5f} [RISE] → "
                    f"{n_ch}ch@{mean_amp:.1f}µA → {ns} SPIKES [{top_str}] "
                    f"total:{total_spikes}"
                )
            else:
                log.info(
                    f"[{cycle:4d}] MQ3={mq3:.4f} MQ135={mq135:.4f} "
                    f"rate={combined_rate:+.5f} [RISE] → "
                    f"would stim {n_ch}ch@{mean_amp:.1f}µA"
                )

            if cycle % 50 == 0:
                log.info(f"  --- {cycle} cycles | {total_spikes} total spikes ---")

    except KeyboardInterrupt:
        log.info("\nStopping...")
    finally:
        ser.close()
        if cl1:
            cl1.disconnect()
        log.info(f"Done. {cycle} cycles, {total_spikes} total spikes.")


def main():
    parser = argparse.ArgumentParser(
        description="Smell-to-Neurons: rate-of-change driven CL1 stimulation"
    )
    parser.add_argument("--port", type=str, help="Arduino serial port")
    parser.add_argument("--test", action="store_true", help="Sensors only, no CL1")
    parser.add_argument("--calibrate", action="store_true", help="Calibrate baselines first")
    parser.add_argument("--host", type=str, default=CL1_HOST, help="CL1 host")
    args = parser.parse_args()

    run(port=args.port, test_mode=args.test, calibrate=args.calibrate, host=args.host)


if __name__ == "__main__":
    main()
