#!/usr/bin/env python3
"""ChemicalSensorBridge — Arduino serial → CL1 electrode stimulation.

Reads normalized chemical sensor data from the Arduino Nano over serial,
maps each sensor channel to a CL1 encoding electrode, and drives
stimulation via the existing CL1 cloud bridge.

Updated for final 8-sensor layout:
    A0: MQ-135 (air quality)  → Electrode 1
    A1: MQ-3  (alcohol)       → Electrode 2
    A2: MQ-2  (smoke)         → Electrode 3
    A3: MQ-9  (CO)            → Electrode 5
    A4: pH                    → Electrode 6
    A5: TDS                   → Electrode 8
    A6: Turbidity             → Electrode 9
    A7: MQ-8  (hydrogen)      → Electrode 10

Usage:
    # Standalone test (just prints sensor data):
    python chemical_sensor_bridge.py --port /dev/tty.wchusbserial1410 --test

    # With CL1 (runs closed-loop smell/taste → neuron experiment):
    python chemical_sensor_bridge.py --port /dev/tty.wchusbserial1410

    # Auto-detect Arduino port:
    python chemical_sensor_bridge.py --auto
"""

import argparse
import json
import logging
import os
import signal
import sys
import time
from collections import deque
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import serial
    import serial.tools.list_ports
except ImportError:
    print("Install pyserial: pip install pyserial --break-system-packages")
    sys.exit(1)

try:
    import h5py
    HAS_H5PY = True
except ImportError:
    HAS_H5PY = False
    print("Warning: h5py not installed, logging disabled. pip install h5py")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("ChemBridge")

# ─── Sensor → Electrode mapping (UPDATED for 8-sensor layout) ────────────
# CL1 encoding electrodes: [1, 2, 3, 5, 6, 8, 9, 10]

SENSOR_ELECTRODE_MAP = {
    "mq135":  1,   # Air quality (orange cap) → electrode 1
    "mq3":    2,   # Alcohol vapor → electrode 2
    "mq2":    3,   # Smoke/combustibles → electrode 3
    "mq9":    5,   # CO / combustible gases → electrode 5
    "ph":     6,   # Acidity → electrode 6
    "tds":    8,   # Dissolved solids → electrode 8
    "turb":   9,   # Turbidity → electrode 9
    "mq8":    10,  # Hydrogen → electrode 10
}

SENSOR_NAMES = list(SENSOR_ELECTRODE_MAP.keys())

# ─── Stimulation parameters ───────────────────────────────────────────────
MAX_AMPLITUDE_UA = 3.0   # Maximum biphasic pulse amplitude (µA)
MIN_AMPLITUDE_UA = 0.0   # Minimum (no signal)
STIM_FREQUENCY_HZ = 20.0 # Base stimulation frequency
READ_DURATION_MS = 100.0  # Spike recording window after stim


class ChemicalSensorBridge:
    """Reads chemical sensors from Arduino, drives CL1 stimulation."""

    def __init__(
        self,
        port: str,
        baudrate: int = 115200,
        max_amplitude_ua: float = MAX_AMPLITUDE_UA,
        stim_freq_hz: float = STIM_FREQUENCY_HZ,
        read_duration_ms: float = READ_DURATION_MS,
        log_dir: str = "chem_logs",
    ):
        self.port = port
        self.baudrate = baudrate
        self.max_amp = max_amplitude_ua
        self.stim_freq = stim_freq_hz
        self.read_duration_ms = read_duration_ms
        self.log_dir = log_dir

        self._serial: Optional[serial.Serial] = None
        self._cloud_bridge = None
        self._running = False

        # Rolling buffer for spike analysis
        self._spike_history: deque = deque(maxlen=500)
        self._sensor_history: deque = deque(maxlen=500)
        self._cycle_count = 0

        # HDF5 logger
        self._h5file = None
        self._h5_sensor_ds = None
        self._h5_spike_ds = None
        self._h5_idx = 0

    # ─── Connection ───────────────────────────────────────────────────

    def connect_serial(self) -> bool:
        """Open serial connection to Arduino."""
        try:
            self._serial = serial.Serial(
                self.port,
                self.baudrate,
                timeout=2.0,
            )
            time.sleep(2.0)  # Arduino resets on serial connect
            self._serial.reset_input_buffer()
            log.info(f"Serial connected: {self.port} @ {self.baudrate}")

            # Wait for ready message
            for _ in range(20):
                line = self._serial.readline().decode("utf-8", errors="ignore").strip()
                if line:
                    log.info(f"Arduino: {line}")
                    if '"ready"' in line:
                        return True
            log.warning("Arduino didn't send ready message, continuing anyway")
            return True
        except serial.SerialException as e:
            log.error(f"Serial connection failed: {e}")
            return False

    def connect_cl1(self, host: str = None, kernel_id: str = None, token: str = None):
        """Connect to CL1 via cloud bridge."""
        sys.path.insert(0, os.path.expanduser("~/Documents/Dev/BioLLM_MC/minecraft_CL1"))
        from minecraft_ai.cl1.cloud_bridge import CL1CloudBridge, DEFAULT_CL1_HOST

        self._cloud_bridge = CL1CloudBridge(
            host=host or DEFAULT_CL1_HOST,
            kernel_id=kernel_id,
            token=token,
            loop_hz=100,
        )
        self._cloud_bridge.connect()
        log.info("CL1 cloud bridge connected")

    # ─── Calibration ──────────────────────────────────────────────────

    def calibrate_baseline(self):
        """Tell Arduino to capture current readings as baseline (clean air)."""
        if self._serial and self._serial.is_open:
            self._serial.write(b"CAL\n")
            log.info("Sent CAL command — baseline captured")
            time.sleep(0.5)
            line = self._serial.readline().decode("utf-8", errors="ignore").strip()
            if line:
                log.info(f"Arduino: {line}")

    def reset_baseline(self):
        """Reset Arduino baselines to zero."""
        if self._serial and self._serial.is_open:
            self._serial.write(b"RST\n")
            log.info("Sent RST command — baselines cleared")

    # ─── Core loop ────────────────────────────────────────────────────

    def read_sensors(self) -> Optional[Dict[str, float]]:
        """Read one JSON packet from Arduino. Returns sensor dict or None."""
        if not self._serial or not self._serial.is_open:
            return None

        try:
            line = self._serial.readline().decode("utf-8", errors="ignore").strip()
            if not line or not line.startswith("{"):
                return None
            data = json.loads(line)
            # Validate expected keys
            if "mq135" not in data:
                return None
            return data
        except (json.JSONDecodeError, UnicodeDecodeError):
            return None

    def sensors_to_amplitudes(self, sensor_data: Dict[str, float]) -> Dict[int, float]:
        """Convert sensor readings to per-electrode amplitude dict."""
        amplitudes = {}
        for sensor_name, electrode in SENSOR_ELECTRODE_MAP.items():
            value = sensor_data.get(sensor_name, 0.0)
            amp = float(np.clip(value * self.max_amp, 0.0, self.max_amp))
            amplitudes[electrode] = amp
        return amplitudes

    def stimulate_cl1(self, electrode_amplitudes: Dict[int, float]) -> Optional[Dict]:
        """Send stimulation to CL1 and read spike response."""
        if self._cloud_bridge is None:
            return None

        from minecraft_ai.cl1.channel_mapping import CHANNEL_GROUPS

        encoding_channels = CHANNEL_GROUPS["encoding"]  # [1,2,3,5,6,8,9,10]

        # Build per-channel amplitude list matching encoding channel order
        channel_amps = []
        for ch in encoding_channels:
            channel_amps.append(electrode_amplitudes.get(ch, 0.0))

        amp_str = ",".join(f"{a:.3f}" for a in channel_amps)
        ch_str = ",".join(str(c) for c in encoding_channels)
        read_sec = self.read_duration_ms / 1000.0

        code = (
            f"import json\n"
            f"_amps=[{amp_str}]\n"
            f"_chs=[{ch_str}]\n"
            f"_r={{}}\n"
            f"for _i,(_c,_a) in enumerate(zip(_chs,_amps)):\n"
            f"  if _a>0.01:\n"
            f"    _n.stim(cl.ChannelSet(_c),"
            f"cl.StimDesign(180,-_a,180,_a),"
            f"cl.BurstDesign(max(1,int({self.stim_freq:.1f}*{read_sec:.3f})),{self.stim_freq:.1f}))\n"
            f"for _t in _n.loop(500,stop_after_seconds={read_sec},ignore_jitter=True):\n"
            f"  for _s in _t.analysis.spikes:\n"
            f"    _r[_s.channel]=_r.get(_s.channel,0)+1\n"
            f"print('SPIKES|'+json.dumps(_r))\n"
        )

        try:
            result = self._cloud_bridge._execute(code, timeout=max(8, read_sec * 3 + 5))
            if "SPIKES|" in result:
                json_part = result.split("SPIKES|", 1)[1].strip()
                return json.loads(json_part)
        except Exception as e:
            log.warning(f"CL1 stim failed: {e}")

        return None

    # ─── Logging ──────────────────────────────────────────────────────

    def _init_logger(self):
        """Initialize HDF5 logger."""
        if not HAS_H5PY:
            return

        os.makedirs(self.log_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(self.log_dir, f"chem_experiment_{timestamp}.h5")

        self._h5file = h5py.File(path, "w")
        self._h5file.attrs["start_time"] = timestamp
        self._h5file.attrs["sensors"] = json.dumps(SENSOR_NAMES)
        self._h5file.attrs["electrode_map"] = json.dumps(
            {k: v for k, v in SENSOR_ELECTRODE_MAP.items()}
        )
        self._h5file.attrs["max_amplitude_ua"] = self.max_amp
        self._h5file.attrs["stim_freq_hz"] = self.stim_freq

        # Resizable datasets
        self._h5_sensor_ds = self._h5file.create_dataset(
            "sensor_readings",
            shape=(0, len(SENSOR_NAMES) + 1),  # +1 for timestamp
            maxshape=(None, len(SENSOR_NAMES) + 1),
            dtype="float32",
            chunks=(100, len(SENSOR_NAMES) + 1),
        )
        self._h5_spike_ds = self._h5file.create_dataset(
            "spike_counts",
            shape=(0, 64),
            maxshape=(None, 64),
            dtype="int32",
            chunks=(100, 64),
        )
        self._h5_idx = 0
        log.info(f"Logging to {path}")

    def _log_cycle(self, sensor_data: Dict, spike_data: Optional[Dict]):
        """Append one cycle of data to HDF5."""
        if self._h5file is None:
            return

        sensor_row = [sensor_data.get(s, 0.0) for s in SENSOR_NAMES]
        sensor_row.append(sensor_data.get("ms", 0) / 1000.0)

        spike_row = np.zeros(64, dtype=np.int32)
        if spike_data:
            for ch_str, count in spike_data.items():
                ch = int(ch_str)
                if 0 <= ch < 64:
                    spike_row[ch] = int(count)

        n = self._h5_idx + 1
        self._h5_sensor_ds.resize(n, axis=0)
        self._h5_spike_ds.resize(n, axis=0)
        self._h5_sensor_ds[self._h5_idx] = sensor_row
        self._h5_spike_ds[self._h5_idx] = spike_row
        self._h5_idx = n

        if n % 50 == 0:
            self._h5file.flush()

    # ─── Main experiment loop ─────────────────────────────────────────

    def run_test(self):
        """Test mode: just print sensor readings, no CL1."""
        log.info("=== TEST MODE — sensor readings only ===")
        self._running = True

        while self._running:
            data = self.read_sensors()
            if data is None:
                continue

            amps = self.sensors_to_amplitudes(data)
            amp_str = "  ".join(
                f"e{el}:{a:.2f}uA" for el, a in sorted(amps.items())
            )
            log.info(
                f"MQ135={data.get('mq135',0):.3f} "
                f"MQ3={data.get('mq3',0):.3f} "
                f"MQ2={data.get('mq2',0):.3f} "
                f"MQ9={data.get('mq9',0):.3f} "
                f"pH={data.get('ph',0):.3f} "
                f"TDS={data.get('tds',0):.3f} "
                f"Turb={data.get('turb',0):.3f} "
                f"MQ8={data.get('mq8',0):.3f} "
                f"→ {amp_str}"
            )

    def run_experiment(self, duration_s: float = 300.0):
        """Full experiment: sensors → CL1 stim → spike recording."""
        log.info(f"=== CHEMICAL SENSOR EXPERIMENT — {duration_s}s ===")
        self._init_logger()
        self._running = True
        start = time.time()

        while self._running and (time.time() - start) < duration_s:
            sensor_data = self.read_sensors()
            if sensor_data is None:
                continue

            self._cycle_count += 1
            electrode_amps = self.sensors_to_amplitudes(sensor_data)
            spike_data = self.stimulate_cl1(electrode_amps)

            self._log_cycle(sensor_data, spike_data)
            self._sensor_history.append(sensor_data)
            if spike_data:
                self._spike_history.append(spike_data)

            if self._cycle_count % 10 == 0:
                total_spikes = sum(
                    sum(int(v) for v in s.values())
                    for s in list(self._spike_history)[-10:]
                )
                dominant = max(
                    (k for k in sensor_data if k not in ("ms", "intensity")),
                    key=lambda k: sensor_data.get(k, 0),
                    default="none"
                )
                log.info(
                    f"Cycle {self._cycle_count:>5d} | "
                    f"dominant={dominant}({sensor_data.get(dominant, 0):.3f}) | "
                    f"spikes(last10)={total_spikes} | "
                    f"elapsed={time.time()-start:.0f}s"
                )

        elapsed = time.time() - start
        log.info(f"Experiment complete: {self._cycle_count} cycles in {elapsed:.1f}s")
        if self._h5file:
            self._h5file.attrs["end_time"] = datetime.now().strftime("%Y%m%d_%H%M%S")
            self._h5file.attrs["total_cycles"] = self._cycle_count
            self._h5file.close()
            log.info("HDF5 log saved")

    def stop(self):
        self._running = False

    def disconnect(self):
        if self._serial and self._serial.is_open:
            self._serial.close()
        if self._cloud_bridge:
            self._cloud_bridge.disconnect()
        if self._h5file:
            self._h5file.close()


# ─── Auto-detect Arduino port ────────────────────────────────────────────

def find_arduino_port() -> Optional[str]:
    """Auto-detect Arduino Nano (CH340) serial port."""
    ports = serial.tools.list_ports.comports()
    for p in ports:
        desc = (p.description or "").lower()
        mfg = (p.manufacturer or "").lower()
        if any(k in desc for k in ["ch340", "ch341", "arduino", "wch"]):
            return p.device
        if any(k in mfg for k in ["wch", "1a86"]):
            return p.device
    for p in ports:
        if "wchusbserial" in (p.device or ""):
            return p.device
        if "usbmodem" in (p.device or ""):
            return p.device
    return None


# ─── CLI ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="BioLLM Chemical Sensor Bridge")
    parser.add_argument("--port", type=str, help="Arduino serial port")
    parser.add_argument("--auto", action="store_true", help="Auto-detect Arduino")
    parser.add_argument("--test", action="store_true", help="Test mode (no CL1)")
    parser.add_argument("--calibrate", action="store_true", help="Calibrate baseline on start")
    parser.add_argument("--duration", type=float, default=300.0, help="Experiment duration (s)")
    parser.add_argument("--max-amp", type=float, default=MAX_AMPLITUDE_UA, help="Max stim amplitude (uA)")
    parser.add_argument("--cl1-host", type=str, default=None, help="CL1 cloud host")
    parser.add_argument("--kernel-id", type=str, default=None, help="CL1 Jupyter kernel ID")
    args = parser.parse_args()

    port = args.port
    if args.auto or port is None:
        port = find_arduino_port()
        if port is None:
            log.error("No Arduino found. Plug it in or specify --port")
            sys.exit(1)
        log.info(f"Auto-detected Arduino: {port}")

    bridge = ChemicalSensorBridge(
        port=port,
        max_amplitude_ua=args.max_amp,
    )

    def sigint(sig, frame):
        log.info("Stopping...")
        bridge.stop()
    signal.signal(signal.SIGINT, sigint)

    if not bridge.connect_serial():
        sys.exit(1)

    if args.calibrate:
        log.info("Calibrating — ensure clean air / neutral liquid...")
        time.sleep(2.0)
        bridge.calibrate_baseline()

    if args.test:
        bridge.run_test()
    else:
        bridge.connect_cl1(host=args.cl1_host, kernel_id=args.kernel_id)
        bridge.run_experiment(duration_s=args.duration)

    bridge.disconnect()


if __name__ == "__main__":
    main()
