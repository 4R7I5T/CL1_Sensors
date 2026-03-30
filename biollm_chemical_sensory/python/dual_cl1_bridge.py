#!/usr/bin/env python3
"""DualCL1Bridge — Manage two CL1 cultures simultaneously.

Connects to two separate CL1 devices in the Cortical Cloud and provides
a unified API for stimulating both with identical or independent patterns,
reading spike responses, and tracking per-culture health metrics.

Architecture:
    Arduino (chemical sensors)
        |
        v
    ChemicalSensorBridge (normalization + amplitude mapping)
        |
        v
    DualCL1Bridge
        ├── CL1CloudBridge (Culture A: e.g. CL1-2544-144)
        └── CL1CloudBridge (Culture B: e.g. CL1-XXXX-YYY)

Both cultures receive IDENTICAL stimulation patterns (same electrode mapping,
same amplitudes) so that spike response differences are attributable to
the cultures themselves, not stimulation variance.
"""

import json
import logging
import os
import sys
import time
import uuid
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime

# Import the existing cloud bridge from the project
sys.path.insert(0, os.path.expanduser("~/Documents/Dev/BioLLM_MC/minecraft_CL1"))
from minecraft_ai.cl1.cloud_bridge import CL1CloudBridge
from minecraft_ai.cl1.channel_mapping import (
    CHANNEL_GROUPS, GROUP_NAMES, NUM_CHANNEL_GROUPS,
    DEAD_ELECTRODES, ALL_USABLE,
)

log = logging.getLogger("DualCL1")

# Encoding electrodes used for chemical sensory input
ENCODING_ELECTRODES = CHANNEL_GROUPS["encoding"]  # [1,2,3,5,6,8,9,10]

# Sensor-to-electrode assignment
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


@dataclass
class CultureHealth:
    """Health snapshot for a single CL1 culture."""
    culture_id: str
    timestamp: str = ""
    spontaneous_spike_rate: float = 0.0
    active_channels: int = 0
    responsive_channels: int = 0
    total_spikes_recorded: int = 0
    stim_count: int = 0
    mean_latency_ms: float = 0.0
    health_status: str = "unknown"  # "healthy", "fatigued", "unresponsive"

    def to_dict(self) -> dict:
        return {
            "culture_id": self.culture_id,
            "timestamp": self.timestamp,
            "spontaneous_spike_rate": self.spontaneous_spike_rate,
            "active_channels": self.active_channels,
            "responsive_channels": self.responsive_channels,
            "total_spikes_recorded": self.total_spikes_recorded,
            "stim_count": self.stim_count,
            "mean_latency_ms": self.mean_latency_ms,
            "health_status": self.health_status,
        }


@dataclass
class CultureConfig:
    """Connection config for one CL1 culture."""
    culture_id: str
    host: str
    kernel_id: Optional[str] = None
    token: Optional[str] = None
    label: str = ""  # Human-readable label like "Culture A" or "Primary"


class DualCL1Bridge:
    """Manages two CL1 cloud bridge connections for comparative experiments."""

    def __init__(
        self,
        culture_a: CultureConfig,
        culture_b: CultureConfig,
        max_amplitude_ua: float = 3.0,
        stim_freq_hz: float = 20.0,
        read_duration_ms: float = 100.0,
    ):
        self.config_a = culture_a
        self.config_b = culture_b
        self.max_amp = max_amplitude_ua
        self.stim_freq = stim_freq_hz
        self.read_duration_ms = read_duration_ms

        self._bridge_a: Optional[CL1CloudBridge] = None
        self._bridge_b: Optional[CL1CloudBridge] = None
        self._connected_a = False
        self._connected_b = False

        self._health_a = CultureHealth(culture_id=culture_a.culture_id)
        self._health_b = CultureHealth(culture_id=culture_b.culture_id)

        # Session tracking
        self.session_id = str(uuid.uuid4())[:8]
        self._cycle_count = 0
        self._latencies_a: List[float] = []
        self._latencies_b: List[float] = []

    # ─── Connection ───────────────────────────────────────────────────

    def connect(self) -> Tuple[bool, bool]:
        """Connect to both CL1 devices. Returns (success_a, success_b)."""
        success_a = self._connect_culture(self.config_a, "A")
        success_b = self._connect_culture(self.config_b, "B")
        return success_a, success_b

    def _connect_culture(self, config: CultureConfig, label: str) -> bool:
        """Connect to a single CL1 culture."""
        try:
            bridge = CL1CloudBridge(
                host=config.host,
                kernel_id=config.kernel_id,
                token=config.token,
                loop_hz=100,
            )
            bridge.connect()

            if label == "A":
                self._bridge_a = bridge
                self._connected_a = True
            else:
                self._bridge_b = bridge
                self._connected_b = True

            log.info(f"Culture {label} ({config.culture_id}) connected at {config.host}")
            return True
        except Exception as e:
            log.error(f"Culture {label} ({config.culture_id}) connection failed: {e}")
            return False

    def disconnect(self):
        """Disconnect both cultures."""
        for bridge, label in [(self._bridge_a, "A"), (self._bridge_b, "B")]:
            if bridge:
                try:
                    bridge.disconnect()
                except Exception as e:
                    log.warning(f"Culture {label} disconnect error: {e}")
        self._connected_a = False
        self._connected_b = False

    # ─── Health Checks ────────────────────────────────────────────────

    def check_health(self, culture: str = "both") -> Dict[str, CultureHealth]:
        """Run spontaneous activity health check on one or both cultures.

        Records 2 seconds of spontaneous activity (no stimulation) and
        counts spikes per channel. Classifies culture health status.
        """
        results = {}
        if culture in ("A", "both") and self._connected_a:
            results["A"] = self._health_check_single(self._bridge_a, self._health_a)
        if culture in ("B", "both") and self._connected_b:
            results["B"] = self._health_check_single(self._bridge_b, self._health_b)
        return results

    def _health_check_single(self, bridge: CL1CloudBridge, health: CultureHealth) -> CultureHealth:
        """Run health check on a single culture."""
        code = (
            "import json\n"
            "_r={}\n"
            "for _t in _n.loop(500, stop_after_seconds=2.0, ignore_jitter=True):\n"
            "  for _s in _t.analysis.spikes:\n"
            "    _r[_s.channel] = _r.get(_s.channel, 0) + 1\n"
            "print('HEALTH|' + json.dumps(_r))\n"
        )

        try:
            result = bridge._execute(code, timeout=15)
            if "HEALTH|" in result:
                json_part = result.split("HEALTH|", 1)[1].strip()
                spike_counts = json.loads(json_part)

                total = sum(int(v) for v in spike_counts.values())
                active = sum(1 for v in spike_counts.values() if int(v) > 0)

                health.timestamp = datetime.now().isoformat()
                health.spontaneous_spike_rate = total / 2.0  # spikes per second
                health.active_channels = active
                health.responsive_channels = active  # Updated during stim sessions
                health.total_spikes_recorded += total

                if active >= 20 and total >= 50:
                    health.health_status = "healthy"
                elif active >= 10:
                    health.health_status = "fatigued"
                else:
                    health.health_status = "unresponsive"

                log.info(
                    f"Health [{health.culture_id}]: {health.health_status} | "
                    f"{active} active channels | {total} spikes/2s"
                )
        except Exception as e:
            health.health_status = "error"
            log.warning(f"Health check failed [{health.culture_id}]: {e}")

        return health

    # ─── Stimulation ──────────────────────────────────────────────────

    def stimulate_both(
        self,
        electrode_amplitudes: Dict[int, float],
    ) -> Tuple[Optional[Dict], Optional[Dict]]:
        """Send IDENTICAL stimulation to both cultures and read spike responses.

        This is the core function for comparative experiments. Both cultures
        receive the exact same stimulation pattern so that differences in
        spike responses are attributable to the cultures' internal dynamics.

        Args:
            electrode_amplitudes: {electrode_number: amplitude_ua}

        Returns:
            (spikes_a, spikes_b) — dicts of {channel: spike_count} or None
        """
        self._cycle_count += 1
        spikes_a = self._stimulate_single(self._bridge_a, electrode_amplitudes, "A") if self._connected_a else None
        spikes_b = self._stimulate_single(self._bridge_b, electrode_amplitudes, "B") if self._connected_b else None
        return spikes_a, spikes_b

    def stimulate_one(
        self,
        culture: str,
        electrode_amplitudes: Dict[int, float],
    ) -> Optional[Dict]:
        """Stimulate a single culture. culture = 'A' or 'B'."""
        if culture == "A" and self._connected_a:
            return self._stimulate_single(self._bridge_a, electrode_amplitudes, "A")
        elif culture == "B" and self._connected_b:
            return self._stimulate_single(self._bridge_b, electrode_amplitudes, "B")
        return None

    def _stimulate_single(
        self,
        bridge: CL1CloudBridge,
        electrode_amplitudes: Dict[int, float],
        label: str,
    ) -> Optional[Dict]:
        """Execute stim + read on a single culture."""
        # Build per-channel amplitudes for encoding electrodes
        channel_amps = []
        for ch in ENCODING_ELECTRODES:
            amp = electrode_amplitudes.get(ch, 0.0)
            amp = max(0.0, min(amp, self.max_amp))
            channel_amps.append(amp)

        amp_str = ",".join(f"{a:.3f}" for a in channel_amps)
        ch_str = ",".join(str(c) for c in ENCODING_ELECTRODES)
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

        t0 = time.time()
        try:
            result = bridge._execute(code, timeout=max(8, read_sec * 3 + 5))
            latency = (time.time() - t0) * 1000

            if label == "A":
                self._latencies_a.append(latency)
                self._health_a.stim_count += 1
                self._health_a.mean_latency_ms = np.mean(self._latencies_a[-50:])
            else:
                self._latencies_b.append(latency)
                self._health_b.stim_count += 1
                self._health_b.mean_latency_ms = np.mean(self._latencies_b[-50:])

            if "SPIKES|" in result:
                json_part = result.split("SPIKES|", 1)[1].strip()
                return json.loads(json_part)

        except Exception as e:
            log.warning(f"Stim failed [{label}]: {e}")

        return None

    # ─── Reward ───────────────────────────────────────────────────────

    def send_reward(self, culture: str, reward: float):
        """Send reward stimulation to one culture. culture = 'A' or 'B'."""
        bridge = self._bridge_a if culture == "A" else self._bridge_b
        if bridge:
            bridge.send_reward(reward)

    def send_reward_both(self, reward: float):
        """Send identical reward to both cultures."""
        if self._bridge_a:
            self._bridge_a.send_reward(reward)
        if self._bridge_b:
            self._bridge_b.send_reward(reward)

    # ─── Utility ──────────────────────────────────────────────────────

    def sensors_to_electrode_amps(self, sensor_data: Dict[str, float]) -> Dict[int, float]:
        """Convert sensor readings to electrode amplitudes (shared helper)."""
        amps = {}
        for sensor_name, electrode in SENSOR_ELECTRODE_MAP.items():
            value = sensor_data.get(sensor_name, 0.0)
            amps[electrode] = float(np.clip(value * self.max_amp, 0.0, self.max_amp))
        return amps

    @property
    def both_connected(self) -> bool:
        return self._connected_a and self._connected_b

    @property
    def any_connected(self) -> bool:
        return self._connected_a or self._connected_b

    def get_stats(self) -> Dict:
        return {
            "session_id": self.session_id,
            "cycle_count": self._cycle_count,
            "culture_a": self._health_a.to_dict(),
            "culture_b": self._health_b.to_dict(),
        }
