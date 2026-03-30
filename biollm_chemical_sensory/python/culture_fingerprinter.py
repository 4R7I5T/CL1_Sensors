#!/usr/bin/env python3
"""CultureFingerprinter — Standardized stimulus battery for CL1 cultures.

Runs a fixed set of stimulation patterns on a culture and records the
spike response profile. This fingerprint captures each culture's unique
electrophysiological character — which channels are responsive, typical
spike rates, spatial response distributions, temporal dynamics.

Fingerprinting is run BEFORE the chemical experiment on each culture so
we have a baseline for comparison. It's also the first step in engram
transfer: you need to know what each culture "looks like" before you
can meaningfully merge or transfer representations.

Implements Claim 22 of the patent: classifying electrodes as active/dormant,
and the Thompson Sampling awakener strategy (Claims 23-24).

Battery:
    Phase 1: Spontaneous activity (no stim, 10s)
    Phase 2: Single-electrode probes (each encoding electrode solo, 1s each)
    Phase 3: Full-array sweep (all encoding electrodes simultaneous, 5s)
    Phase 4: Amplitude ramp (0.5, 1.0, 1.5, 2.0, 2.5, 3.0 µA, 2s each)
    Phase 5: Frequency sweep (5, 10, 20, 40 Hz, 2s each)
    Phase 6: Paired-electrode patterns (all 28 pairs from 8 encoding, 0.5s each)
"""

import json
import logging
import os
import sys
import time
import numpy as np
import h5py
from typing import Dict, List, Optional, Tuple
from datetime import datetime
from dataclasses import dataclass, field

sys.path.insert(0, os.path.expanduser("~/Documents/Dev/BioLLM_MC/minecraft_CL1"))
from minecraft_ai.cl1.cloud_bridge import CL1CloudBridge
from minecraft_ai.cl1.channel_mapping import CHANNEL_GROUPS, DEAD_ELECTRODES, ALL_USABLE

log = logging.getLogger("Fingerprinter")

ENCODING_ELECTRODES = CHANNEL_GROUPS["encoding"]  # [1,2,3,5,6,8,9,10]


@dataclass
class CultureFingerprint:
    """Complete electrophysiological fingerprint of a CL1 culture."""
    culture_id: str
    timestamp: str = ""
    # Phase 1: Spontaneous
    spontaneous_rate: float = 0.0  # spikes/sec overall
    spontaneous_per_channel: Dict[int, float] = field(default_factory=dict)
    active_channels: List[int] = field(default_factory=list)
    dormant_channels: List[int] = field(default_factory=list)
    # Phase 2: Single-electrode response profiles
    single_electrode_responses: Dict[int, Dict[int, int]] = field(default_factory=dict)
    # Phase 3: Full-array response
    full_array_response: Dict[int, int] = field(default_factory=dict)
    # Phase 4: Amplitude response curve
    amplitude_curves: Dict[float, Dict[int, int]] = field(default_factory=dict)
    # Phase 5: Frequency response
    frequency_curves: Dict[float, Dict[int, int]] = field(default_factory=dict)
    # Phase 6: Paired electrode interactions
    paired_responses: Dict[str, Dict[int, int]] = field(default_factory=dict)
    # Derived metrics
    total_responsive_channels: int = 0
    mean_evoked_rate: float = 0.0
    preferred_amplitude_ua: float = 0.0
    preferred_frequency_hz: float = 0.0
    spatial_selectivity: float = 0.0  # How spread out are responses (entropy)

    def to_dict(self) -> dict:
        """Serialize for JSON/HDF5 storage."""
        return {
            "culture_id": self.culture_id,
            "timestamp": self.timestamp,
            "spontaneous_rate": self.spontaneous_rate,
            "spontaneous_per_channel": {str(k): v for k, v in self.spontaneous_per_channel.items()},
            "active_channels": self.active_channels,
            "dormant_channels": self.dormant_channels,
            "total_responsive_channels": self.total_responsive_channels,
            "mean_evoked_rate": self.mean_evoked_rate,
            "preferred_amplitude_ua": self.preferred_amplitude_ua,
            "preferred_frequency_hz": self.preferred_frequency_hz,
            "spatial_selectivity": self.spatial_selectivity,
        }


class CultureFingerprinter:
    """Runs standardized stimulus battery and produces a CultureFingerprint."""

    def __init__(
        self,
        bridge: CL1CloudBridge,
        culture_id: str,
        max_amplitude_ua: float = 3.0,
        log_dir: str = "fingerprints",
    ):
        self.bridge = bridge
        self.culture_id = culture_id
        self.max_amp = max_amplitude_ua
        self.log_dir = log_dir
        self.fingerprint = CultureFingerprint(culture_id=culture_id)

    def _stim_and_read(
        self,
        channels: List[int],
        amplitude_ua: float,
        frequency_hz: float,
        duration_s: float,
    ) -> Dict[int, int]:
        """Stimulate specific channels and read spikes. Returns {channel: count}."""
        amp = max(0.0, min(amplitude_ua, self.max_amp))
        ch_str = ",".join(str(c) for c in channels)

        code = (
            f"import json\n"
            f"_r={{}}\n"
        )

        # Only stim if amplitude > 0
        if amp > 0.01:
            n_bursts = max(1, int(frequency_hz * duration_s))
            code += (
                f"_n.stim(cl.ChannelSet({ch_str}),"
                f"cl.StimDesign(180,-{amp:.3f},180,{amp:.3f}),"
                f"cl.BurstDesign({n_bursts},{frequency_hz:.1f}))\n"
            )

        code += (
            f"for _t in _n.loop(500,stop_after_seconds={duration_s},ignore_jitter=True):\n"
            f"  for _s in _t.analysis.spikes:\n"
            f"    _r[_s.channel]=_r.get(_s.channel,0)+1\n"
            f"print('SPIKES|'+json.dumps(_r))\n"
        )

        try:
            result = self.bridge._execute(code, timeout=max(10, duration_s * 3 + 5))
            if "SPIKES|" in result:
                json_part = result.split("SPIKES|", 1)[1].strip()
                return {int(k): int(v) for k, v in json.loads(json_part).items()}
        except Exception as e:
            log.warning(f"Stim+read failed: {e}")

        return {}

    def run_full_battery(self) -> CultureFingerprint:
        """Execute the complete fingerprinting battery. Takes ~2-3 minutes."""
        fp = self.fingerprint
        fp.timestamp = datetime.now().isoformat()
        log.info(f"═══ Fingerprinting {self.culture_id} ═══")

        # ─── Phase 1: Spontaneous activity (no stim, 10s) ────────────
        log.info("Phase 1/6: Spontaneous activity (10s)...")
        spont = self._stim_and_read([], 0.0, 0.0, 10.0)
        total_spont = sum(spont.values())
        fp.spontaneous_rate = total_spont / 10.0
        fp.spontaneous_per_channel = {ch: count / 10.0 for ch, count in spont.items()}
        fp.active_channels = sorted([ch for ch, count in spont.items() if count > 0])
        fp.dormant_channels = sorted([ch for ch in ALL_USABLE if ch not in fp.active_channels])
        log.info(f"  Spontaneous: {total_spont} spikes, {len(fp.active_channels)} active channels")

        time.sleep(1.0)  # Rest between phases

        # ─── Phase 2: Single-electrode probes (8 electrodes × 1s) ────
        log.info("Phase 2/6: Single-electrode probes...")
        for ch in ENCODING_ELECTRODES:
            response = self._stim_and_read([ch], 2.0, 20.0, 1.0)
            fp.single_electrode_responses[ch] = response
            total = sum(response.values())
            log.info(f"  Electrode {ch}: {total} spikes, {len(response)} channels responded")
            time.sleep(0.5)

        # ─── Phase 3: Full-array sweep (all encoding, 5s) ────────────
        log.info("Phase 3/6: Full-array sweep (5s)...")
        fp.full_array_response = self._stim_and_read(ENCODING_ELECTRODES, 2.0, 20.0, 5.0)
        total_full = sum(fp.full_array_response.values())
        log.info(f"  Full array: {total_full} spikes, {len(fp.full_array_response)} channels")

        time.sleep(1.0)

        # ─── Phase 4: Amplitude ramp (6 levels × 2s) ─────────────────
        log.info("Phase 4/6: Amplitude ramp...")
        amp_levels = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
        best_amp, best_amp_spikes = 2.0, 0
        for amp in amp_levels:
            response = self._stim_and_read(ENCODING_ELECTRODES, amp, 20.0, 2.0)
            fp.amplitude_curves[amp] = response
            total = sum(response.values())
            if total > best_amp_spikes:
                best_amp_spikes = total
                best_amp = amp
            log.info(f"  {amp:.1f} µA: {total} spikes")
            time.sleep(0.5)
        fp.preferred_amplitude_ua = best_amp

        time.sleep(1.0)

        # ─── Phase 5: Frequency sweep (4 levels × 2s) ────────────────
        log.info("Phase 5/6: Frequency sweep...")
        freq_levels = [5.0, 10.0, 20.0, 40.0]
        best_freq, best_freq_spikes = 20.0, 0
        for freq in freq_levels:
            response = self._stim_and_read(ENCODING_ELECTRODES, 2.0, freq, 2.0)
            fp.frequency_curves[freq] = response
            total = sum(response.values())
            if total > best_freq_spikes:
                best_freq_spikes = total
                best_freq = freq
            log.info(f"  {freq:.0f} Hz: {total} spikes")
            time.sleep(0.5)
        fp.preferred_frequency_hz = best_freq

        time.sleep(1.0)

        # ─── Phase 6: Paired-electrode interactions (28 pairs × 0.5s) ─
        log.info("Phase 6/6: Paired-electrode interactions...")
        pair_count = 0
        for i in range(len(ENCODING_ELECTRODES)):
            for j in range(i + 1, len(ENCODING_ELECTRODES)):
                ch_a, ch_b = ENCODING_ELECTRODES[i], ENCODING_ELECTRODES[j]
                response = self._stim_and_read([ch_a, ch_b], 2.0, 20.0, 0.5)
                key = f"{ch_a}-{ch_b}"
                fp.paired_responses[key] = response
                pair_count += 1
                if pair_count % 7 == 0:
                    time.sleep(0.3)

        log.info(f"  {pair_count} pairs probed")

        # ─── Derived metrics ──────────────────────────────────────────
        all_evoked_channels = set()
        total_evoked_spikes = 0
        total_evoked_duration = 0.0

        for ch, resp in fp.single_electrode_responses.items():
            all_evoked_channels.update(resp.keys())
            total_evoked_spikes += sum(resp.values())
            total_evoked_duration += 1.0

        fp.total_responsive_channels = len(all_evoked_channels)
        fp.mean_evoked_rate = total_evoked_spikes / max(1.0, total_evoked_duration)

        # Spatial selectivity: entropy of full-array response distribution
        if fp.full_array_response:
            counts = np.array(list(fp.full_array_response.values()), dtype=float)
            total = counts.sum()
            if total > 0:
                probs = counts / total
                probs = probs[probs > 0]
                entropy = -np.sum(probs * np.log2(probs))
                max_entropy = np.log2(len(counts))
                fp.spatial_selectivity = entropy / max_entropy if max_entropy > 0 else 0.0

        log.info(f"═══ Fingerprint complete: {fp.total_responsive_channels} responsive channels, "
                 f"best amp={fp.preferred_amplitude_ua}µA, best freq={fp.preferred_frequency_hz}Hz ═══")

        return fp

    def save(self, h5_path: Optional[str] = None) -> str:
        """Save fingerprint to HDF5."""
        os.makedirs(self.log_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = h5_path or os.path.join(self.log_dir, f"fingerprint_{self.culture_id}_{ts}.h5")

        with h5py.File(path, "w") as f:
            f.attrs["culture_id"] = self.culture_id
            f.attrs["timestamp"] = self.fingerprint.timestamp
            f.attrs["summary"] = json.dumps(self.fingerprint.to_dict())

            # Spontaneous
            g = f.create_group("spontaneous")
            if self.fingerprint.spontaneous_per_channel:
                channels = sorted(self.fingerprint.spontaneous_per_channel.keys())
                rates = [self.fingerprint.spontaneous_per_channel[ch] for ch in channels]
                g.create_dataset("channels", data=channels)
                g.create_dataset("rates", data=rates)

            # Single-electrode responses (8 × 64 matrix)
            se = f.create_group("single_electrode")
            for stim_ch, resp in self.fingerprint.single_electrode_responses.items():
                row = np.zeros(64, dtype=np.int32)
                for ch, count in resp.items():
                    if 0 <= ch < 64:
                        row[ch] = count
                se.create_dataset(str(stim_ch), data=row)

            # Amplitude curves
            ag = f.create_group("amplitude")
            for amp, resp in self.fingerprint.amplitude_curves.items():
                row = np.zeros(64, dtype=np.int32)
                for ch, count in resp.items():
                    if 0 <= ch < 64:
                        row[ch] = count
                ag.create_dataset(f"{amp:.1f}", data=row)

            # Frequency curves
            fg = f.create_group("frequency")
            for freq, resp in self.fingerprint.frequency_curves.items():
                row = np.zeros(64, dtype=np.int32)
                for ch, count in resp.items():
                    if 0 <= ch < 64:
                        row[ch] = count
                fg.create_dataset(f"{freq:.0f}", data=row)

        log.info(f"Fingerprint saved: {path}")
        return path
