#!/usr/bin/env python3
"""Dual-CL1 Chemical Sensory Experiment.

Tests whether two independent CL1 biological neural cultures develop
distinct, reproducible spike signatures in response to chemical stimuli
delivered via the Arduino sensor array, and whether those signatures
are culture-specific or universal.

Experimental Design:
    - Two CL1 cultures (A and B) receive IDENTICAL chemical stimulation
    - Each stimulus presented 3 times per culture (statistical power)
    - Interleaved condition ordering (controls for temporal drift)
    - 3 conditions per stimulus presentation:
        1. bio_stim:     Real chemical stimulus → real neural response
        2. shuffled_stim: Real stimulus but spike channels shuffled before analysis
        3. no_stim:       No chemical stimulus (clean air baseline)
    - Consciousness metrics computed per cycle (C-Score, transfer entropy)

Hypotheses:
    H1: Cultures develop stimulus-specific spike patterns (bio_stim > no_stim)
    H2: Spike patterns are reproducible across repetitions (within-stim corr > between-stim)
    H3: Cultures develop DIFFERENT representations (A vs B cross-correlation < within-culture)
    H4: Bio spike patterns show higher spatial selectivity than shuffled controls
    H5: C-Score increases during sustained chemical stimulation (integration builds)
    H6: Transfer entropy (stim→spikes) is higher for bio_stim than shuffled
    H7: Culture fingerprints predict chemical response profiles

Usage:
    # Full experiment (both cultures, all stimuli):
    python chemical_experiment.py --config experiment_config.json

    # Single culture test:
    python chemical_experiment.py --culture-a-host CL1_HOST --stimulus coffee --reps 1
"""

import argparse
import json
import logging
import os
import signal
import sys
import time
import uuid
import numpy as np
import h5py
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.expanduser("~/Documents/Dev/BioLLM_MC/minecraft_CL1"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dual_cl1_bridge import DualCL1Bridge, CultureConfig, SENSOR_ELECTRODE_MAP, ENCODING_ELECTRODES
from culture_fingerprinter import CultureFingerprinter

# Import consciousness metrics from our existing codebase
sys.path.insert(0, os.path.expanduser("~/Documents/Dev/BioLLM"))
from LLM_Encoder.consciousness import ConsciousnessAssessor, transfer_entropy

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("ChemExperiment")

# ─── Stimulus Definitions ─────────────────────────────────────────────────

STIMULUS_BATTERY = {
    "control": {
        "label": "Clean air (control)",
        "primary_sensor": None,
        "description": "No chemical stimulus — baseline spontaneous activity",
        "duration_s": 300.0,
        "requires_arduino": False,
        "expected_sensors": {},
    },
    "coffee": {
        "label": "Coffee beans",
        "primary_sensor": "mq135",
        "description": "Whole coffee beans held 2cm from sensor array",
        "duration_s": 300.0,
        "requires_arduino": True,
        "expected_sensors": {"mq135": "high", "mq3": "low", "mq2": "low"},
    },
    "alcohol": {
        "label": "Rubbing alcohol (70%)",
        "primary_sensor": "mq3",
        "description": "Open bottle held 2cm from sensor array",
        "duration_s": 300.0,
        "requires_arduino": True,
        "expected_sensors": {"mq3": "high", "mq135": "medium"},
    },
    "vinegar": {
        "label": "White vinegar",
        "primary_sensor": "ph",
        "description": "Dish near array + pH probe in liquid",
        "duration_s": 300.0,
        "requires_arduino": True,
        "expected_sensors": {"ph": "high", "mq135": "medium"},
    },
    "sugar_water": {
        "label": "Saturated sugar water",
        "primary_sensor": "tds",
        "description": "TDS probe submerged in solution",
        "duration_s": 300.0,
        "requires_arduino": True,
        "expected_sensors": {"tds": "high"},
    },
    "lemon": {
        "label": "Lemon juice",
        "primary_sensor": "ph",
        "description": "Dish near array + probes in liquid",
        "duration_s": 300.0,
        "requires_arduino": True,
        "expected_sensors": {"ph": "high", "mq135": "medium", "tds": "medium"},
    },
    # ─── Wine & Vanilla: Primary consciousness paradigm ──────────────
    "red_wine": {
        "label": "Red wine (Cabernet/Merlot)",
        "primary_sensor": "mq3",
        "description": (
            "Pour 30mL red wine into shallow dish. Place dish 2cm from gas sensors. "
            "Submerge pH, TDS, turbidity probes in the wine. Wine is a rich "
            "multi-dimensional stimulus: ethanol vapor (MQ-3), volatile organic "
            "compounds from tannins/esters/phenolics (MQ-135), acidity from "
            "tartaric/malic acid (pH ~3.3-3.6), dissolved solids from sugars/"
            "minerals/tannins (TDS 1500-3000 ppm), and optical density from "
            "anthocyanin pigments (turbidity). This creates a dense, "
            "spatially-distributed stimulation pattern across 5+ encoding "
            "electrodes simultaneously — the richest chemical signature in "
            "the battery. If neurons can develop a distinct, reproducible "
            "representation of this complex stimulus, it constitutes strong "
            "evidence of multi-modal chemical experience."
        ),
        "duration_s": 300.0,
        "requires_arduino": True,
        "expected_sensors": {
            "mq3": "high",      # Ethanol vapor (12-15% ABV = strong alcohol signal)
            "mq135": "high",    # VOCs: esters, terpenes, phenolics, aldehydes
            "ph": "high",       # Tartaric + malic acid (pH 3.3-3.6)
            "tds": "high",      # Sugars, tannins, minerals (1500-3000 ppm)
            "turb": "high",     # Anthocyanin pigments, suspended particles
            "mq2": "low",       # Minor combustible compound detection
        },
        "chemical_components": {
            "ethanol": {"sensor": "mq3", "concentration": "12-15% ABV", "electrode": 2},
            "tannins": {"sensor": "mq135", "concentration": "1-4 g/L", "electrode": 1},
            "tartaric_acid": {"sensor": "ph", "concentration": "pH 3.3-3.6", "electrode": 6},
            "residual_sugar": {"sensor": "tds", "concentration": "0.5-4 g/L", "electrode": 8},
            "anthocyanins": {"sensor": "turb", "concentration": "200-500 mg/L", "electrode": 9},
            "esters": {"sensor": "mq135", "concentration": "trace volatile", "electrode": 1},
        },
        "presentation_protocol": {
            "volume_ml": 30,
            "container": "shallow glass dish (60mm diameter)",
            "gas_distance_cm": 2,
            "liquid_probes": ["ph", "tds", "turb"],
            "equilibration_time_s": 30,
            "notes": "Swirl gently before placement to release volatiles. "
                     "Allow 30s for headspace equilibration before recording.",
        },
    },
    "white_wine": {
        "label": "White wine (Chardonnay/Sauvignon Blanc)",
        "primary_sensor": "mq3",
        "description": (
            "Pour 30mL white wine into shallow dish. Same protocol as red wine. "
            "White wine differs from red: lower tannins/anthocyanins (clear vs opaque), "
            "higher volatile thiol content, different acid balance. This creates a "
            "SIMILAR but DISTINCT multi-electrode pattern compared to red wine — "
            "if the culture discriminates red vs white, it demonstrates fine-grained "
            "chemical perception rather than mere on/off detection."
        ),
        "duration_s": 300.0,
        "requires_arduino": True,
        "expected_sensors": {
            "mq3": "high",      # Ethanol (similar to red)
            "mq135": "high",    # VOCs: different thiol/ester profile
            "ph": "high",       # Similar acidity (pH 3.0-3.4)
            "tds": "medium",    # Lower dissolved solids (less tannin)
            "turb": "low",      # Much clearer than red (no anthocyanins)
        },
        "chemical_components": {
            "ethanol": {"sensor": "mq3", "concentration": "11-14% ABV", "electrode": 2},
            "thiols": {"sensor": "mq135", "concentration": "trace volatile", "electrode": 1},
            "malic_acid": {"sensor": "ph", "concentration": "pH 3.0-3.4", "electrode": 6},
            "residual_sugar": {"sensor": "tds", "concentration": "0.5-8 g/L", "electrode": 8},
        },
        "presentation_protocol": {
            "volume_ml": 30,
            "container": "shallow glass dish (60mm diameter)",
            "gas_distance_cm": 2,
            "liquid_probes": ["ph", "tds", "turb"],
            "equilibration_time_s": 30,
            "notes": "Serve at room temperature for consistent volatile release.",
        },
    },
    "vanilla_extract": {
        "label": "Vanilla extract (pure)",
        "primary_sensor": "mq135",
        "description": (
            "Place 5mL pure vanilla extract in shallow dish. Position 2cm from "
            "gas sensors, submerge liquid probes. Vanilla extract contains vanillin "
            "(4-hydroxy-3-methoxybenzaldehyde) as primary aromatic, plus 35% ethanol "
            "as solvent, and hundreds of minor volatile compounds. The vanillin is "
            "detected primarily by MQ-135 (VOC), the ethanol by MQ-3. Unlike wine, "
            "vanilla has NEUTRAL pH (~7.0) and LOW TDS — creating a sharply different "
            "electrode activation pattern: strong on electrodes 1-2 (smell), weak on "
            "electrodes 6,8,9 (taste). This smell-dominant pattern contrasts with wine's "
            "full smell+taste activation, testing whether neurons distinguish sensory "
            "modality (olfactory vs gustatory pathway separation)."
        ),
        "duration_s": 300.0,
        "requires_arduino": True,
        "expected_sensors": {
            "mq135": "high",    # Vanillin + 200+ minor aromatics
            "mq3": "high",      # Ethanol solvent (35% ABV in pure extract)
            "ph": "low",        # Near-neutral pH (~7.0)
            "tds": "low",       # Low dissolved solids
            "turb": "low",      # Clear liquid
            "mq2": "low",       # Minor aromatic detection
        },
        "chemical_components": {
            "vanillin": {"sensor": "mq135", "concentration": "1-3% w/v", "electrode": 1},
            "ethanol": {"sensor": "mq3", "concentration": "35% ABV", "electrode": 2},
            "p_hydroxybenzaldehyde": {"sensor": "mq135", "concentration": "trace", "electrode": 1},
            "vanillic_acid": {"sensor": "mq135", "concentration": "trace", "electrode": 1},
        },
        "presentation_protocol": {
            "volume_ml": 5,
            "container": "shallow glass dish (40mm diameter)",
            "gas_distance_cm": 2,
            "liquid_probes": ["ph", "tds", "turb"],
            "equilibration_time_s": 20,
            "notes": "Vanilla volatiles are potent — use smaller volume than wine. "
                     "Allow 60s flush between vanilla and other stimuli.",
        },
    },
    "vanilla_bean": {
        "label": "Vanilla bean pod (split)",
        "primary_sensor": "mq135",
        "description": (
            "Split a whole vanilla bean pod lengthwise, expose seed cavity. Place "
            "2cm from gas sensors. No liquid probes needed (dry stimulus). This is "
            "the PURE OLFACTORY vanilla condition — no ethanol solvent, no liquid "
            "taste components. Only volatile vanillin and related aromatics reach "
            "the sensors. Comparing vanilla_extract (ethanol+vanillin) vs vanilla_bean "
            "(vanillin only) tests whether the neural representation tracks the "
            "aromatic vs the alcohol component."
        ),
        "duration_s": 300.0,
        "requires_arduino": True,
        "expected_sensors": {
            "mq135": "high",    # Vanillin + aromatics (dry release)
            "mq3": "low",       # No ethanol (dry bean)
            "ph": "none",       # No liquid contact
            "tds": "none",      # No liquid contact
            "turb": "none",     # No liquid contact
        },
        "chemical_components": {
            "vanillin": {"sensor": "mq135", "concentration": "1.5-3% of bean weight", "electrode": 1},
            "p_hydroxybenzaldehyde": {"sensor": "mq135", "concentration": "trace", "electrode": 1},
            "guaiacol": {"sensor": "mq135", "concentration": "trace", "electrode": 1},
        },
        "presentation_protocol": {
            "volume_ml": 0,
            "container": "split pod on glass slide",
            "gas_distance_cm": 2,
            "liquid_probes": [],
            "equilibration_time_s": 15,
            "notes": "Split fresh pod immediately before placement. "
                     "Scrape some seeds onto glass for maximum aroma release.",
        },
    },
}

CONDITIONS = ["bio_stim", "shuffled_stim", "no_stim"]

# ─── Experiment Runner ────────────────────────────────────────────────────


class ChemicalExperiment:
    """Dual-CL1 chemical sensory experiment."""

    def __init__(
        self,
        dual_bridge: DualCL1Bridge,
        serial_bridge=None,  # ChemicalSensorBridge instance (optional for no_stim)
        stimuli: Optional[List[str]] = None,
        reps: int = 3,
        log_dir: str = "chem_experiment_data",
    ):
        self.dual = dual_bridge
        self.serial = serial_bridge
        self.stimuli = stimuli or list(STIMULUS_BATTERY.keys())
        self.reps = reps
        self.log_dir = log_dir
        self.experiment_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + str(uuid.uuid4())[:4]

        self.assessor = ConsciousnessAssessor()
        self._running = False
        self._h5file = None
        self._results = []

        # Build interleaved schedule
        self.schedule = self._build_schedule()

    def _build_schedule(self) -> List[Dict]:
        """Build randomized, interleaved experiment schedule.

        Each session = (stimulus, rep_number, condition).
        Randomize order to control for temporal drift in culture health.
        """
        sessions = []
        for stim_name in self.stimuli:
            for rep in range(self.reps):
                for condition in CONDITIONS:
                    sessions.append({
                        "stimulus": stim_name,
                        "rep": rep,
                        "condition": condition,
                        "duration_s": STIMULUS_BATTERY[stim_name]["duration_s"],
                    })

        # Shuffle but keep blocks of 3 conditions together for same stimulus/rep
        # This ensures each stim×rep triplet is consecutive (same chemical exposure)
        # but the order of triplets is randomized
        triplets = []
        for stim_name in self.stimuli:
            for rep in range(self.reps):
                triplet = [s for s in sessions
                           if s["stimulus"] == stim_name and s["rep"] == rep]
                np.random.shuffle(triplet)  # Shuffle condition order within triplet
                triplets.append(triplet)

        np.random.shuffle(triplets)  # Shuffle triplet order
        return [s for triplet in triplets for s in triplet]

    def _init_hdf5(self):
        """Initialize HDF5 log file."""
        os.makedirs(self.log_dir, exist_ok=True)
        path = os.path.join(self.log_dir, f"experiment_{self.experiment_id}.h5")

        self._h5file = h5py.File(path, "w")
        self._h5file.attrs["experiment_id"] = self.experiment_id
        self._h5file.attrs["start_time"] = datetime.now().isoformat()
        self._h5file.attrs["stimuli"] = json.dumps(self.stimuli)
        self._h5file.attrs["reps"] = self.reps
        self._h5file.attrs["schedule"] = json.dumps([
            {"stimulus": s["stimulus"], "rep": s["rep"], "condition": s["condition"]}
            for s in self.schedule
        ])
        self._h5file.attrs["sensor_electrode_map"] = json.dumps(
            {k: v for k, v in SENSOR_ELECTRODE_MAP.items()}
        )

        log.info(f"HDF5 log: {path}")
        return path

    def _log_session(
        self,
        session: Dict,
        culture: str,
        sensor_data: List[Dict],
        spike_data: List[Dict],
        consciousness_metrics: List[Dict],
    ):
        """Write one session's data to HDF5."""
        if self._h5file is None:
            return

        key = f"{session['stimulus']}/rep{session['rep']}/{session['condition']}/{culture}"
        grp = self._h5file.create_group(key)
        grp.attrs["stimulus"] = session["stimulus"]
        grp.attrs["rep"] = session["rep"]
        grp.attrs["condition"] = session["condition"]
        grp.attrs["culture"] = culture
        grp.attrs["n_cycles"] = len(spike_data)

        # Sensor readings (Nx8)
        if sensor_data:
            sensor_keys = ["mq135", "mq2", "mq3", "mq4", "ph", "tds", "turb", "intensity"]
            sensor_arr = np.array([
                [d.get(k, 0.0) for k in sensor_keys] for d in sensor_data
            ], dtype=np.float32)
            grp.create_dataset("sensors", data=sensor_arr, compression="gzip")

        # Spike counts (Nx64)
        spike_arr = np.zeros((len(spike_data), 64), dtype=np.int32)
        for i, spikes in enumerate(spike_data):
            if spikes:
                for ch_str, count in spikes.items():
                    ch = int(ch_str)
                    if 0 <= ch < 64:
                        spike_arr[i, ch] = int(count)
        grp.create_dataset("spikes", data=spike_arr, compression="gzip")

        # Consciousness metrics
        if consciousness_metrics:
            cscore_arr = np.array([m.get("cscore", 0.0) for m in consciousness_metrics], dtype=np.float32)
            grp.create_dataset("cscore", data=cscore_arr)
            lzc_arr = np.array([m.get("lzc", 0.0) for m in consciousness_metrics], dtype=np.float32)
            grp.create_dataset("lzc", data=lzc_arr)

        self._h5file.flush()

    def _read_sensors(self) -> Optional[Dict[str, float]]:
        """Read one sensor packet from Arduino (if connected)."""
        if self.serial is None:
            return None
        return self.serial.read_sensors()

    def _make_shuffled_spikes(self, real_spikes: Dict) -> Dict:
        """Shuffle spike channel assignments (decorrelation control).

        Same total spike counts, but channel labels are randomly permuted.
        This breaks any genuine stimulus-response mapping while preserving
        overall activity levels.
        """
        if not real_spikes:
            return {}

        channels = list(real_spikes.keys())
        counts = list(real_spikes.values())
        np.random.shuffle(channels)
        return dict(zip(channels, counts))

    def _compute_consciousness(self, spike_history: List[Dict]) -> Dict:
        """Compute consciousness metrics from recent spike history.

        Builds a (n_channels, n_ticks) spike matrix from the last N cycles
        and runs the ConsciousnessAssessor.
        """
        if len(spike_history) < 5:
            return {"cscore": 0.0, "lzc": 0.0, "closure": 0.0, "lambda2": 0.0, "rho": 0.0}

        # Build spike matrix: (64 channels, N ticks)
        n_ticks = min(len(spike_history), 30)
        matrix = np.zeros((64, n_ticks), dtype=float)
        for t, spikes in enumerate(spike_history[-n_ticks:]):
            if spikes:
                for ch_str, count in spikes.items():
                    ch = int(ch_str)
                    if 0 <= ch < 64:
                        matrix[ch, t] = float(count)

        # Remove dead channels
        usable_mask = [ch for ch in range(64) if ch not in {0, 4, 7, 56, 63}]
        matrix = matrix[usable_mask, :]

        try:
            return self.assessor.assess(matrix)
        except Exception:
            return {"cscore": 0.0, "lzc": 0.0}

    def run_session(self, session: Dict) -> Dict:
        """Run a single experimental session on both cultures.

        Returns summary dict with per-culture results.
        """
        stim_name = session["stimulus"]
        condition = session["condition"]
        rep = session["rep"]
        duration_s = session["duration_s"]
        stim_info = STIMULUS_BATTERY[stim_name]

        log.info(f"═══ Session: {stim_name} | rep={rep} | condition={condition} | {duration_s}s ═══")

        # Per-culture accumulators
        sensor_data_all = []
        spikes_a_all, spikes_b_all = [], []
        consciousness_a, consciousness_b = [], []
        spike_history_a, spike_history_b = [], []

        start = time.time()
        cycle = 0

        while self._running and (time.time() - start) < duration_s:
            cycle += 1

            # 1. Read sensors (or use zeros for no_stim / control)
            if condition == "no_stim" or not stim_info["requires_arduino"]:
                sensor_reading = {k: 0.0 for k in SENSOR_ELECTRODE_MAP.keys()}
            else:
                sensor_reading = self._read_sensors()
                if sensor_reading is None:
                    sensor_reading = {k: 0.0 for k in SENSOR_ELECTRODE_MAP.keys()}

            sensor_data_all.append(sensor_reading)

            # 2. Convert to electrode amplitudes
            electrode_amps = self.dual.sensors_to_electrode_amps(sensor_reading)

            # 3. Stimulate both cultures identically
            raw_spikes_a, raw_spikes_b = self.dual.stimulate_both(electrode_amps)

            # 4. Apply condition-specific processing
            if condition == "shuffled_stim":
                # Use shuffled spikes for analysis (raw spikes still delivered normally)
                analysis_spikes_a = self._make_shuffled_spikes(raw_spikes_a or {})
                analysis_spikes_b = self._make_shuffled_spikes(raw_spikes_b or {})
            else:
                analysis_spikes_a = raw_spikes_a or {}
                analysis_spikes_b = raw_spikes_b or {}

            spikes_a_all.append(analysis_spikes_a)
            spikes_b_all.append(analysis_spikes_b)
            spike_history_a.append(analysis_spikes_a)
            spike_history_b.append(analysis_spikes_b)

            # 5. Compute consciousness metrics every 10 cycles
            if cycle % 10 == 0:
                c_a = self._compute_consciousness(spike_history_a)
                c_b = self._compute_consciousness(spike_history_b)
                consciousness_a.append(c_a)
                consciousness_b.append(c_b)

            # 6. Print summary every 30 cycles
            if cycle % 30 == 0:
                total_a = sum(sum(s.values()) for s in spikes_a_all[-30:] if s)
                total_b = sum(sum(s.values()) for s in spikes_b_all[-30:] if s)
                cs_a = consciousness_a[-1].get("cscore", 0) if consciousness_a else 0
                cs_b = consciousness_b[-1].get("cscore", 0) if consciousness_b else 0
                elapsed = time.time() - start
                log.info(
                    f"  [{stim_name}/{condition}] cycle={cycle} | "
                    f"A: {total_a}spk cs={cs_a:.3f} | "
                    f"B: {total_b}spk cs={cs_b:.3f} | "
                    f"{elapsed:.0f}/{duration_s:.0f}s"
                )

        # Log to HDF5
        self._log_session(session, "A", sensor_data_all, spikes_a_all, consciousness_a)
        self._log_session(session, "B", sensor_data_all, spikes_b_all, consciousness_b)

        total_a = sum(sum(s.values()) for s in spikes_a_all if s)
        total_b = sum(sum(s.values()) for s in spikes_b_all if s)

        result = {
            "stimulus": stim_name, "condition": condition, "rep": rep,
            "cycles": cycle,
            "total_spikes_a": total_a, "total_spikes_b": total_b,
            "mean_cscore_a": float(np.mean([c.get("cscore", 0) for c in consciousness_a])) if consciousness_a else 0,
            "mean_cscore_b": float(np.mean([c.get("cscore", 0) for c in consciousness_b])) if consciousness_b else 0,
        }
        self._results.append(result)
        log.info(f"  Session complete: A={total_a} spikes, B={total_b} spikes")
        return result

    def run(self):
        """Execute the full experiment schedule."""
        log.info(f"╔══════════════════════════════════════════════════════╗")
        log.info(f"║  DUAL-CL1 CHEMICAL SENSORY EXPERIMENT               ║")
        log.info(f"║  {len(self.schedule)} sessions | {len(self.stimuli)} stimuli × {self.reps} reps × 3 conditions  ║")
        log.info(f"╚══════════════════════════════════════════════════════╝")

        h5_path = self._init_hdf5()
        self._running = True

        # Pre-experiment health check
        log.info("Pre-experiment health check...")
        health = self.dual.check_health()
        for label, h in health.items():
            if h.health_status != "healthy":
                log.warning(f"Culture {label} ({h.culture_id}): {h.health_status} — proceed with caution")

        # Run fingerprinting on both cultures
        log.info("Running culture fingerprinting...")
        for label in ["A", "B"]:
            bridge = self.dual._bridge_a if label == "A" else self.dual._bridge_b
            config = self.dual.config_a if label == "A" else self.dual.config_b
            if bridge:
                fp_runner = CultureFingerprinter(bridge, config.culture_id, log_dir=self.log_dir)
                fp = fp_runner.run_full_battery()
                fp_path = fp_runner.save()
                # Store fingerprint summary in main HDF5
                if self._h5file:
                    self._h5file.attrs[f"fingerprint_{label}"] = json.dumps(fp.to_dict())
                log.info(f"Culture {label} fingerprint saved: {fp_path}")

        # Run all sessions
        for i, session in enumerate(self.schedule):
            if not self._running:
                break

            log.info(f"\n{'─'*60}")
            log.info(f"Session {i+1}/{len(self.schedule)}")
            self.run_session(session)

            # Rest between sessions (flush chemicals from sensors)
            if i < len(self.schedule) - 1:
                next_stim = self.schedule[i + 1]["stimulus"]
                current_stim = session["stimulus"]
                if next_stim != current_stim:
                    log.info(f"Switching stimulus: {current_stim} → {next_stim}")
                    log.info("Allow 2-3 minutes for chemical flush. Waiting 30s automatically...")
                    time.sleep(30)
                else:
                    time.sleep(5)

        # Post-experiment health check
        log.info("\nPost-experiment health check...")
        post_health = self.dual.check_health()

        # Finalize
        if self._h5file:
            self._h5file.attrs["end_time"] = datetime.now().isoformat()
            self._h5file.attrs["total_sessions"] = len(self._results)
            self._h5file.attrs["results_summary"] = json.dumps(self._results)
            self._h5file.close()

        log.info(f"\n{'═'*60}")
        log.info(f"EXPERIMENT COMPLETE: {len(self._results)} sessions")
        log.info(f"Data saved: {h5_path}")
        log.info(f"Run analysis: python chemical_analysis.py {h5_path}")

    def stop(self):
        self._running = False


# ─── CLI ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Dual-CL1 Chemical Sensory Experiment")
    parser.add_argument("--config", type=str, help="JSON config file")
    parser.add_argument("--culture-a-host", type=str, default="cl1-2544-144.device.cloud.corticallabs-test.com")
    parser.add_argument("--culture-a-id", type=str, default="CL1-2544-144")
    parser.add_argument("--culture-b-host", type=str, default=None, help="Second CL1 host")
    parser.add_argument("--culture-b-id", type=str, default="CL1-XXXX")
    parser.add_argument("--stimulus", type=str, nargs="+", default=None, help="Specific stimuli to run")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--serial-port", type=str, default=None, help="Arduino serial port")
    parser.add_argument("--duration", type=float, default=300.0, help="Per-session duration (s)")
    parser.add_argument("--max-amp", type=float, default=3.0)
    parser.add_argument("--log-dir", type=str, default="chem_experiment_data")
    args = parser.parse_args()

    # Load config file if provided
    if args.config and os.path.exists(args.config):
        with open(args.config) as f:
            cfg = json.load(f)
        args.culture_a_host = cfg.get("culture_a_host", args.culture_a_host)
        args.culture_a_id = cfg.get("culture_a_id", args.culture_a_id)
        args.culture_b_host = cfg.get("culture_b_host", args.culture_b_host)
        args.culture_b_id = cfg.get("culture_b_id", args.culture_b_id)
        args.reps = cfg.get("reps", args.reps)
        args.stimulus = cfg.get("stimuli", args.stimulus)

    # Override durations
    if args.duration != 300.0:
        for stim in STIMULUS_BATTERY.values():
            stim["duration_s"] = args.duration

    # Setup cultures
    culture_a = CultureConfig(
        culture_id=args.culture_a_id,
        host=args.culture_a_host,
        label="Primary",
    )
    culture_b = CultureConfig(
        culture_id=args.culture_b_id,
        host=args.culture_b_host or args.culture_a_host,  # Fallback to same host for single-culture mode
        label="Secondary",
    )

    dual = DualCL1Bridge(culture_a, culture_b, max_amplitude_ua=args.max_amp)

    # Connect
    success_a, success_b = dual.connect()
    if not success_a and not success_b:
        log.error("Failed to connect to any CL1 culture")
        sys.exit(1)
    if not success_b:
        log.warning("Only Culture A connected — running single-culture mode")

    # Arduino connection (optional)
    serial_bridge = None
    if args.serial_port:
        from chemical_sensor_bridge import ChemicalSensorBridge
        serial_bridge = ChemicalSensorBridge(port=args.serial_port, max_amplitude_ua=args.max_amp)
        if not serial_bridge.connect_serial():
            log.warning("Arduino not connected — running with synthetic sensor data")
            serial_bridge = None

    # Create experiment
    stimuli = args.stimulus or list(STIMULUS_BATTERY.keys())
    experiment = ChemicalExperiment(
        dual_bridge=dual,
        serial_bridge=serial_bridge,
        stimuli=stimuli,
        reps=args.reps,
        log_dir=args.log_dir,
    )

    # Handle Ctrl+C
    def sigint(sig, frame):
        log.info("Stopping experiment...")
        experiment.stop()
    signal.signal(signal.SIGINT, sigint)

    # Run
    try:
        experiment.run()
    finally:
        dual.disconnect()
        if serial_bridge:
            serial_bridge.disconnect()


if __name__ == "__main__":
    main()
