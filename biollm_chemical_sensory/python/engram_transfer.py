#!/usr/bin/env python3
"""Engram Transfer Execution Engine — Transfer chemical representations between cultures.

Implements the actual execution of engram transfers between CL1 cultures,
including stimulation delivery, response verification, iterative refinement,
and success metrics.

The core hypothesis: if Culture A develops a distinct spike pattern for "wine",
and we stimulate Culture B's encoding electrodes with that pattern, Culture B
will develop a similar internal representation — it will "learn" the wine
experience without direct chemical exposure.

Transfer Protocol:
    1. Extract source engram (mean spike response to stimulus from culture A)
    2. Map source readout pattern → target encoding electrode amplitudes
    3. Deliver transfer stimulation in controlled bursts
    4. After each burst, read target culture's response
    5. Compare target response to source engram (cosine similarity)
    6. Iteratively adjust stimulation amplitudes if similarity < threshold
    7. Record all data for post-hoc analysis

Success Criteria:
    - Target culture's response to transfer stimulation has cosine similarity
      > 0.5 with source engram
    - Similarity increases over the transfer session (learning curve)
    - Target culture's response to NOVEL presentation of the same chemical
      (if available) resembles the transferred engram

Usage:
    from engram_transfer import EngramTransferEngine
    from chemical_engram import ChemicalEngramExtractor
    from chemical_analysis import ExperimentData

    data = ExperimentData("experiment.h5")
    extractor = ChemicalEngramExtractor(data)
    extractor.extract_all()

    engine = EngramTransferEngine(dual_bridge, extractor)
    result = engine.execute_transfer("A", "B", "red_wine")
"""

import json
import logging
import os
import sys
import time
import numpy as np
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

sys.path.insert(0, os.path.expanduser("~/Documents/Dev/BioLLM_MC/minecraft_CL1"))
from minecraft_ai.cl1.channel_mapping import CHANNEL_GROUPS, DEAD_ELECTRODES

ENCODING_ELECTRODES = CHANNEL_GROUPS["encoding"]  # [1,2,3,5,6,8,9,10]

log = logging.getLogger("EngramTransfer")


@dataclass
class TransferResult:
    """Complete record of an engram transfer attempt."""
    source_culture: str
    target_culture: str
    stimulus: str
    timestamp: str = ""
    # Transfer execution
    n_cycles_delivered: int = 0
    total_duration_s: float = 0.0
    stim_pattern_initial: Dict[int, float] = field(default_factory=dict)
    stim_pattern_final: Dict[int, float] = field(default_factory=dict)
    # Similarity tracking
    similarity_history: List[float] = field(default_factory=list)
    initial_similarity: float = 0.0
    final_similarity: float = 0.0
    peak_similarity: float = 0.0
    # Learning curve
    learning_slope: float = 0.0  # Positive = improving similarity
    learning_curve_r2: float = 0.0
    # Success metrics
    converged: bool = False
    convergence_cycle: int = 0
    threshold: float = 0.5
    # Target response
    target_mean_response: Optional[np.ndarray] = None
    source_engram: Optional[np.ndarray] = None

    def to_dict(self) -> dict:
        return {
            "source_culture": self.source_culture,
            "target_culture": self.target_culture,
            "stimulus": self.stimulus,
            "timestamp": self.timestamp,
            "n_cycles_delivered": self.n_cycles_delivered,
            "total_duration_s": self.total_duration_s,
            "initial_similarity": self.initial_similarity,
            "final_similarity": self.final_similarity,
            "peak_similarity": self.peak_similarity,
            "learning_slope": self.learning_slope,
            "converged": self.converged,
            "convergence_cycle": self.convergence_cycle,
            "threshold": self.threshold,
        }


@dataclass
class TransferSession:
    """Running state during a transfer."""
    cycle: int = 0
    spike_responses: List[Dict] = field(default_factory=list)
    similarities: List[float] = field(default_factory=list)
    amplitudes_history: List[Dict[int, float]] = field(default_factory=list)


class EngramTransferEngine:
    """Executes engram transfers between CL1 cultures with verification."""

    def __init__(
        self,
        dual_bridge,  # DualCL1Bridge instance
        engram_extractor,  # ChemicalEngramExtractor instance
        max_amplitude_ua: float = 3.0,
        stim_freq_hz: float = 20.0,
        read_duration_ms: float = 100.0,
    ):
        self.dual = dual_bridge
        self.extractor = engram_extractor
        self.max_amp = max_amplitude_ua
        self.stim_freq = stim_freq_hz
        self.read_duration_ms = read_duration_ms

    def execute_transfer(
        self,
        source_culture: str,
        target_culture: str,
        stimulus: str,
        n_cycles: int = 100,
        duration_s: float = 60.0,
        similarity_threshold: float = 0.5,
        adaptive: bool = True,
        learning_rate: float = 0.1,
    ) -> TransferResult:
        """Execute a full engram transfer from source to target culture.

        Args:
            source_culture: "A" or "B"
            target_culture: "A" or "B" (must differ from source)
            stimulus: Name of the stimulus whose engram to transfer
            n_cycles: Maximum number of stimulation cycles
            duration_s: Maximum transfer duration in seconds
            similarity_threshold: Target similarity to declare convergence
            adaptive: If True, adjust stimulation based on response
            learning_rate: How much to adjust amplitudes per cycle (if adaptive)

        Returns:
            TransferResult with complete transfer record
        """
        result = TransferResult(
            source_culture=source_culture,
            target_culture=target_culture,
            stimulus=stimulus,
            timestamp=datetime.now().isoformat(),
            threshold=similarity_threshold,
        )

        # Get source engram
        engrams = self.extractor.engrams.get(source_culture, {})
        if stimulus not in engrams:
            log.error(f"No engram for {source_culture}/{stimulus}")
            return result

        source_engram = engrams[stimulus]
        result.source_engram = source_engram.mean_response

        # Compute initial stimulation pattern
        stim_pattern = self._compute_stim_pattern(source_engram.mean_response)
        result.stim_pattern_initial = dict(stim_pattern)

        log.info(f"{'='*60}")
        log.info(f"  ENGRAM TRANSFER: {source_culture} → {target_culture}")
        log.info(f"  Stimulus: {stimulus}")
        log.info(f"  Protocol: {n_cycles} cycles, {duration_s}s, threshold={similarity_threshold}")
        log.info(f"  Initial pattern: {stim_pattern}")
        log.info(f"{'='*60}")

        # Pre-transfer: measure baseline similarity
        baseline_response = self._stimulate_target(target_culture, stim_pattern)
        if baseline_response is not None:
            baseline_sim = self._compute_similarity(baseline_response, source_engram.mean_response)
            result.initial_similarity = baseline_sim
            log.info(f"  Baseline similarity: {baseline_sim:.3f}")

        # Transfer loop
        session = TransferSession()
        start = time.time()
        current_pattern = dict(stim_pattern)

        for cycle in range(n_cycles):
            if (time.time() - start) >= duration_s:
                break

            session.cycle = cycle + 1

            # Stimulate target culture
            response = self._stimulate_target(target_culture, current_pattern)
            if response is None:
                continue

            session.spike_responses.append(response)

            # Compute similarity to source engram
            response_vector = self._response_to_vector(response)
            sim = self._compute_similarity(response_vector, source_engram.mean_response)
            session.similarities.append(sim)
            result.similarity_history.append(sim)

            # Track peak
            if sim > result.peak_similarity:
                result.peak_similarity = sim

            # Check convergence
            if sim >= similarity_threshold and not result.converged:
                result.converged = True
                result.convergence_cycle = cycle + 1
                log.info(f"  Converged at cycle {cycle + 1}! similarity={sim:.3f}")

            # Adaptive adjustment
            if adaptive and not result.converged and cycle > 0 and cycle % 5 == 0:
                current_pattern = self._adapt_pattern(
                    current_pattern, response_vector,
                    source_engram.mean_response, learning_rate
                )
                session.amplitudes_history.append(dict(current_pattern))

            # Progress logging
            if (cycle + 1) % 10 == 0:
                recent_sims = session.similarities[-10:]
                mean_sim = np.mean(recent_sims) if recent_sims else 0
                log.info(f"  Cycle {cycle + 1}/{n_cycles}: "
                         f"sim={sim:.3f}, mean(last10)={mean_sim:.3f}")

        # Final metrics
        total_time = time.time() - start
        result.n_cycles_delivered = session.cycle
        result.total_duration_s = total_time
        result.stim_pattern_final = current_pattern

        if result.similarity_history:
            result.final_similarity = result.similarity_history[-1]

            # Learning curve analysis
            if len(result.similarity_history) >= 5:
                x = np.arange(len(result.similarity_history))
                coeffs = np.polyfit(x, result.similarity_history, 1)
                result.learning_slope = float(coeffs[0])

                # R-squared
                y_pred = np.polyval(coeffs, x)
                ss_res = np.sum((np.array(result.similarity_history) - y_pred) ** 2)
                ss_tot = np.sum((np.array(result.similarity_history) - np.mean(result.similarity_history)) ** 2)
                result.learning_curve_r2 = float(1 - ss_res / max(ss_tot, 1e-10))

        # Compute target mean response
        if session.spike_responses:
            vectors = [self._response_to_vector(r) for r in session.spike_responses[-20:]]
            result.target_mean_response = np.mean(vectors, axis=0)

        # Summary
        log.info(f"\n  Transfer complete:")
        log.info(f"    Cycles: {result.n_cycles_delivered}")
        log.info(f"    Duration: {result.total_duration_s:.1f}s")
        log.info(f"    Initial sim: {result.initial_similarity:.3f}")
        log.info(f"    Final sim: {result.final_similarity:.3f}")
        log.info(f"    Peak sim: {result.peak_similarity:.3f}")
        log.info(f"    Learning slope: {result.learning_slope:.5f}")
        log.info(f"    Converged: {result.converged}")

        return result

    def execute_batch_transfer(
        self,
        source: str,
        target: str,
        stimuli: Optional[List[str]] = None,
        **kwargs,
    ) -> Dict[str, TransferResult]:
        """Transfer engrams for all (or specified) stimuli."""
        if stimuli is None:
            stimuli = list(self.extractor.engrams.get(source, {}).keys())

        results = {}
        for stim in stimuli:
            log.info(f"\n{'~'*60}")
            log.info(f"  Batch transfer: {stim} ({source}→{target})")
            results[stim] = self.execute_transfer(source, target, stim, **kwargs)

            # Rest between transfers
            time.sleep(5.0)

        return results

    def verify_transfer(
        self,
        transfer_result: TransferResult,
        n_verification_cycles: int = 20,
    ) -> Dict:
        """Verify a transfer by re-stimulating and checking persistence.

        After a rest period, stimulate the target culture with the transfer
        pattern again and measure whether the response still resembles the
        source engram (persistence of transferred representation).
        """
        log.info(f"Verifying transfer: {transfer_result.stimulus} "
                 f"({transfer_result.source_culture}→{transfer_result.target_culture})")

        if transfer_result.source_engram is None:
            return {"error": "No source engram available"}

        # Wait for neural dynamics to settle
        log.info("  Resting 10s before verification...")
        time.sleep(10.0)

        # Re-stimulate with the final pattern
        pattern = transfer_result.stim_pattern_final
        target = transfer_result.target_culture
        source_vec = transfer_result.source_engram

        sims = []
        for i in range(n_verification_cycles):
            response = self._stimulate_target(target, pattern)
            if response:
                vec = self._response_to_vector(response)
                sim = self._compute_similarity(vec, source_vec)
                sims.append(sim)

        if not sims:
            return {"error": "No verification responses"}

        verification = {
            "mean_similarity": float(np.mean(sims)),
            "std_similarity": float(np.std(sims)),
            "min_similarity": float(np.min(sims)),
            "max_similarity": float(np.max(sims)),
            "n_cycles": len(sims),
            "persistent": float(np.mean(sims)) > transfer_result.threshold * 0.7,
            "vs_transfer_final": float(np.mean(sims)) - transfer_result.final_similarity,
        }

        status = "PERSISTENT" if verification["persistent"] else "DECAYED"
        log.info(f"  Verification: mean sim={verification['mean_similarity']:.3f} [{status}]")

        return verification

    # ─── Internal Methods ─────────────────────────────────────────────

    def _compute_stim_pattern(self, engram_vector: np.ndarray) -> Dict[int, float]:
        """Map a 64-dim engram vector to 8 encoding electrode amplitudes.

        Takes the source culture's readout spike pattern and maps the
        highest-activity channels to encoding electrode amplitudes.
        """
        # Get non-encoding, non-dead channels with activity
        readout_channels = [ch for ch in range(64)
                           if ch not in set(ENCODING_ELECTRODES)
                           and ch not in DEAD_ELECTRODES
                           and engram_vector[ch] > 0]

        if not readout_channels:
            # Fallback: use all channels
            readout_channels = [ch for ch in range(64) if engram_vector[ch] > 0]

        # Sort by activity, take top 8
        sorted_chs = sorted(readout_channels, key=lambda ch: engram_vector[ch], reverse=True)
        top_channels = sorted_chs[:len(ENCODING_ELECTRODES)]

        if not top_channels:
            return {ch: 0.5 for ch in ENCODING_ELECTRODES}

        max_activity = max(engram_vector[ch] for ch in top_channels)
        pattern = {}
        for i, ch in enumerate(top_channels):
            if i < len(ENCODING_ELECTRODES):
                amp = (engram_vector[ch] / max(max_activity, 1e-10)) * self.max_amp
                pattern[ENCODING_ELECTRODES[i]] = round(float(np.clip(amp, 0.1, self.max_amp)), 3)

        # Fill remaining encoding electrodes with minimum
        for e in ENCODING_ELECTRODES:
            if e not in pattern:
                pattern[e] = 0.0

        return pattern

    def _stimulate_target(self, culture: str, pattern: Dict[int, float]) -> Optional[Dict]:
        """Send stimulation to target culture and return spike response."""
        return self.dual.stimulate_one(culture, pattern)

    def _response_to_vector(self, response: Dict) -> np.ndarray:
        """Convert spike count dict to 64-dim numpy vector."""
        vec = np.zeros(64, dtype=float)
        for ch_str, count in response.items():
            ch = int(ch_str)
            if 0 <= ch < 64:
                vec[ch] = float(count)
        return vec

    def _compute_similarity(self, vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """Cosine similarity between two 64-dim vectors."""
        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)
        if norm_a < 1e-10 or norm_b < 1e-10:
            return 0.0
        return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))

    def _adapt_pattern(
        self,
        current_pattern: Dict[int, float],
        actual_response: np.ndarray,
        target_response: np.ndarray,
        learning_rate: float,
    ) -> Dict[int, float]:
        """Adaptively adjust stimulation pattern to improve target similarity.

        Uses gradient-free optimization: if the actual response is lower than
        target on certain channels, increase the corresponding electrode's
        amplitude, and vice versa.
        """
        new_pattern = dict(current_pattern)

        # Compute error per encoding electrode
        for i, electrode in enumerate(ENCODING_ELECTRODES):
            if electrode not in new_pattern:
                continue

            # Find which readout channels this electrode primarily drives
            # (approximate: use the electrode's index as a proxy)
            target_activity = target_response.sum() / max(len(ENCODING_ELECTRODES), 1)
            actual_activity = actual_response.sum() / max(len(ENCODING_ELECTRODES), 1)

            # Proportional adjustment
            if target_activity > 0:
                ratio = actual_activity / max(target_activity, 1e-10)
                if ratio < 0.8:
                    # Under-responding: increase amplitude
                    new_pattern[electrode] = min(
                        self.max_amp,
                        new_pattern[electrode] * (1.0 + learning_rate)
                    )
                elif ratio > 1.2:
                    # Over-responding: decrease amplitude
                    new_pattern[electrode] = max(
                        0.1,
                        new_pattern[electrode] * (1.0 - learning_rate)
                    )

            new_pattern[electrode] = round(new_pattern[electrode], 3)

        return new_pattern

    # ─── Serialization ────────────────────────────────────────────────

    def save_results(self, results: Dict[str, TransferResult], path: str):
        """Save transfer results to JSON."""
        import h5py

        with h5py.File(path, "w") as f:
            f.attrs["timestamp"] = datetime.now().isoformat()

            for stim, result in results.items():
                grp = f.create_group(stim)
                grp.attrs.update({
                    k: v for k, v in result.to_dict().items()
                    if not isinstance(v, (np.ndarray, list))
                })
                if result.similarity_history:
                    grp.create_dataset("similarity_history",
                                       data=np.array(result.similarity_history))
                if result.target_mean_response is not None:
                    grp.create_dataset("target_mean_response",
                                       data=result.target_mean_response)
                if result.source_engram is not None:
                    grp.create_dataset("source_engram",
                                       data=result.source_engram)

        log.info(f"Transfer results saved: {path}")
