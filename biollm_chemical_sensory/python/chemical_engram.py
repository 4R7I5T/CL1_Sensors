#!/usr/bin/env python3
"""Chemical Engram Extraction and Comparison.

Extracts chemical-stimulus-specific neural representations (engrams) from
each CL1 culture's experiment data, then compares and optionally attempts
to transfer representations between cultures.

This implements the engram transfer architecture from the BioLLM project:
    Phase 1: Culture fingerprinting (done in chemical_experiment.py)
    Phase 2: Engram extraction (bio → per-stimulus spike signatures)
    Phase 3: Engram comparison (A vs B representational similarity)
    Phase 4: Engram transfer prep (compute transfer stimulation patterns)

An "engram" here is a per-stimulus RESPONSE PROFILE: a 64-dimensional vector
representing the average spike pattern the culture produces when exposed to
a specific chemical stimulus. If culture A has learned a distinct pattern for
coffee, that pattern IS the coffee engram for culture A.

Transfer hypothesis: If we stimulate culture B with the spike pattern that
culture A uses for coffee (by mapping A's readout channels to B's encoding
channels), culture B may develop a similar internal representation without
ever being exposed to actual coffee.

Usage:
    python chemical_engram.py chem_experiment_data/experiment_XXXXX.h5
    python chemical_engram.py experiment.h5 --transfer-plan
"""

import argparse
import json
import os
import sys
import numpy as np
import h5py
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chemical_analysis import ExperimentData

sys.path.insert(0, os.path.expanduser("~/Documents/Dev/BioLLM_MC/minecraft_CL1"))
from minecraft_ai.cl1.channel_mapping import CHANNEL_GROUPS, DEAD_ELECTRODES, ALL_USABLE

ENCODING_ELECTRODES = CHANNEL_GROUPS["encoding"]

import logging
log = logging.getLogger("ChemEngram")


@dataclass
class ChemicalEngram:
    """A single stimulus-specific neural representation for one culture."""
    culture_id: str
    stimulus: str
    # The core engram: mean spike pattern across all reps (64-dim vector)
    mean_response: np.ndarray = field(default_factory=lambda: np.zeros(64))
    # Variability across reps (standard deviation)
    std_response: np.ndarray = field(default_factory=lambda: np.zeros(64))
    # Per-rep raw vectors for fine-grained analysis
    rep_responses: List[np.ndarray] = field(default_factory=list)
    # Derived metrics
    n_reps: int = 0
    active_channels: List[int] = field(default_factory=list)
    dominant_channel: int = 0
    total_spikes: float = 0.0
    spatial_entropy: float = 0.0
    # Consciousness during this stimulus
    mean_cscore: float = 0.0
    cscore_trend: float = 0.0  # Slope of C-Score over time (positive = increasing)

    def similarity(self, other: "ChemicalEngram") -> float:
        """Cosine similarity between two engrams."""
        norm_self = np.linalg.norm(self.mean_response)
        norm_other = np.linalg.norm(other.mean_response)
        if norm_self < 1e-10 or norm_other < 1e-10:
            return 0.0
        return float(np.dot(self.mean_response, other.mean_response) / (norm_self * norm_other))

    def pearson(self, other: "ChemicalEngram") -> float:
        """Pearson correlation between two engrams."""
        if np.std(self.mean_response) < 1e-10 or np.std(other.mean_response) < 1e-10:
            return 0.0
        return float(np.corrcoef(self.mean_response, other.mean_response)[0, 1])


@dataclass
class EngramTransferPlan:
    """Plan for transferring an engram from one culture to another.

    Maps the source culture's spike response pattern to stimulation
    amplitudes on the target culture's encoding electrodes.
    """
    source_culture: str
    target_culture: str
    stimulus: str
    # The stimulation pattern: {electrode: amplitude_ua}
    stim_pattern: Dict[int, float] = field(default_factory=dict)
    # Transfer parameters
    n_transfer_cycles: int = 100
    transfer_freq_hz: float = 20.0
    transfer_duration_s: float = 60.0
    # Verification: expected response similarity threshold
    similarity_threshold: float = 0.5


class ChemicalEngramExtractor:
    """Extracts and compares chemical engrams from experiment data."""

    def __init__(self, data: ExperimentData):
        self.data = data
        self.engrams: Dict[str, Dict[str, ChemicalEngram]] = {}  # {culture: {stimulus: engram}}

    def extract_all(self) -> Dict[str, Dict[str, ChemicalEngram]]:
        """Extract engrams for all cultures and stimuli."""
        print(f"\n{'═'*60}")
        print(f"  ENGRAM EXTRACTION")
        print(f"{'═'*60}\n")

        for culture in ["A", "B"]:
            self.engrams[culture] = {}
            for stim in self.data.stimuli:
                engram = self._extract_single(stim, culture)
                if engram is not None:
                    self.engrams[culture][stim] = engram

        return self.engrams

    def _extract_single(self, stimulus: str, culture: str) -> Optional[ChemicalEngram]:
        """Extract a single engram from bio_stim condition data."""
        vectors = self.data.get_spike_vectors(stimulus, "bio_stim", culture)
        if not vectors:
            return None

        engram = ChemicalEngram(
            culture_id=f"Culture_{culture}",
            stimulus=stimulus,
        )

        # Stack rep responses
        arr = np.array(vectors)  # (n_reps, 64)
        engram.rep_responses = vectors
        engram.n_reps = len(vectors)
        engram.mean_response = arr.mean(axis=0)
        engram.std_response = arr.std(axis=0) if len(vectors) > 1 else np.zeros(64)

        # Derived metrics
        engram.active_channels = [int(ch) for ch in range(64)
                                  if engram.mean_response[ch] > 0 and ch not in DEAD_ELECTRODES]
        engram.dominant_channel = int(np.argmax(engram.mean_response))
        engram.total_spikes = float(engram.mean_response.sum())

        # Spatial entropy
        pos = engram.mean_response[engram.mean_response > 0]
        if len(pos) > 0:
            probs = pos / pos.sum()
            engram.spatial_entropy = float(-np.sum(probs * np.log2(probs + 1e-10)))

        # C-Score
        cscore_series = self.data.get_cscore(stimulus, "bio_stim", culture)
        if cscore_series:
            all_cs = np.concatenate(cscore_series)
            engram.mean_cscore = float(np.mean(all_cs))
            if len(all_cs) > 2:
                x = np.arange(len(all_cs))
                slope = np.polyfit(x, all_cs, 1)[0]
                engram.cscore_trend = float(slope)

        print(f"  [{culture}] {stimulus}: {engram.n_reps} reps, "
              f"{len(engram.active_channels)} active ch, "
              f"{engram.total_spikes:.0f} mean spikes, "
              f"cs={engram.mean_cscore:.3f}")

        return engram

    def compare_cultures(self) -> Dict:
        """Compare engrams across cultures: same stimulus, different biology."""
        print(f"\n{'─'*60}")
        print(f"  CROSS-CULTURE COMPARISON")
        print(f"{'─'*60}\n")

        comparison = {}
        stimuli = set(self.engrams.get("A", {}).keys()) & set(self.engrams.get("B", {}).keys())

        for stim in sorted(stimuli):
            eng_a = self.engrams["A"][stim]
            eng_b = self.engrams["B"][stim]

            cos_sim = eng_a.similarity(eng_b)
            pearson_r = eng_a.pearson(eng_b)

            # Channel overlap: fraction of active channels shared
            set_a = set(eng_a.active_channels)
            set_b = set(eng_b.active_channels)
            overlap = len(set_a & set_b) / max(1, len(set_a | set_b))

            comparison[stim] = {
                "cosine_similarity": cos_sim,
                "pearson_r": pearson_r,
                "channel_overlap": overlap,
                "active_a": len(eng_a.active_channels),
                "active_b": len(eng_b.active_channels),
                "dominant_ch_a": eng_a.dominant_channel,
                "dominant_ch_b": eng_b.dominant_channel,
                "same_dominant": eng_a.dominant_channel == eng_b.dominant_channel,
            }

            print(f"  {stim:15s} | cos={cos_sim:.3f} | r={pearson_r:.3f} | "
                  f"overlap={overlap:.2f} | dom_A=ch{eng_a.dominant_channel} dom_B=ch{eng_b.dominant_channel}")

        # Discriminability: are different stimuli more different than same stimulus across cultures?
        if len(stimuli) >= 2:
            same_stim_sims = []
            diff_stim_sims = []

            stim_list = sorted(stimuli)
            for i, s1 in enumerate(stim_list):
                # Same stimulus across cultures
                if s1 in self.engrams["A"] and s1 in self.engrams["B"]:
                    same_stim_sims.append(self.engrams["A"][s1].similarity(self.engrams["B"][s1]))

                # Different stimuli within same culture
                for j in range(i + 1, len(stim_list)):
                    s2 = stim_list[j]
                    for culture in ["A", "B"]:
                        if s1 in self.engrams[culture] and s2 in self.engrams[culture]:
                            diff_stim_sims.append(
                                self.engrams[culture][s1].similarity(self.engrams[culture][s2])
                            )

            if same_stim_sims and diff_stim_sims:
                comparison["_discriminability"] = {
                    "same_stim_cross_culture_sim": float(np.mean(same_stim_sims)),
                    "diff_stim_within_culture_sim": float(np.mean(diff_stim_sims)),
                    "discriminable": np.mean(diff_stim_sims) < np.mean(same_stim_sims),
                }
                print(f"\n  Discriminability: same-stim cross-culture sim={np.mean(same_stim_sims):.3f}, "
                      f"diff-stim within-culture sim={np.mean(diff_stim_sims):.3f}")
                if np.mean(diff_stim_sims) < np.mean(same_stim_sims):
                    print(f"  → Cultures represent SAME stimulus more similarly than DIFFERENT stimuli ✓")
                else:
                    print(f"  → No clear discriminability between stimuli ✗")

        return comparison

    def compute_transfer_plan(
        self,
        source_culture: str,
        target_culture: str,
        stimulus: str,
        max_amplitude_ua: float = 3.0,
    ) -> Optional[EngramTransferPlan]:
        """Compute a stimulation pattern for transferring an engram.

        Takes the source culture's spike response to a stimulus and maps it
        to stimulation amplitudes on the target culture's encoding electrodes.

        The mapping works by:
        1. Get source culture's readout spike pattern for the stimulus
        2. Normalize to amplitude range
        3. Map the highest-activity readout channels to encoding electrodes

        This is a simplification of the full engram transfer architecture
        (which uses the 800K Izhikevich digital twin as an intermediary),
        but it's the first step: direct pattern imprinting.
        """
        if source_culture not in self.engrams or stimulus not in self.engrams[source_culture]:
            log.warning(f"No engram for {source_culture}/{stimulus}")
            return None

        engram = self.engrams[source_culture][stimulus]
        response = engram.mean_response

        # Get the top 8 readout channels (non-encoding, non-dead) by spike count
        readout_channels = [ch for ch in range(64)
                           if ch not in set(ENCODING_ELECTRODES) and ch not in DEAD_ELECTRODES]
        readout_activity = [(ch, response[ch]) for ch in readout_channels if response[ch] > 0]
        readout_activity.sort(key=lambda x: x[1], reverse=True)
        top_readout = readout_activity[:8]  # Top 8 to match 8 encoding electrodes

        if not top_readout:
            log.warning(f"No readout activity for {source_culture}/{stimulus}")
            return None

        # Normalize activities to 0–max_amplitude_ua range
        max_activity = max(a for _, a in top_readout)
        stim_pattern = {}
        for i, (ch, activity) in enumerate(top_readout):
            if i < len(ENCODING_ELECTRODES):
                normalized_amp = (activity / max_activity) * max_amplitude_ua
                stim_pattern[ENCODING_ELECTRODES[i]] = round(normalized_amp, 3)

        plan = EngramTransferPlan(
            source_culture=source_culture,
            target_culture=target_culture,
            stimulus=stimulus,
            stim_pattern=stim_pattern,
            n_transfer_cycles=100,
            transfer_freq_hz=20.0,
            transfer_duration_s=60.0,
        )

        print(f"\n  Transfer plan: {source_culture}→{target_culture} for '{stimulus}'")
        print(f"  Source readout channels: {[ch for ch, _ in top_readout]}")
        print(f"  Target stim pattern: {stim_pattern}")
        print(f"  Protocol: {plan.n_transfer_cycles} cycles @ {plan.transfer_freq_hz}Hz over {plan.transfer_duration_s}s")

        return plan

    def save_engrams(self, path: Optional[str] = None) -> str:
        """Save all engrams to HDF5."""
        path = path or os.path.join(
            os.path.dirname(self.data.path),
            f"engrams_{datetime.now().strftime('%Y%m%d_%H%M%S')}.h5"
        )

        with h5py.File(path, "w") as f:
            f.attrs["experiment"] = self.data.experiment_id
            f.attrs["timestamp"] = datetime.now().isoformat()

            for culture, stim_engrams in self.engrams.items():
                cg = f.create_group(culture)
                for stim, engram in stim_engrams.items():
                    sg = cg.create_group(stim)
                    sg.create_dataset("mean_response", data=engram.mean_response)
                    sg.create_dataset("std_response", data=engram.std_response)
                    sg.attrs["n_reps"] = engram.n_reps
                    sg.attrs["active_channels"] = engram.active_channels
                    sg.attrs["dominant_channel"] = engram.dominant_channel
                    sg.attrs["total_spikes"] = engram.total_spikes
                    sg.attrs["spatial_entropy"] = engram.spatial_entropy
                    sg.attrs["mean_cscore"] = engram.mean_cscore
                    sg.attrs["cscore_trend"] = engram.cscore_trend

                    # Per-rep data
                    for i, rep in enumerate(engram.rep_responses):
                        sg.create_dataset(f"rep_{i}", data=rep)

        print(f"\nEngrams saved: {path}")
        return path


# ─── CLI ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Chemical Engram Extraction")
    parser.add_argument("h5_path", type=str, help="Path to experiment HDF5 file")
    parser.add_argument("--transfer-plan", action="store_true", help="Compute engram transfer plans")
    parser.add_argument("--save", action="store_true", help="Save engrams to HDF5")
    args = parser.parse_args()

    data = ExperimentData(args.h5_path)
    extractor = ChemicalEngramExtractor(data)

    # Extract all engrams
    engrams = extractor.extract_all()

    # Cross-culture comparison
    comparison = extractor.compare_cultures()

    # Transfer plans
    if args.transfer_plan:
        print(f"\n{'─'*60}")
        print(f"  ENGRAM TRANSFER PLANS (A→B)")
        print(f"{'─'*60}")

        for stim in data.stimuli:
            plan = extractor.compute_transfer_plan("A", "B", stim)
            if plan:
                print()

    # Save
    if args.save:
        extractor.save_engrams()

    data.close()


if __name__ == "__main__":
    main()
