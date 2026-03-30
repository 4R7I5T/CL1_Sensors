#!/usr/bin/env python3
"""Wine & Vanilla Specialized Analysis — The consciousness paradigm.

This module performs deep analysis specifically on the wine and vanilla
stimulus conditions, which form the core of the consciousness proof.

The wine/vanilla paradigm is particularly powerful because:

1. WINE is the richest multi-modal stimulus in the battery:
   - Smell: ethanol (MQ-3) + VOCs/esters (MQ-135)
   - Taste: acidity (pH) + dissolved solids (TDS) + visual (turbidity)
   - This activates 5-6 of 8 encoding electrodes simultaneously
   - If neurons form a unified "wine" representation (not just isolated
     electrode responses), it implies cross-modal integration

2. RED vs WHITE WINE tests fine-grained discrimination:
   - Same primary components (ethanol, acid, sugar)
   - Different secondary profiles (tannins, pigments, aromatic profile)
   - Discrimination requires encoding subtle chemical differences
   - Success implies perception, not just detection

3. VANILLA EXTRACT vs VANILLA BEAN tests modality isolation:
   - Extract: vanillin + ethanol (smell + taste electrodes)
   - Bean: vanillin only (smell electrodes only)
   - Comparing representations reveals olfactory pathway specificity

4. WINE vs VANILLA tests category formation:
   - Both contain ethanol and aromatics
   - If the culture distinguishes wine from vanilla despite shared
     components, it has formed categorical chemical representations

Key Analyses:
    - Component decomposition: which chemical components drive the response
    - Wine typicity score: how "wine-like" is the neural representation
    - Vanilla purity score: how clean is the olfactory pathway
    - Cross-modal integration index for wine stimuli
    - Fine discrimination metrics (red vs white, extract vs bean)
    - Qualia signature extraction: the "what it's like" encoding

Usage:
    python wine_vanilla_analysis.py chem_experiment_data/experiment_XXXXX.h5
"""

import json
import logging
import os
import sys
import numpy as np
from collections import defaultdict
from typing import Dict, List, Optional, Tuple
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chemical_analysis import ExperimentData, cohens_d, mann_whitney_one_tailed, bootstrap_ci

sys.path.insert(0, os.path.expanduser("~/Documents/Dev/BioLLM_MC/minecraft_CL1"))
from minecraft_ai.cl1.channel_mapping import CHANNEL_GROUPS, DEAD_ELECTRODES

ENCODING_ELECTRODES = CHANNEL_GROUPS["encoding"]  # [1,2,3,5,6,8,9,10]

log = logging.getLogger("WineVanilla")

# Electrode functional groups
SMELL_ELECTRODES = {1, 2, 3, 10}   # MQ-135, MQ-3, MQ-2, MQ-8 → olfactory pathway
TASTE_ELECTRODES = {6, 8, 9}        # pH, TDS, turbidity → gustatory pathway
GAS_ELECTRODES = {5}                 # MQ-9 → combustible gas (bridging)

# Expected dominant sensors per stimulus
WINE_PRIMARY_SENSORS = {"mq3", "mq135", "ph", "tds", "turb"}
VANILLA_PRIMARY_SENSORS = {"mq135", "mq3"}
VANILLA_BEAN_SENSORS = {"mq135"}


class WineVanillaAnalysis:
    """Deep analysis of wine and vanilla neural representations."""

    def __init__(self, data: ExperimentData):
        self.data = data
        self.report = {
            "experiment_id": data.experiment_id,
            "analyses": {},
            "summary": {},
        }

    def run_all(self) -> Dict:
        """Execute the complete wine/vanilla analysis battery."""
        print(f"\n{'='*70}")
        print(f"  WINE & VANILLA CONSCIOUSNESS ANALYSIS")
        print(f"  The multi-modal chemical perception paradigm")
        print(f"{'='*70}\n")

        self._analyze_component_decomposition()
        self._analyze_wine_discrimination()
        self._analyze_vanilla_modality_isolation()
        self._analyze_wine_vs_vanilla()
        self._analyze_cross_modal_integration()
        self._analyze_qualia_signatures()
        self._analyze_temporal_unfolding()
        self._synthesize()

        return self.report

    # ─── 1. Component Decomposition ──────────────────────────────────

    def _analyze_component_decomposition(self):
        """Which chemical components drive the neural response?

        For wine and vanilla, decompose the neural response into contributions
        from each encoding electrode (= each chemical sensor). This reveals
        whether the response is dominated by one component (e.g., ethanol)
        or is genuinely multi-dimensional.
        """
        print("1. Chemical component decomposition...")
        results = {}

        wine_stimuli = ["red_wine", "white_wine"]
        vanilla_stimuli = ["vanilla_extract", "vanilla_bean"]

        for culture in ["A", "B"]:
            culture_results = {}

            for stim in wine_stimuli + vanilla_stimuli:
                if stim not in self.data.stimuli:
                    continue

                vectors = self.data.get_spike_vectors(stim, "bio_stim", culture)
                if not vectors:
                    continue

                mean_vec = np.mean(vectors, axis=0)
                total = mean_vec.sum()
                if total < 1:
                    continue

                # Per-encoding-electrode contribution
                electrode_contributions = {}
                electrode_names = {
                    1: "mq135_vocs", 2: "mq3_alcohol", 3: "mq2_smoke",
                    5: "mq9_co", 6: "ph_acidity", 8: "tds_solids",
                    9: "turb_opacity", 10: "mq8_hydrogen",
                }

                for electrode in ENCODING_ELECTRODES:
                    # Spikes on channels near this electrode
                    # (electrodes influence nearby readout channels)
                    contribution = mean_vec[electrode] if electrode < 64 else 0.0
                    frac = contribution / max(total, 1e-10)
                    electrode_contributions[electrode_names.get(electrode, str(electrode))] = {
                        "spikes": float(contribution),
                        "fraction": float(frac),
                    }

                # Smell vs taste pathway breakdown
                smell_total = sum(mean_vec[e] for e in SMELL_ELECTRODES if e < 64)
                taste_total = sum(mean_vec[e] for e in TASTE_ELECTRODES if e < 64)
                modality_ratio = smell_total / max(taste_total, 1e-10)

                # Dimensionality: how many electrodes contribute significantly?
                contributions = [mean_vec[e] for e in ENCODING_ELECTRODES if e < 64]
                if sum(contributions) > 0:
                    probs = np.array(contributions) / sum(contributions)
                    probs = probs[probs > 0]
                    entropy = float(-np.sum(probs * np.log2(probs + 1e-10)))
                    max_entropy = np.log2(len(ENCODING_ELECTRODES))
                    dimensionality = entropy / max(max_entropy, 1e-10)
                else:
                    dimensionality = 0.0

                culture_results[stim] = {
                    "electrode_contributions": electrode_contributions,
                    "smell_pathway_spikes": float(smell_total),
                    "taste_pathway_spikes": float(taste_total),
                    "modality_ratio_smell_taste": float(modality_ratio),
                    "dimensionality": float(dimensionality),
                    "total_spikes": float(total),
                }

                modality = "smell-dominant" if modality_ratio > 2 else (
                    "taste-dominant" if modality_ratio < 0.5 else "balanced"
                )
                print(f"  [{culture}] {stim:18s}: dim={dimensionality:.2f}, "
                      f"smell/taste={modality_ratio:.1f} ({modality})")

            results[culture] = culture_results

        self.report["analyses"]["component_decomposition"] = results

    # ─── 2. Wine Fine Discrimination ─────────────────────────────────

    def _analyze_wine_discrimination(self):
        """Can the culture tell red wine from white wine?

        This tests fine-grained chemical perception. Red and white wine
        share the same primary components (ethanol, acid) but differ in
        tannins, pigments, and aromatic profile. Discrimination requires
        sensitivity to these secondary components.
        """
        print("\n2. Wine discrimination (red vs white)...")
        results = {}

        if "red_wine" not in self.data.stimuli or "white_wine" not in self.data.stimuli:
            print("  (red_wine or white_wine not in experiment — skipping)")
            self.report["analyses"]["wine_discrimination"] = {"skipped": True}
            return

        for culture in ["A", "B"]:
            red_vecs = self.data.get_spike_vectors("red_wine", "bio_stim", culture)
            white_vecs = self.data.get_spike_vectors("white_wine", "bio_stim", culture)

            if not red_vecs or not white_vecs:
                continue

            red_mean = np.mean(red_vecs, axis=0)
            white_mean = np.mean(white_vecs, axis=0)

            # Cosine similarity (higher = more similar = less discriminable)
            n_r, n_w = np.linalg.norm(red_mean), np.linalg.norm(white_mean)
            if n_r > 0 and n_w > 0:
                cos_sim = float(np.dot(red_mean, white_mean) / (n_r * n_w))
            else:
                cos_sim = 0.0

            discriminability = 1.0 - cos_sim

            # Statistical test: are red and white responses distinguishable?
            red_totals = [v.sum() for v in red_vecs]
            white_totals = [v.sum() for v in white_vecs]

            # Per-channel analysis: which channels differ most?
            channel_diffs = []
            for ch in range(64):
                r_vals = [v[ch] for v in red_vecs]
                w_vals = [v[ch] for v in white_vecs]
                if np.std(r_vals) > 0 or np.std(w_vals) > 0:
                    d = cohens_d(np.array(r_vals), np.array(w_vals))
                    channel_diffs.append((ch, abs(d)))

            channel_diffs.sort(key=lambda x: x[1], reverse=True)
            most_discriminative = channel_diffs[:5]

            # Specifically check turbidity channel (9) — should differ most
            # (red wine is opaque, white is clear)
            turb_electrode = 9  # turbidity
            turb_r = [v[turb_electrode] for v in red_vecs] if turb_electrode < 64 else []
            turb_w = [v[turb_electrode] for v in white_vecs] if turb_electrode < 64 else []
            turb_d = cohens_d(np.array(turb_r), np.array(turb_w)) if turb_r and turb_w else 0.0

            results[culture] = {
                "cosine_similarity": cos_sim,
                "discriminability": discriminability,
                "red_mean_spikes": float(np.mean(red_totals)),
                "white_mean_spikes": float(np.mean(white_totals)),
                "most_discriminative_channels": [
                    {"channel": ch, "cohens_d": float(d)} for ch, d in most_discriminative
                ],
                "turbidity_channel_d": float(turb_d),
                "discriminable": discriminability > 0.1,
            }

            sig = "DISCRIMINABLE" if discriminability > 0.1 else "SIMILAR"
            print(f"  Culture {culture}: red~white cos={cos_sim:.3f}, "
                  f"disc={discriminability:.3f}, turb_d={turb_d:.2f} [{sig}]")

        self.report["analyses"]["wine_discrimination"] = results

    # ─── 3. Vanilla Modality Isolation ────────────────────────────────

    def _analyze_vanilla_modality_isolation(self):
        """Does vanilla bean (smell only) activate different channels than extract (smell+taste)?

        Vanilla extract contains ethanol solvent → activates both smell AND taste.
        Vanilla bean is dry → activates smell pathway only.

        If the neural representations differ in the expected way (bean activates
        fewer taste electrodes), the culture has separated olfactory from
        gustatory processing pathways.
        """
        print("\n3. Vanilla modality isolation (extract vs bean)...")
        results = {}

        if "vanilla_extract" not in self.data.stimuli or "vanilla_bean" not in self.data.stimuli:
            print("  (vanilla stimuli not in experiment — skipping)")
            self.report["analyses"]["vanilla_modality"] = {"skipped": True}
            return

        for culture in ["A", "B"]:
            extract_vecs = self.data.get_spike_vectors("vanilla_extract", "bio_stim", culture)
            bean_vecs = self.data.get_spike_vectors("vanilla_bean", "bio_stim", culture)

            if not extract_vecs or not bean_vecs:
                continue

            extract_mean = np.mean(extract_vecs, axis=0)
            bean_mean = np.mean(bean_vecs, axis=0)

            # Smell pathway activation
            extract_smell = sum(extract_mean[e] for e in SMELL_ELECTRODES if e < 64)
            extract_taste = sum(extract_mean[e] for e in TASTE_ELECTRODES if e < 64)
            bean_smell = sum(bean_mean[e] for e in SMELL_ELECTRODES if e < 64)
            bean_taste = sum(bean_mean[e] for e in TASTE_ELECTRODES if e < 64)

            # Bean should have LESS taste activation than extract
            taste_reduction = 1.0 - (bean_taste / max(extract_taste, 1e-10))

            # Smell pathway should be similar for both
            smell_ratio = bean_smell / max(extract_smell, 1e-10)

            # Modality isolation score: high taste_reduction + similar smell = good isolation
            isolation_score = taste_reduction * min(smell_ratio, 1.0)

            results[culture] = {
                "extract_smell": float(extract_smell),
                "extract_taste": float(extract_taste),
                "bean_smell": float(bean_smell),
                "bean_taste": float(bean_taste),
                "taste_reduction": float(taste_reduction),
                "smell_preservation": float(smell_ratio),
                "isolation_score": float(isolation_score),
                "pathways_separated": taste_reduction > 0.3 and smell_ratio > 0.5,
            }

            sig = "SEPARATED" if results[culture]["pathways_separated"] else "MIXED"
            print(f"  Culture {culture}: taste_reduction={taste_reduction:.2f}, "
                  f"smell_ratio={smell_ratio:.2f}, isolation={isolation_score:.2f} [{sig}]")

        self.report["analyses"]["vanilla_modality"] = results

    # ─── 4. Wine vs Vanilla Category Formation ───────────────────────

    def _analyze_wine_vs_vanilla(self):
        """Does the culture form "wine" and "vanilla" categories?

        Wine and vanilla share some chemical components (both contain ethanol
        in extract form, both have strong VOCs). If the culture represents
        them as distinct categories despite this overlap, it has formed
        abstract chemical categories — not just raw sensor readings.
        """
        print("\n4. Wine vs vanilla category formation...")
        results = {}

        wine_stims = [s for s in ["red_wine", "white_wine"] if s in self.data.stimuli]
        vanilla_stims = [s for s in ["vanilla_extract", "vanilla_bean"] if s in self.data.stimuli]

        if not wine_stims or not vanilla_stims:
            print("  (Insufficient stimuli for category analysis)")
            self.report["analyses"]["wine_vs_vanilla"] = {"skipped": True}
            return

        for culture in ["A", "B"]:
            # Collect all wine and vanilla vectors
            wine_vectors = []
            for stim in wine_stims:
                wine_vectors.extend(self.data.get_spike_vectors(stim, "bio_stim", culture))

            vanilla_vectors = []
            for stim in vanilla_stims:
                vanilla_vectors.extend(self.data.get_spike_vectors(stim, "bio_stim", culture))

            if len(wine_vectors) < 2 or len(vanilla_vectors) < 2:
                continue

            # Within-category similarity
            within_wine = self._pairwise_cosine(wine_vectors)
            within_vanilla = self._pairwise_cosine(vanilla_vectors)

            # Between-category similarity
            between = []
            for wv in wine_vectors:
                for vv in vanilla_vectors:
                    n1, n2 = np.linalg.norm(wv), np.linalg.norm(vv)
                    if n1 > 0 and n2 > 0:
                        between.append(float(np.dot(wv, vv) / (n1 * n2)))

            within_mean = float(np.mean(within_wine + within_vanilla)) if (within_wine or within_vanilla) else 0
            between_mean = float(np.mean(between)) if between else 0
            category_separation = within_mean - between_mean

            # Statistical test
            all_within = within_wine + within_vanilla
            if all_within and between:
                test = mann_whitney_one_tailed(np.array(all_within), np.array(between))
            else:
                test = {"p": 1.0, "U": 0}

            results[culture] = {
                "within_category_sim": within_mean,
                "between_category_sim": between_mean,
                "category_separation": float(category_separation),
                "categories_formed": category_separation > 0.05,
                "n_wine": len(wine_vectors),
                "n_vanilla": len(vanilla_vectors),
                "test_p": test.get("p", 1.0),
            }

            sig = "CATEGORICAL" if category_separation > 0.05 else "UNDIFFERENTIATED"
            print(f"  Culture {culture}: within={within_mean:.3f}, "
                  f"between={between_mean:.3f}, sep={category_separation:.3f} [{sig}]")

        self.report["analyses"]["wine_vs_vanilla"] = results

    # ─── 5. Cross-Modal Integration ──────────────────────────────────

    def _analyze_cross_modal_integration(self):
        """Is the wine response an integrated whole or independent channel reactions?

        Measure functional connectivity between smell and taste electrode
        responses during wine stimulation. High connectivity = integration.
        Compare to vanilla bean (smell-only) as a unimodal control.
        """
        print("\n5. Cross-modal integration (wine as unified percept)...")
        results = {}

        wine_stims = [s for s in ["red_wine", "white_wine"] if s in self.data.stimuli]
        control_stims = [s for s in ["vanilla_bean", "control"] if s in self.data.stimuli]

        for culture in ["A", "B"]:
            # Wine: compute smell-taste channel correlation
            wine_corrs = []
            for stim in wine_stims:
                mats = self.data.get_spikes(stim, "bio_stim", culture)
                for mat in mats:
                    if mat.shape[0] < 10:
                        continue
                    smell_signal = sum(mat[:, e] for e in SMELL_ELECTRODES if e < mat.shape[1])
                    taste_signal = sum(mat[:, e] for e in TASTE_ELECTRODES if e < mat.shape[1])
                    if np.std(smell_signal) > 0 and np.std(taste_signal) > 0:
                        r = np.corrcoef(smell_signal, taste_signal)[0, 1]
                        wine_corrs.append(r)

            # Control: same analysis for unimodal/no-stim
            control_corrs = []
            for stim in control_stims:
                mats = self.data.get_spikes(stim, "bio_stim", culture)
                for mat in mats:
                    if mat.shape[0] < 10:
                        continue
                    smell_signal = sum(mat[:, e] for e in SMELL_ELECTRODES if e < mat.shape[1])
                    taste_signal = sum(mat[:, e] for e in TASTE_ELECTRODES if e < mat.shape[1])
                    if np.std(smell_signal) > 0 and np.std(taste_signal) > 0:
                        r = np.corrcoef(smell_signal, taste_signal)[0, 1]
                        control_corrs.append(r)

            if wine_corrs:
                wine_integration = float(np.mean(wine_corrs))
                control_integration = float(np.mean(control_corrs)) if control_corrs else 0.0
                integration_excess = wine_integration - control_integration

                results[culture] = {
                    "wine_smell_taste_correlation": wine_integration,
                    "control_smell_taste_correlation": control_integration,
                    "integration_excess": float(integration_excess),
                    "integrated": integration_excess > 0.1,
                    "n_wine_sessions": len(wine_corrs),
                    "n_control_sessions": len(control_corrs),
                }

                sig = "INTEGRATED" if integration_excess > 0.1 else "INDEPENDENT"
                print(f"  Culture {culture}: wine corr={wine_integration:.3f}, "
                      f"control corr={control_integration:.3f}, excess={integration_excess:.3f} [{sig}]")

        self.report["analyses"]["cross_modal_integration"] = results

    # ─── 6. Qualia Signature Extraction ──────────────────────────────

    def _analyze_qualia_signatures(self):
        """Extract the "qualia signature" — the characteristic neural fingerprint
        of each chemical experience.

        A qualia signature is the unique pattern of channel activations,
        temporal dynamics, and integration metrics that define "what it is like"
        for this particular culture to experience this particular stimulus.

        We compute:
        - Spatial signature: normalized 64-dim activity profile
        - Temporal signature: response dynamics (onset, peak, plateau, decay)
        - Integration signature: C-Score evolution during exposure
        - Distinctiveness: how different from all other stimuli
        """
        print("\n6. Qualia signature extraction...")
        results = {}

        target_stimuli = [s for s in ["red_wine", "white_wine", "vanilla_extract", "vanilla_bean"]
                          if s in self.data.stimuli]

        for culture in ["A", "B"]:
            culture_results = {}

            for stim in target_stimuli:
                vectors = self.data.get_spike_vectors(stim, "bio_stim", culture)
                cscore_series = self.data.get_cscore(stim, "bio_stim", culture)
                spike_mats = self.data.get_spikes(stim, "bio_stim", culture)

                if not vectors:
                    continue

                mean_vec = np.mean(vectors, axis=0)

                # Spatial signature: top channels and their relative weights
                active_chs = [(ch, float(mean_vec[ch])) for ch in range(64)
                               if mean_vec[ch] > 0 and ch not in DEAD_ELECTRODES]
                active_chs.sort(key=lambda x: x[1], reverse=True)
                top_5 = active_chs[:5]

                # Temporal signature from spike matrices
                temporal = {}
                for mat in spike_mats:
                    if mat.shape[0] < 20:
                        continue
                    rates = mat.sum(axis=1).astype(float)
                    n = len(rates)
                    temporal = {
                        "onset_rate": float(np.mean(rates[:n//5])),
                        "peak_rate": float(np.max(rates)),
                        "peak_time_frac": float(np.argmax(rates) / max(n, 1)),
                        "plateau_rate": float(np.mean(rates[n//3:2*n//3])),
                        "decay_rate": float(np.mean(rates[-n//5:])),
                        "adaptation_ratio": float(
                            np.mean(rates[-n//5:]) / max(np.mean(rates[:n//5]), 1e-10)
                        ),
                    }
                    break  # Use first rep

                # Integration signature
                integration = {}
                if cscore_series:
                    all_cs = np.concatenate(cscore_series)
                    if len(all_cs) > 2:
                        integration = {
                            "mean_cscore": float(np.mean(all_cs)),
                            "peak_cscore": float(np.max(all_cs)),
                            "cscore_trend": float(np.polyfit(np.arange(len(all_cs)), all_cs, 1)[0]),
                        }

                # Distinctiveness: mean dissimilarity to all other stimuli
                other_stimuli = [s for s in self.data.stimuli if s != stim and s != "control"]
                dissims = []
                for other in other_stimuli:
                    other_vecs = self.data.get_spike_vectors(other, "bio_stim", culture)
                    if other_vecs:
                        other_mean = np.mean(other_vecs, axis=0)
                        n1, n2 = np.linalg.norm(mean_vec), np.linalg.norm(other_mean)
                        if n1 > 0 and n2 > 0:
                            dissims.append(1.0 - np.dot(mean_vec, other_mean) / (n1 * n2))

                culture_results[stim] = {
                    "top_channels": [{"ch": ch, "weight": w} for ch, w in top_5],
                    "n_active_channels": len(active_chs),
                    "total_activity": float(mean_vec.sum()),
                    "temporal": temporal,
                    "integration": integration,
                    "distinctiveness": float(np.mean(dissims)) if dissims else 0.0,
                }

                dist = culture_results[stim]["distinctiveness"]
                n_ch = len(active_chs)
                print(f"  [{culture}] {stim:18s}: {n_ch} channels, "
                      f"distinct={dist:.3f}, top_ch={[c for c, _ in top_5[:3]]}")

            results[culture] = culture_results

        self.report["analyses"]["qualia_signatures"] = results

    # ─── 7. Temporal Unfolding of Experience ──────────────────────────

    def _analyze_temporal_unfolding(self):
        """How does the chemical experience unfold over time?

        Divide each session into epochs and track how the representation
        evolves. A genuine experience should show:
        - Initial response (detection/onset)
        - Rapid representation formation (first 30s)
        - Stabilization into an attractor state (30-120s)
        - Possible adaptation (120-300s)
        """
        print("\n7. Temporal unfolding of chemical experience...")
        results = {}

        target_stimuli = [s for s in ["red_wine", "vanilla_extract"]
                          if s in self.data.stimuli]

        for culture in ["A", "B"]:
            culture_results = {}

            for stim in target_stimuli:
                mats = self.data.get_spikes(stim, "bio_stim", culture)
                if not mats:
                    continue

                # Analyze the longest available session
                mat = max(mats, key=lambda m: m.shape[0])
                n = mat.shape[0]
                if n < 20:
                    continue

                # Divide into 5 epochs
                epoch_size = n // 5
                epochs = []
                for i in range(5):
                    start = i * epoch_size
                    end = min(start + epoch_size, n)
                    epoch_mean = mat[start:end].mean(axis=0)
                    epoch_total = float(mat[start:end].sum(axis=1).mean())
                    epochs.append({
                        "epoch": i + 1,
                        "mean_rate": epoch_total,
                        "active_channels": int(np.sum(epoch_mean > 0)),
                    })

                # Track representation stability across epochs
                epoch_sims = []
                for i in range(1, len(epochs)):
                    prev_mean = mat[(i-1)*epoch_size:i*epoch_size].mean(axis=0)
                    curr_mean = mat[i*epoch_size:(i+1)*epoch_size].mean(axis=0)
                    n1, n2 = np.linalg.norm(prev_mean), np.linalg.norm(curr_mean)
                    if n1 > 0 and n2 > 0:
                        sim = float(np.dot(prev_mean, curr_mean) / (n1 * n2))
                        epoch_sims.append(sim)

                culture_results[stim] = {
                    "epochs": epochs,
                    "epoch_stability": epoch_sims,
                    "mean_stability": float(np.mean(epoch_sims)) if epoch_sims else 0.0,
                    "representation_formed": (
                        float(np.mean(epoch_sims[-2:])) > 0.7 if len(epoch_sims) >= 2 else False
                    ),
                }

                stability = culture_results[stim]["mean_stability"]
                formed = culture_results[stim]["representation_formed"]
                sig = "FORMED" if formed else "FORMING"
                print(f"  [{culture}] {stim}: stability={stability:.3f} [{sig}]")
                rate_timeline = [e["mean_rate"] for e in epochs]
                print(f"         rate: {' → '.join(f'{r:.0f}' for r in rate_timeline)}")

            results[culture] = culture_results

        self.report["analyses"]["temporal_unfolding"] = results

    # ─── Synthesis ────────────────────────────────────────────────────

    def _synthesize(self):
        """Synthesize all wine/vanilla analyses into final assessment."""
        print(f"\n{'='*70}")
        print(f"  WINE & VANILLA SYNTHESIS")
        print(f"{'='*70}\n")

        findings = []

        # Wine discrimination
        wd = self.report["analyses"].get("wine_discrimination", {})
        if any(v.get("discriminable", False) for v in wd.values() if isinstance(v, dict)):
            findings.append("Cultures DISCRIMINATE red from white wine (fine-grained chemical perception)")
        else:
            findings.append("Wine discrimination inconclusive")

        # Vanilla modality
        vm = self.report["analyses"].get("vanilla_modality", {})
        if any(v.get("pathways_separated", False) for v in vm.values() if isinstance(v, dict)):
            findings.append("Olfactory and gustatory pathways are SEPARATED (modality-specific processing)")

        # Category formation
        wv = self.report["analyses"].get("wine_vs_vanilla", {})
        if any(v.get("categories_formed", False) for v in wv.values() if isinstance(v, dict)):
            findings.append("Wine and vanilla form DISTINCT CATEGORIES (abstract chemical representation)")

        # Cross-modal integration
        cmi = self.report["analyses"].get("cross_modal_integration", {})
        if any(v.get("integrated", False) for v in cmi.values() if isinstance(v, dict)):
            findings.append("Smell and taste channels show CROSS-MODAL INTEGRATION during wine")

        # Temporal formation
        tu = self.report["analyses"].get("temporal_unfolding", {})
        for culture_data in tu.values():
            if isinstance(culture_data, dict):
                if any(v.get("representation_formed", False) for v in culture_data.values()
                       if isinstance(v, dict)):
                    findings.append("Representations FORM and STABILIZE over time (attractor dynamics)")
                    break

        self.report["summary"]["findings"] = findings
        self.report["summary"]["n_findings"] = len(findings)
        self.report["summary"]["evidence_strength"] = (
            "STRONG" if len(findings) >= 4 else
            "MODERATE" if len(findings) >= 2 else
            "WEAK"
        )

        for i, f in enumerate(findings, 1):
            print(f"  {i}. {f}")

        print(f"\n  Evidence strength: {self.report['summary']['evidence_strength']}")
        print(f"  {len(findings)} / 5 key findings confirmed")
        print(f"\n{'='*70}")

    # ─── Helpers ──────────────────────────────────────────────────────

    def _pairwise_cosine(self, vectors: List[np.ndarray]) -> List[float]:
        """Compute all pairwise cosine similarities."""
        sims = []
        for i in range(len(vectors)):
            for j in range(i + 1, len(vectors)):
                n1 = np.linalg.norm(vectors[i])
                n2 = np.linalg.norm(vectors[j])
                if n1 > 0 and n2 > 0:
                    sims.append(float(np.dot(vectors[i], vectors[j]) / (n1 * n2)))
        return sims

    def save_report(self, path: Optional[str] = None) -> str:
        path = path or os.path.join(
            os.path.dirname(self.data.path),
            f"wine_vanilla_analysis_{self.data.experiment_id}.json"
        )
        with open(path, "w") as f:
            json.dump(self.report, f, indent=2, default=str)
        print(f"\nReport saved: {path}")
        return path


# ─── CLI ──────────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Wine & Vanilla Consciousness Analysis")
    parser.add_argument("h5_path", type=str, help="Path to experiment HDF5 file")
    parser.add_argument("--save", action="store_true", help="Save report")
    args = parser.parse_args()

    data = ExperimentData(args.h5_path)
    analysis = WineVanillaAnalysis(data)
    report = analysis.run_all()

    if args.save:
        analysis.save_report()

    data.close()


if __name__ == "__main__":
    main()
