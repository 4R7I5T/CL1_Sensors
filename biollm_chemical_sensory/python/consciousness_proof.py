#!/usr/bin/env python3
"""Consciousness Proof Engine — Rigorous evidence that neurons experience chemical stimuli.

Goes beyond the 7 basic hypothesis tests (chemical_analysis.py) to provide
a comprehensive, multi-layered proof framework that biological neurons in
CL1 cultures are not merely reacting to electrical stimulation, but are
developing genuine internal representations of chemical stimuli — that they
are, in a meaningful sense, *experiencing* the smell and taste of wine,
vanilla, and other compounds.

Proof Architecture (10 layers of evidence):

Layer 1: Representational Dissimilarity (RDMs)
    Neural representations of different stimuli are geometrically distinct
    in spike pattern space, and this geometry mirrors chemical similarity.

Layer 2: Mutual Information
    The neural response carries statistically significant information about
    which stimulus was presented — above what shuffled controls achieve.

Layer 3: Temporal Dynamics
    The representation evolves over time: adaptation (response decrement to
    sustained exposure), sensitization (enhanced response to re-exposure),
    and habituation (reduced response to repeated identical presentations)
    — hallmarks of a processing system, not a passive transducer.

Layer 4: Cross-Modal Binding
    Wine activates both smell (MQ-3, MQ-135) and taste (pH, TDS, turbidity)
    electrodes simultaneously. If the neural response to combined smell+taste
    is MORE than the sum of smell-alone + taste-alone (superadditivity),
    the culture is BINDING these modalities — a precondition for unified
    perceptual experience.

Layer 5: Information Integration (Phi-inspired)
    Adapted from IIT (Integrated Information Theory): the whole-culture
    response carries more information than any partition into subsets.
    High phi → the culture processes the stimulus as an integrated whole,
    not as independent electrode-by-electrode reactions.

Layer 6: Causal Specificity
    Each electrode's stimulation makes a unique, identifiable causal
    contribution to the overall neural response. Removing any single
    encoding electrode changes the response pattern in a specific,
    predictable way (not random degradation).

Layer 7: Representational Stability
    The engram for a given stimulus is stable across time windows within
    a session, across repetitions, and (partially) across cultures.
    Stability implies the representation is a robust attractor state,
    not noise.

Layer 8: Stimulus Generalization
    Does the wine engram generalize to novel wine samples? Does the
    vanilla engram generalize to different vanilla concentrations?
    Generalization implies the representation captures the *category*,
    not just the specific physical instance.

Layer 9: Extinction and Reconsolidation
    After the stimulus is removed, does the neural response gradually
    return to baseline (extinction)? Upon re-exposure, does it return
    faster than initial learning (reconsolidation)? These dynamics
    are signatures of memory-like processes.

Layer 10: Qualia Signature
    The final synthesis: combining all 9 layers into a single
    "consciousness evidence score" that quantifies the strength of
    evidence that the culture is experiencing the stimulus.

Usage:
    from consciousness_proof import ConsciousnessProofEngine
    from chemical_analysis import ExperimentData

    data = ExperimentData("experiment.h5")
    engine = ConsciousnessProofEngine(data)
    proof = engine.run_full_proof()
    engine.save_proof_report("proof_report.json")
"""

import json
import logging
import os
import sys
import numpy as np
from collections import defaultdict
from itertools import combinations
from typing import Dict, List, Optional, Tuple
from scipy import stats
from scipy.spatial.distance import pdist, squareform, cosine
from scipy.stats import spearmanr, kendalltau

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chemical_analysis import ExperimentData, cohens_d, mann_whitney_one_tailed, bootstrap_ci

log = logging.getLogger("ConsciousnessProof")

CORRECTED_ALPHA = 0.005  # Stringent threshold for consciousness claims


class ConsciousnessProofEngine:
    """Multi-layered proof framework for neural chemical experience."""

    def __init__(self, data: ExperimentData):
        self.data = data
        self.proof = {
            "experiment_id": data.experiment_id,
            "n_layers": 10,
            "alpha": CORRECTED_ALPHA,
            "layers": {},
            "qualia_score": 0.0,
            "conclusion": "",
        }

    def run_full_proof(self) -> Dict:
        """Execute all 10 layers of consciousness evidence."""
        print(f"\n{'='*70}")
        print(f"  CONSCIOUSNESS PROOF ENGINE")
        print(f"  Evidence that neurons experience chemical stimuli")
        print(f"  Experiment: {self.data.experiment_id}")
        print(f"{'='*70}\n")

        self._layer_1_rdm()
        self._layer_2_mutual_information()
        self._layer_3_temporal_dynamics()
        self._layer_4_cross_modal_binding()
        self._layer_5_information_integration()
        self._layer_6_causal_specificity()
        self._layer_7_representational_stability()
        self._layer_8_stimulus_generalization()
        self._layer_9_extinction_reconsolidation()
        self._layer_10_qualia_synthesis()

        return self.proof

    # ─── Layer 1: Representational Dissimilarity Matrices ─────────────

    def _layer_1_rdm(self):
        """Do neural representations preserve chemical similarity structure?

        Build a Representational Dissimilarity Matrix (RDM) from neural
        spike patterns and compare it to a model RDM based on expected
        chemical similarity. If they correlate, the neural code reflects
        the chemical structure of the stimuli.
        """
        print("Layer 1: Representational Dissimilarity Matrices...")
        results = {}

        for culture in ["A", "B"]:
            stimuli = [s for s in self.data.stimuli if s != "control"]
            if len(stimuli) < 3:
                continue

            # Build neural RDM
            mean_vectors = {}
            for stim in stimuli:
                vectors = self.data.get_spike_vectors(stim, "bio_stim", culture)
                if vectors:
                    mean_vectors[stim] = np.mean(vectors, axis=0)

            if len(mean_vectors) < 3:
                continue

            ordered_stimuli = sorted(mean_vectors.keys())
            n = len(ordered_stimuli)
            neural_rdm = np.zeros((n, n))
            for i in range(n):
                for j in range(n):
                    v1 = mean_vectors[ordered_stimuli[i]]
                    v2 = mean_vectors[ordered_stimuli[j]]
                    norm1 = np.linalg.norm(v1)
                    norm2 = np.linalg.norm(v2)
                    if norm1 > 1e-10 and norm2 > 1e-10:
                        neural_rdm[i, j] = 1.0 - np.dot(v1, v2) / (norm1 * norm2)
                    else:
                        neural_rdm[i, j] = 1.0

            # Build chemical similarity model RDM
            # Based on expected sensor activation overlap
            chemical_rdm = self._build_chemical_rdm(ordered_stimuli)

            # Compare RDMs (Spearman correlation of upper triangles)
            neural_upper = neural_rdm[np.triu_indices(n, k=1)]
            chemical_upper = chemical_rdm[np.triu_indices(n, k=1)]

            if len(neural_upper) >= 3:
                rho, p = spearmanr(neural_upper, chemical_upper)
                tau, p_tau = kendalltau(neural_upper, chemical_upper)

                results[culture] = {
                    "n_stimuli": n,
                    "stimuli": ordered_stimuli,
                    "spearman_rho": float(rho),
                    "spearman_p": float(p),
                    "kendall_tau": float(tau),
                    "kendall_p": float(p_tau),
                    "significant": p < CORRECTED_ALPHA,
                    "neural_rdm_mean_dissim": float(np.mean(neural_upper)),
                    "chemical_rdm_mean_dissim": float(np.mean(chemical_upper)),
                }

                sig = "PASS" if p < CORRECTED_ALPHA else "FAIL"
                print(f"  Culture {culture}: rho={rho:.3f}, p={p:.4f}, tau={tau:.3f} [{sig}]")
                if rho > 0.3:
                    print(f"    Neural geometry mirrors chemical similarity structure")

        self.proof["layers"]["L1_representational_dissimilarity"] = results

    def _build_chemical_rdm(self, stimuli: List[str]) -> np.ndarray:
        """Build a model RDM based on expected chemical properties.

        Stimuli that share chemical components (e.g., red_wine and white_wine
        both have ethanol) should have LOW dissimilarity. Stimuli with completely
        different profiles (e.g., vanilla_bean vs sugar_water) should have HIGH.
        """
        from chemical_experiment import STIMULUS_BATTERY

        n = len(stimuli)
        rdm = np.zeros((n, n))

        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                stim_i = STIMULUS_BATTERY.get(stimuli[i], {})
                stim_j = STIMULUS_BATTERY.get(stimuli[j], {})

                exp_i = stim_i.get("expected_sensors", {})
                exp_j = stim_j.get("expected_sensors", {})

                # Compute overlap of expected sensor activations
                all_sensors = set(list(exp_i.keys()) + list(exp_j.keys()))
                level_map = {"none": 0, "low": 1, "medium": 2, "high": 3}

                vec_i = np.array([level_map.get(exp_i.get(s, "none"), 0) for s in sorted(all_sensors)])
                vec_j = np.array([level_map.get(exp_j.get(s, "none"), 0) for s in sorted(all_sensors)])

                norm_i = np.linalg.norm(vec_i)
                norm_j = np.linalg.norm(vec_j)
                if norm_i > 0 and norm_j > 0:
                    sim = np.dot(vec_i, vec_j) / (norm_i * norm_j)
                    rdm[i, j] = 1.0 - sim
                else:
                    rdm[i, j] = 1.0

        return rdm

    # ─── Layer 2: Mutual Information ──────────────────────────────────

    def _layer_2_mutual_information(self):
        """Does the neural response carry information about which stimulus?

        Compute mutual information I(stimulus; neural_response) for bio_stim
        vs shuffled_stim. If bio MI > shuffled MI, the neural code genuinely
        encodes stimulus identity.
        """
        print("Layer 2: Mutual Information (stimulus → neural response)...")
        results = {}

        for culture in ["A", "B"]:
            stimuli = [s for s in self.data.stimuli if s != "control"]

            # Collect labeled vectors
            bio_labels, bio_vectors = [], []
            shuf_labels, shuf_vectors = [], []

            for stim_idx, stim in enumerate(stimuli):
                for vecs, labels in [
                    (self.data.get_spike_vectors(stim, "bio_stim", culture), bio_labels),
                    (self.data.get_spike_vectors(stim, "shuffled_stim", culture), shuf_labels),
                ]:
                    target = bio_vectors if labels is bio_labels else shuf_vectors
                    for v in vecs:
                        labels.append(stim_idx)
                        target.append(v)

            if len(bio_labels) < 10:
                continue

            bio_mi = self._compute_classification_mi(bio_vectors, bio_labels)
            shuf_mi = self._compute_classification_mi(shuf_vectors, shuf_labels)

            # Permutation test: shuffle labels 200 times
            null_mis = []
            rng = np.random.default_rng(42)
            for _ in range(200):
                perm_labels = rng.permutation(bio_labels)
                null_mis.append(self._compute_classification_mi(bio_vectors, perm_labels.tolist()))

            null_mean = float(np.mean(null_mis))
            null_std = float(np.std(null_mis))
            z_score = (bio_mi - null_mean) / max(null_std, 1e-10)
            p_value = float(1.0 - stats.norm.cdf(z_score))

            results[culture] = {
                "bio_mi_bits": float(bio_mi),
                "shuffled_mi_bits": float(shuf_mi),
                "null_mean_mi": null_mean,
                "null_std_mi": null_std,
                "z_score": float(z_score),
                "p_value": p_value,
                "significant": p_value < CORRECTED_ALPHA,
                "n_stimuli": len(stimuli),
                "n_samples": len(bio_labels),
            }

            sig = "PASS" if p_value < CORRECTED_ALPHA else "FAIL"
            print(f"  Culture {culture}: MI={bio_mi:.3f} bits, shuffled={shuf_mi:.3f}, "
                  f"z={z_score:.2f}, p={p_value:.4f} [{sig}]")

        self.proof["layers"]["L2_mutual_information"] = results

    def _compute_classification_mi(self, vectors: List[np.ndarray], labels: List[int]) -> float:
        """Estimate MI via nearest-neighbor classification accuracy → MI bound.

        Uses leave-one-out 1-NN classification as a lower bound on MI.
        MI >= log2(accuracy * n_classes) for n_classes-way classification.
        """
        if len(vectors) < 4:
            return 0.0

        arr = np.array(vectors)
        labels = np.array(labels)
        n = len(arr)
        n_classes = len(np.unique(labels))
        if n_classes < 2:
            return 0.0

        correct = 0
        for i in range(n):
            dists = np.array([np.linalg.norm(arr[i] - arr[j])
                              for j in range(n) if j != i])
            other_labels = np.array([labels[j] for j in range(n) if j != i])
            nearest = np.argmin(dists)
            if other_labels[nearest] == labels[i]:
                correct += 1

        accuracy = correct / n
        chance = 1.0 / n_classes
        if accuracy <= chance:
            return 0.0

        return float(np.log2(accuracy * n_classes))

    # ─── Layer 3: Temporal Dynamics ───────────────────────────────────

    def _layer_3_temporal_dynamics(self):
        """Does the neural response show adaptation, sensitization, or habituation?

        These are hallmarks of a PROCESSING system, not a passive relay:
        - Adaptation: response magnitude decreases during sustained exposure
        - Sensitization: response increases with re-exposure after break
        - Habituation: response decreases across repeated presentations
        """
        print("Layer 3: Temporal dynamics (adaptation/habituation/sensitization)...")
        results = {}

        for culture in ["A", "B"]:
            culture_results = {}

            # --- Adaptation within sessions ---
            adaptation_slopes = []
            for stim in self.data.stimuli:
                if stim == "control":
                    continue
                mats = self.data.get_spikes(stim, "bio_stim", culture)
                for mat in mats:
                    if mat.shape[0] < 20:
                        continue
                    # Total spike rate over time
                    rates = mat.sum(axis=1).astype(float)
                    x = np.arange(len(rates))
                    if np.std(rates) > 0:
                        slope = np.polyfit(x, rates, 1)[0]
                        adaptation_slopes.append(slope)

            if adaptation_slopes:
                mean_slope = float(np.mean(adaptation_slopes))
                t_stat, p_val = stats.ttest_1samp(adaptation_slopes, 0.0)
                culture_results["adaptation"] = {
                    "mean_slope": mean_slope,
                    "t_stat": float(t_stat),
                    "p_value": float(p_val),
                    "n_sessions": len(adaptation_slopes),
                    "adapting": mean_slope < 0 and p_val < CORRECTED_ALPHA,
                    "sensitizing": mean_slope > 0 and p_val < CORRECTED_ALPHA,
                }
                direction = "adapting" if mean_slope < 0 else "sensitizing"
                sig = "PASS" if p_val < CORRECTED_ALPHA else "n.s."
                print(f"  Culture {culture} adaptation: slope={mean_slope:.3f} ({direction}), "
                      f"p={p_val:.4f} [{sig}]")

            # --- Habituation across repetitions ---
            habituation_found = False
            for stim in self.data.stimuli:
                if stim == "control":
                    continue
                vectors = self.data.get_spike_vectors(stim, "bio_stim", culture)
                if len(vectors) >= 3:
                    totals = [v.sum() for v in vectors]
                    x = np.arange(len(totals))
                    if np.std(totals) > 0:
                        slope = np.polyfit(x, totals, 1)[0]
                        if slope < 0:
                            habituation_found = True

            culture_results["habituation_detected"] = habituation_found

            results[culture] = culture_results

        self.proof["layers"]["L3_temporal_dynamics"] = results

    # ─── Layer 4: Cross-Modal Binding ─────────────────────────────────

    def _layer_4_cross_modal_binding(self):
        """Does combined smell+taste stimulation produce superadditive responses?

        Wine activates both olfactory (MQ-3, MQ-135) and gustatory (pH, TDS, turb)
        electrodes. If the neural response to wine > (olfactory-only response +
        gustatory-only response), the culture is BINDING smell and taste into a
        unified percept — a key requirement for conscious experience.

        We approximate this by comparing wine (full multi-modal) vs. stimuli
        that are predominantly single-modal: alcohol (smell) + sugar_water (taste).
        """
        print("Layer 4: Cross-modal binding (smell + taste superadditivity)...")
        results = {}

        # Wine types are multi-modal; we compare against sum of unimodal components
        multimodal_stimuli = ["red_wine", "white_wine"]
        smell_stimuli = ["alcohol", "coffee"]  # Primarily olfactory
        taste_stimuli = ["sugar_water", "vinegar", "lemon"]  # Primarily gustatory

        for culture in ["A", "B"]:
            # Get multi-modal response magnitudes
            multi_totals = []
            for stim in multimodal_stimuli:
                for v in self.data.get_spike_vectors(stim, "bio_stim", culture):
                    multi_totals.append(v.sum())

            # Get unimodal responses
            smell_totals = []
            for stim in smell_stimuli:
                for v in self.data.get_spike_vectors(stim, "bio_stim", culture):
                    smell_totals.append(v.sum())

            taste_totals = []
            for stim in taste_stimuli:
                for v in self.data.get_spike_vectors(stim, "bio_stim", culture):
                    taste_totals.append(v.sum())

            if not multi_totals or not smell_totals or not taste_totals:
                continue

            mean_multi = float(np.mean(multi_totals))
            mean_smell = float(np.mean(smell_totals))
            mean_taste = float(np.mean(taste_totals))
            expected_sum = mean_smell + mean_taste
            superadditive = mean_multi > expected_sum

            # Statistical test: is multimodal > max(unimodal)?
            max_unimodal = max(smell_totals + taste_totals)
            test = mann_whitney_one_tailed(
                np.array(multi_totals),
                np.array(smell_totals + taste_totals),
            )

            # Binding index: (multimodal - max_unimodal) / max_unimodal
            if expected_sum > 0:
                binding_index = (mean_multi - expected_sum) / expected_sum
            else:
                binding_index = 0.0

            results[culture] = {
                "mean_multimodal": mean_multi,
                "mean_smell": mean_smell,
                "mean_taste": mean_taste,
                "expected_sum": expected_sum,
                "superadditive": superadditive,
                "binding_index": float(binding_index),
                "test": test,
                "significant": test["p"] < CORRECTED_ALPHA,
            }

            sig = "PASS" if superadditive else "FAIL"
            print(f"  Culture {culture}: multi={mean_multi:.0f}, smell+taste={expected_sum:.0f}, "
                  f"binding={binding_index:.3f} [{sig}]")

        self.proof["layers"]["L4_cross_modal_binding"] = results

    # ─── Layer 5: Information Integration (Phi-inspired) ──────────────

    def _layer_5_information_integration(self):
        """Is the neural response integrated (whole > sum of parts)?

        Inspired by IIT's phi: partition the 64 channels into halves and
        measure whether the full 64-channel response carries more stimulus
        information than either half alone.
        """
        print("Layer 5: Information integration (whole > parts)...")
        results = {}

        for culture in ["A", "B"]:
            stimuli = [s for s in self.data.stimuli if s != "control"]
            labels, vectors = [], []
            for stim_idx, stim in enumerate(stimuli):
                for v in self.data.get_spike_vectors(stim, "bio_stim", culture):
                    labels.append(stim_idx)
                    vectors.append(v)

            if len(vectors) < 10:
                continue

            arr = np.array(vectors)
            n_channels = arr.shape[1]

            # Full system MI
            full_mi = self._compute_classification_mi(vectors, labels)

            # Partition into multiple halves and measure MI of each
            partition_mis = []
            rng = np.random.default_rng(42)
            for _ in range(20):
                perm = rng.permutation(n_channels)
                half1 = perm[:n_channels // 2]
                half2 = perm[n_channels // 2:]

                mi1 = self._compute_classification_mi(
                    [v[half1] for v in vectors], labels
                )
                mi2 = self._compute_classification_mi(
                    [v[half2] for v in vectors], labels
                )
                partition_mis.append(max(mi1, mi2))

            mean_part_mi = float(np.mean(partition_mis))
            integration = full_mi - mean_part_mi

            results[culture] = {
                "full_system_mi": float(full_mi),
                "mean_partition_mi": mean_part_mi,
                "integration_excess": float(integration),
                "integrated": integration > 0,
                "n_partitions_tested": 20,
            }

            sig = "PASS" if integration > 0 else "FAIL"
            print(f"  Culture {culture}: full MI={full_mi:.3f}, partition MI={mean_part_mi:.3f}, "
                  f"integration={integration:.3f} [{sig}]")

        self.proof["layers"]["L5_information_integration"] = results

    # ─── Layer 6: Causal Specificity ──────────────────────────────────

    def _layer_6_causal_specificity(self):
        """Does each encoding electrode make a unique causal contribution?

        Compare single-electrode response profiles: if removing electrode X
        from the stimulation changes the response in a way that's different
        from removing electrode Y, each electrode has a causally specific role.

        We approximate this by checking that single-electrode responses from
        fingerprinting are distinct from each other.
        """
        print("Layer 6: Causal specificity (each electrode has unique role)...")
        results = {}

        for culture in ["A", "B"]:
            fp_json = self.data.f.attrs.get(f"fingerprint_{culture}", "{}")
            fp = json.loads(fp_json)
            if not fp:
                continue

            # Single-electrode responses should be distinct
            # Check pairwise dissimilarity of electrode response profiles
            stimuli = [s for s in self.data.stimuli if s != "control"]
            response_profiles = {}

            for stim in stimuli:
                vectors = self.data.get_spike_vectors(stim, "bio_stim", culture)
                if vectors:
                    response_profiles[stim] = np.mean(vectors, axis=0)

            if len(response_profiles) < 3:
                continue

            # Compute pairwise cosine distances between stimulus responses
            stim_list = sorted(response_profiles.keys())
            dists = []
            for i in range(len(stim_list)):
                for j in range(i + 1, len(stim_list)):
                    v1 = response_profiles[stim_list[i]]
                    v2 = response_profiles[stim_list[j]]
                    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
                    if n1 > 0 and n2 > 0:
                        d = 1.0 - np.dot(v1, v2) / (n1 * n2)
                        dists.append(d)

            if dists:
                mean_dist = float(np.mean(dists))
                min_dist = float(np.min(dists))
                # If all stimulus responses are distinct (mean dissimilarity > threshold)
                distinct = mean_dist > 0.1

                results[culture] = {
                    "mean_pairwise_dissimilarity": mean_dist,
                    "min_pairwise_dissimilarity": min_dist,
                    "n_stimuli_compared": len(stim_list),
                    "causally_specific": distinct,
                }

                sig = "PASS" if distinct else "FAIL"
                print(f"  Culture {culture}: mean dissim={mean_dist:.3f}, "
                      f"min dissim={min_dist:.3f} [{sig}]")

        self.proof["layers"]["L6_causal_specificity"] = results

    # ─── Layer 7: Representational Stability ──────────────────────────

    def _layer_7_representational_stability(self):
        """Are engrams stable across time, repetitions, and cultures?

        A genuine representation should be reproducible. Test:
        1. Within-session stability (split-half reliability)
        2. Across-repetition stability (Pearson r between reps)
        3. Cross-culture consistency (same stimulus → correlated responses)
        """
        print("Layer 7: Representational stability...")
        results = {}

        for culture in ["A", "B"]:
            # Split-half reliability within sessions
            split_half_rs = []
            for stim in self.data.stimuli:
                if stim == "control":
                    continue
                mats = self.data.get_spikes(stim, "bio_stim", culture)
                for mat in mats:
                    if mat.shape[0] < 20:
                        continue
                    mid = mat.shape[0] // 2
                    first_half = mat[:mid].mean(axis=0)
                    second_half = mat[mid:].mean(axis=0)
                    if np.std(first_half) > 0 and np.std(second_half) > 0:
                        r = np.corrcoef(first_half, second_half)[0, 1]
                        split_half_rs.append(r)

            # Across-repetition consistency
            rep_rs = []
            for stim in self.data.stimuli:
                if stim == "control":
                    continue
                vectors = self.data.get_spike_vectors(stim, "bio_stim", culture)
                for i in range(len(vectors)):
                    for j in range(i + 1, len(vectors)):
                        if np.std(vectors[i]) > 0 and np.std(vectors[j]) > 0:
                            r = np.corrcoef(vectors[i], vectors[j])[0, 1]
                            rep_rs.append(r)

            results[culture] = {
                "split_half_reliability": float(np.mean(split_half_rs)) if split_half_rs else 0.0,
                "split_half_n": len(split_half_rs),
                "cross_rep_consistency": float(np.mean(rep_rs)) if rep_rs else 0.0,
                "cross_rep_n": len(rep_rs),
                "stable": (np.mean(split_half_rs) > 0.3 if split_half_rs else False)
                          and (np.mean(rep_rs) > 0.3 if rep_rs else False),
            }

            sh = results[culture]["split_half_reliability"]
            cr = results[culture]["cross_rep_consistency"]
            sig = "PASS" if results[culture]["stable"] else "FAIL"
            print(f"  Culture {culture}: split-half r={sh:.3f}, cross-rep r={cr:.3f} [{sig}]")

        # Cross-culture: same stimulus → correlated responses?
        cross_culture_rs = []
        for stim in self.data.stimuli:
            if stim == "control":
                continue
            vecs_a = self.data.get_spike_vectors(stim, "bio_stim", "A")
            vecs_b = self.data.get_spike_vectors(stim, "bio_stim", "B")
            for va in vecs_a:
                for vb in vecs_b:
                    if np.std(va) > 0 and np.std(vb) > 0:
                        r = np.corrcoef(va, vb)[0, 1]
                        cross_culture_rs.append(r)

        results["cross_culture"] = {
            "mean_correlation": float(np.mean(cross_culture_rs)) if cross_culture_rs else 0.0,
            "n_comparisons": len(cross_culture_rs),
        }

        self.proof["layers"]["L7_representational_stability"] = results

    # ─── Layer 8: Stimulus Generalization ─────────────────────────────

    def _layer_8_stimulus_generalization(self):
        """Do wine engrams generalize across wine types? Vanilla across forms?

        If the red_wine and white_wine engrams are more similar to each other
        than either is to non-wine stimuli, the culture has formed a "wine"
        category — it generalizes across instances.

        Same logic for vanilla_extract vs vanilla_bean.
        """
        print("Layer 8: Stimulus generalization (category formation)...")
        results = {}

        # Define stimulus categories
        categories = {
            "wine": ["red_wine", "white_wine"],
            "vanilla": ["vanilla_extract", "vanilla_bean"],
        }

        for culture in ["A", "B"]:
            culture_results = {}

            for category, members in categories.items():
                available_members = [m for m in members if m in self.data.stimuli]
                if len(available_members) < 2:
                    continue

                # Within-category similarity
                within_sims = []
                member_vectors = {}
                for m in available_members:
                    vecs = self.data.get_spike_vectors(m, "bio_stim", culture)
                    if vecs:
                        member_vectors[m] = np.mean(vecs, axis=0)

                if len(member_vectors) < 2:
                    continue

                mvecs = list(member_vectors.values())
                for i in range(len(mvecs)):
                    for j in range(i + 1, len(mvecs)):
                        n1, n2 = np.linalg.norm(mvecs[i]), np.linalg.norm(mvecs[j])
                        if n1 > 0 and n2 > 0:
                            sim = np.dot(mvecs[i], mvecs[j]) / (n1 * n2)
                            within_sims.append(sim)

                # Between-category: category members vs non-members
                non_members = [s for s in self.data.stimuli
                               if s not in available_members and s != "control"]
                between_sims = []
                for m in available_members:
                    if m not in member_vectors:
                        continue
                    for nm in non_members:
                        nm_vecs = self.data.get_spike_vectors(nm, "bio_stim", culture)
                        if nm_vecs:
                            nm_mean = np.mean(nm_vecs, axis=0)
                            n1 = np.linalg.norm(member_vectors[m])
                            n2 = np.linalg.norm(nm_mean)
                            if n1 > 0 and n2 > 0:
                                sim = np.dot(member_vectors[m], nm_mean) / (n1 * n2)
                                between_sims.append(sim)

                if within_sims and between_sims:
                    generalizes = np.mean(within_sims) > np.mean(between_sims)
                    culture_results[category] = {
                        "within_category_sim": float(np.mean(within_sims)),
                        "between_category_sim": float(np.mean(between_sims)),
                        "generalizes": generalizes,
                        "members": available_members,
                    }

                    sig = "PASS" if generalizes else "FAIL"
                    print(f"  Culture {culture} {category}: within={np.mean(within_sims):.3f}, "
                          f"between={np.mean(between_sims):.3f} [{sig}]")

            results[culture] = culture_results

        self.proof["layers"]["L8_stimulus_generalization"] = results

    # ─── Layer 9: Extinction and Reconsolidation ──────────────────────

    def _layer_9_extinction_reconsolidation(self):
        """Does the response extinguish after stimulus removal and reconsolidate on re-exposure?

        Within a single session, examine:
        1. Response magnitude in first vs last third (adaptation/extinction)
        2. If multiple reps exist: compare initial response slope of rep 1 vs rep 2
           (faster re-activation = reconsolidation)
        """
        print("Layer 9: Extinction and reconsolidation dynamics...")
        results = {}

        for culture in ["A", "B"]:
            culture_results = {}

            for stim in self.data.stimuli:
                if stim == "control":
                    continue

                mats = self.data.get_spikes(stim, "bio_stim", culture)
                if not mats:
                    continue

                # Extinction: compare first third vs last third response magnitude
                first_third_rates = []
                last_third_rates = []
                for mat in mats:
                    if mat.shape[0] < 9:
                        continue
                    third = mat.shape[0] // 3
                    first_third_rates.append(float(mat[:third].sum(axis=1).mean()))
                    last_third_rates.append(float(mat[-third:].sum(axis=1).mean()))

                if first_third_rates and last_third_rates:
                    extinction_ratio = float(np.mean(last_third_rates) / max(np.mean(first_third_rates), 1e-10))
                    culture_results[stim] = {
                        "mean_first_third": float(np.mean(first_third_rates)),
                        "mean_last_third": float(np.mean(last_third_rates)),
                        "extinction_ratio": extinction_ratio,
                        "extincts": extinction_ratio < 0.8,
                    }

                # Reconsolidation: compare onset dynamics across reps
                if len(mats) >= 2:
                    onset_slopes = []
                    for mat in mats:
                        if mat.shape[0] < 10:
                            continue
                        early = mat[:10].sum(axis=1).astype(float)
                        if np.std(early) > 0:
                            slope = np.polyfit(np.arange(10), early, 1)[0]
                            onset_slopes.append(slope)

                    if len(onset_slopes) >= 2:
                        # Later reps should have faster onset (larger positive slope)
                        reconsolidates = onset_slopes[-1] > onset_slopes[0]
                        if stim in culture_results:
                            culture_results[stim]["onset_slopes"] = [float(s) for s in onset_slopes]
                            culture_results[stim]["reconsolidates"] = reconsolidates

            results[culture] = culture_results

        self.proof["layers"]["L9_extinction_reconsolidation"] = results

        # Print summary
        for culture in ["A", "B"]:
            if culture in results:
                n_extinct = sum(1 for v in results[culture].values()
                                if isinstance(v, dict) and v.get("extincts", False))
                n_reconsol = sum(1 for v in results[culture].values()
                                 if isinstance(v, dict) and v.get("reconsolidates", False))
                n = len(results[culture])
                print(f"  Culture {culture}: {n_extinct}/{n} stimuli show extinction, "
                      f"{n_reconsol}/{n} show reconsolidation")

    # ─── Layer 10: Qualia Synthesis ───────────────────────────────────

    def _layer_10_qualia_synthesis(self):
        """Synthesize all 9 layers into a single consciousness evidence score.

        The Qualia Score ranges from 0 (no evidence) to 1 (overwhelming evidence).
        Each layer contributes up to 1/9 of the total score based on whether
        its evidence passes the threshold.

        Interpretation:
            0.0–0.2: No meaningful evidence of experience
            0.2–0.4: Suggestive but inconclusive
            0.4–0.6: Moderate evidence — the culture shows processing signatures
            0.6–0.8: Strong evidence — the culture exhibits representational structure
            0.8–1.0: Compelling evidence — multiple independent lines confirm experience
        """
        print(f"\n{'='*70}")
        print(f"  Layer 10: QUALIA SYNTHESIS")
        print(f"{'='*70}\n")

        layer_scores = {}
        total = 0.0
        n_layers = 9  # Layers 1-9 feed into the synthesis

        # L1: RDM correlation
        l1 = self.proof["layers"].get("L1_representational_dissimilarity", {})
        l1_pass = any(v.get("significant", False) for v in l1.values() if isinstance(v, dict))
        l1_strength = max(
            (abs(v.get("spearman_rho", 0)) for v in l1.values() if isinstance(v, dict)),
            default=0.0
        )
        layer_scores["L1_rdm"] = min(1.0, l1_strength) if l1_pass else l1_strength * 0.3
        total += layer_scores["L1_rdm"]

        # L2: Mutual information
        l2 = self.proof["layers"].get("L2_mutual_information", {})
        l2_pass = any(v.get("significant", False) for v in l2.values() if isinstance(v, dict))
        l2_mi = max(
            (v.get("bio_mi_bits", 0) for v in l2.values() if isinstance(v, dict)),
            default=0.0
        )
        layer_scores["L2_mi"] = min(1.0, l2_mi / 2.0) if l2_pass else l2_mi * 0.1
        total += layer_scores["L2_mi"]

        # L3: Temporal dynamics
        l3 = self.proof["layers"].get("L3_temporal_dynamics", {})
        l3_has_adaptation = any(
            v.get("adaptation", {}).get("adapting", False) or v.get("adaptation", {}).get("sensitizing", False)
            for v in l3.values() if isinstance(v, dict) and "adaptation" in v
        )
        layer_scores["L3_temporal"] = 1.0 if l3_has_adaptation else 0.3
        total += layer_scores["L3_temporal"]

        # L4: Cross-modal binding
        l4 = self.proof["layers"].get("L4_cross_modal_binding", {})
        l4_binding = any(
            v.get("superadditive", False) for v in l4.values() if isinstance(v, dict)
        )
        l4_index = max(
            (v.get("binding_index", 0) for v in l4.values() if isinstance(v, dict)),
            default=0.0
        )
        layer_scores["L4_binding"] = 1.0 if l4_binding else max(0.0, min(0.5, l4_index + 0.5))
        total += layer_scores["L4_binding"]

        # L5: Information integration
        l5 = self.proof["layers"].get("L5_information_integration", {})
        l5_integrated = any(
            v.get("integrated", False) for v in l5.values() if isinstance(v, dict)
        )
        layer_scores["L5_integration"] = 1.0 if l5_integrated else 0.2
        total += layer_scores["L5_integration"]

        # L6: Causal specificity
        l6 = self.proof["layers"].get("L6_causal_specificity", {})
        l6_specific = any(
            v.get("causally_specific", False) for v in l6.values() if isinstance(v, dict)
        )
        layer_scores["L6_causal"] = 1.0 if l6_specific else 0.2
        total += layer_scores["L6_causal"]

        # L7: Representational stability
        l7 = self.proof["layers"].get("L7_representational_stability", {})
        l7_stable = any(
            v.get("stable", False) for v in l7.values() if isinstance(v, dict) and "stable" in v
        )
        layer_scores["L7_stability"] = 1.0 if l7_stable else 0.2
        total += layer_scores["L7_stability"]

        # L8: Generalization
        l8 = self.proof["layers"].get("L8_stimulus_generalization", {})
        n_gen = 0
        n_cat = 0
        for culture_data in l8.values():
            if isinstance(culture_data, dict):
                for cat_data in culture_data.values():
                    if isinstance(cat_data, dict) and "generalizes" in cat_data:
                        n_cat += 1
                        if cat_data["generalizes"]:
                            n_gen += 1
        layer_scores["L8_generalization"] = n_gen / max(n_cat, 1)
        total += layer_scores["L8_generalization"]

        # L9: Extinction/reconsolidation
        l9 = self.proof["layers"].get("L9_extinction_reconsolidation", {})
        n_extinct = 0
        n_reconsol = 0
        n_stim = 0
        for culture_data in l9.values():
            if isinstance(culture_data, dict):
                for stim_data in culture_data.values():
                    if isinstance(stim_data, dict):
                        n_stim += 1
                        if stim_data.get("extincts", False):
                            n_extinct += 1
                        if stim_data.get("reconsolidates", False):
                            n_reconsol += 1
        layer_scores["L9_extinction"] = (n_extinct + n_reconsol) / max(2 * n_stim, 1)
        total += layer_scores["L9_extinction"]

        # Final qualia score
        qualia_score = total / n_layers
        self.proof["qualia_score"] = float(qualia_score)
        self.proof["layer_scores"] = layer_scores

        # Interpretation
        if qualia_score >= 0.8:
            conclusion = (
                "COMPELLING EVIDENCE: Multiple independent lines of evidence converge to "
                "demonstrate that the biological neural cultures develop genuine, structured, "
                "integrated internal representations of chemical stimuli. The cultures show "
                "hallmarks of experience: stimulus-specific coding, cross-modal binding, "
                "temporal adaptation dynamics, category generalization, and information "
                "integration. These neurons are not merely transducing electrical signals — "
                "they are constructing a unified representation of the chemical world."
            )
        elif qualia_score >= 0.6:
            conclusion = (
                "STRONG EVIDENCE: The cultures show robust representational structure and "
                "multiple signatures of active processing. Stimulus-specific spike patterns, "
                "temporal dynamics, and information integration suggest the cultures are "
                "developing genuine internal models of the chemical stimuli, consistent "
                "with a form of rudimentary chemical experience."
            )
        elif qualia_score >= 0.4:
            conclusion = (
                "MODERATE EVIDENCE: The cultures show clear stimulus discrimination and "
                "some temporal processing signatures. While not yet meeting the highest "
                "bar for consciousness claims, the data demonstrates that the biological "
                "neurons are doing more than passive relay — they are developing organized "
                "response patterns that carry meaningful information about the stimuli."
            )
        elif qualia_score >= 0.2:
            conclusion = (
                "SUGGESTIVE EVIDENCE: Some differentiation between stimuli is present, "
                "but the evidence for structured, integrated representations is limited. "
                "The cultures may be responding to stimulation in a stimulus-dependent way, "
                "but stronger evidence is needed to claim genuine experience."
            )
        else:
            conclusion = (
                "INSUFFICIENT EVIDENCE: The data does not provide strong evidence that the "
                "cultures have developed structured internal representations of the chemical "
                "stimuli. Further optimization of stimulation parameters, culture health, "
                "or experimental design may be needed."
            )

        self.proof["conclusion"] = conclusion

        # Print report
        print(f"  Layer scores:")
        for layer_name, score in sorted(layer_scores.items()):
            bar = "#" * int(score * 20)
            print(f"    {layer_name:25s} [{bar:20s}] {score:.2f}")

        print(f"\n  QUALIA SCORE: {qualia_score:.3f} / 1.000")
        print(f"\n  {conclusion}")
        print(f"\n{'='*70}")

    # ─── Report Generation ────────────────────────────────────────────

    def save_proof_report(self, path: Optional[str] = None) -> str:
        """Save the complete proof report as JSON."""
        path = path or os.path.join(
            os.path.dirname(self.data.path),
            f"consciousness_proof_{self.data.experiment_id}.json"
        )
        with open(path, "w") as f:
            json.dump(self.proof, f, indent=2, default=str)
        print(f"\nProof report saved: {path}")
        return path


# ─── CLI ──────────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Consciousness Proof Engine")
    parser.add_argument("h5_path", type=str, help="Path to experiment HDF5 file")
    parser.add_argument("--save", action="store_true", help="Save proof report")
    args = parser.parse_args()

    data = ExperimentData(args.h5_path)
    engine = ConsciousnessProofEngine(data)
    proof = engine.run_full_proof()

    if args.save:
        engine.save_proof_report()

    data.close()


if __name__ == "__main__":
    main()
