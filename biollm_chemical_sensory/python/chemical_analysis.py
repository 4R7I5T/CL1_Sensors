#!/usr/bin/env python3
"""Chemical Experiment Analysis — Statistical tests for dual-CL1 chemical sensory data.

Loads HDF5 experiment data and runs the full hypothesis battery:
    H1: Stimulus-specific spike patterns (bio_stim > no_stim) — Kruskal-Wallis
    H2: Within-stimulus reproducibility (Pearson r within > between)
    H3: Cross-culture divergence (A vs B representations differ)
    H4: Spatial selectivity (bio > shuffled control)
    H5: C-Score increase during stimulation
    H6: Transfer entropy (stim → spikes) bio > shuffled
    H7: Fingerprint predicts response profile

Effect sizes: Cohen's d, rank-biserial r
Multiple comparisons: Bonferroni correction (7 tests, α = 0.05/7 ≈ 0.0071)

Usage:
    python chemical_analysis.py chem_experiment_data/experiment_XXXXX.h5
    python chemical_analysis.py chem_experiment_data/experiment_XXXXX.h5 --report
"""

import argparse
import json
import os
import sys
import numpy as np
import h5py
from typing import Dict, List, Optional, Tuple
from scipy import stats
from collections import defaultdict

N_HYPOTHESES = 7
ALPHA = 0.05
CORRECTED_ALPHA = ALPHA / N_HYPOTHESES


# ─── Effect Size Calculations ─────────────────────────────────────────────

def cohens_d(group1: np.ndarray, group2: np.ndarray) -> float:
    n1, n2 = len(group1), len(group2)
    if n1 < 2 or n2 < 2:
        return 0.0
    var1 = np.var(group1, ddof=1)
    var2 = np.var(group2, ddof=1)
    pooled = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    if pooled < 1e-10:
        return 0.0
    return float((np.mean(group1) - np.mean(group2)) / pooled)


def rank_biserial(U: float, n1: int, n2: int) -> float:
    return 1 - 2 * U / (n1 * n2) if n1 * n2 > 0 else 0.0


def bootstrap_ci(data: np.ndarray, n_boot: int = 1000, ci: float = 0.95) -> Tuple[float, float]:
    rng = np.random.default_rng(42)
    means = np.array([np.mean(rng.choice(data, size=len(data), replace=True)) for _ in range(n_boot)])
    lo = np.percentile(means, (1 - ci) / 2 * 100)
    hi = np.percentile(means, (1 + ci) / 2 * 100)
    return float(lo), float(hi)


def mann_whitney_one_tailed(x: np.ndarray, y: np.ndarray) -> Dict:
    """One-tailed Mann-Whitney U (H_a: x > y)."""
    x = np.array(x, dtype=float)
    y = np.array(y, dtype=float)
    x = x[~np.isnan(x)]
    y = y[~np.isnan(y)]
    if len(x) < 3 or len(y) < 3:
        return {"U": 0, "p": 1.0, "r_rb": 0.0, "d": 0.0, "n1": len(x), "n2": len(y)}
    U, p_two = stats.mannwhitneyu(x, y, alternative="greater")
    return {
        "U": float(U), "p": float(p_two),
        "r_rb": rank_biserial(U, len(x), len(y)),
        "d": cohens_d(x, y),
        "n1": len(x), "n2": len(y),
        "mean_x": float(np.mean(x)), "mean_y": float(np.mean(y)),
    }


# ─── Data Loader ──────────────────────────────────────────────────────────

class ExperimentData:
    """Loads and indexes HDF5 experiment data."""

    def __init__(self, h5_path: str):
        self.path = h5_path
        self.f = h5py.File(h5_path, "r")
        self.experiment_id = self.f.attrs.get("experiment_id", "unknown")
        self.stimuli = json.loads(self.f.attrs.get("stimuli", "[]"))
        self.reps = int(self.f.attrs.get("reps", 1))

        # Index all sessions
        self.sessions = []
        self._index_sessions()

    def _index_sessions(self):
        """Walk the HDF5 tree and catalog all sessions."""
        for stim_name in self.f.keys():
            stim_grp = self.f[stim_name]
            for rep_key in stim_grp.keys():
                rep_grp = stim_grp[rep_key]
                rep_num = int(rep_key.replace("rep", ""))
                for cond in rep_grp.keys():
                    cond_grp = rep_grp[cond]
                    for culture in cond_grp.keys():
                        self.sessions.append({
                            "stimulus": stim_name,
                            "rep": rep_num,
                            "condition": cond,
                            "culture": culture,
                            "h5_key": f"{stim_name}/{rep_key}/{cond}/{culture}",
                        })

    def get_spikes(self, stim: str, condition: str, culture: str) -> List[np.ndarray]:
        """Get spike matrices for all reps of a (stimulus, condition, culture)."""
        matrices = []
        for s in self.sessions:
            if s["stimulus"] == stim and s["condition"] == condition and s["culture"] == culture:
                grp = self.f[s["h5_key"]]
                if "spikes" in grp:
                    matrices.append(np.array(grp["spikes"]))
        return matrices

    def get_spike_vectors(self, stim: str, condition: str, culture: str) -> List[np.ndarray]:
        """Get per-session mean spike vectors (64-dim, averaged over cycles)."""
        vectors = []
        for mat in self.get_spikes(stim, condition, culture):
            if mat.shape[0] > 0:
                vectors.append(mat.mean(axis=0))
        return vectors

    def get_cscore(self, stim: str, condition: str, culture: str) -> List[np.ndarray]:
        """Get C-Score time series for all reps."""
        series = []
        for s in self.sessions:
            if s["stimulus"] == stim and s["condition"] == condition and s["culture"] == culture:
                grp = self.f[s["h5_key"]]
                if "cscore" in grp:
                    series.append(np.array(grp["cscore"]))
        return series

    def get_sensors(self, stim: str, condition: str, culture: str) -> List[np.ndarray]:
        """Get sensor reading matrices."""
        matrices = []
        for s in self.sessions:
            if s["stimulus"] == stim and s["condition"] == condition and s["culture"] == culture:
                grp = self.f[s["h5_key"]]
                if "sensors" in grp:
                    matrices.append(np.array(grp["sensors"]))
        return matrices

    def close(self):
        self.f.close()


# ─── Hypothesis Tests ─────────────────────────────────────────────────────

class ChemicalAnalysis:
    """Full hypothesis battery for dual-CL1 chemical experiment."""

    def __init__(self, data: ExperimentData):
        self.data = data
        self.report = {
            "experiment_id": data.experiment_id,
            "n_hypotheses": N_HYPOTHESES,
            "alpha": ALPHA,
            "corrected_alpha": CORRECTED_ALPHA,
            "hypothesis_tests": {},
            "summary": {},
        }

    def run_all(self) -> Dict:
        """Execute all hypothesis tests."""
        print(f"\n{'═'*70}")
        print(f"  CHEMICAL SENSORY EXPERIMENT — STATISTICAL ANALYSIS")
        print(f"  Experiment: {self.data.experiment_id}")
        print(f"  Bonferroni α = {CORRECTED_ALPHA:.4f} ({N_HYPOTHESES} tests)")
        print(f"{'═'*70}\n")

        self._test_h1_stimulus_specificity()
        self._test_h2_reproducibility()
        self._test_h3_cross_culture()
        self._test_h4_spatial_selectivity()
        self._test_h5_cscore_increase()
        self._test_h6_transfer_entropy()
        self._test_h7_fingerprint_prediction()

        self._summarize()
        return self.report

    def _test_h1_stimulus_specificity(self):
        """H1: Bio_stim spike patterns differ by stimulus (Kruskal-Wallis)."""
        print("H1: Stimulus-specific spike patterns...")
        results = {}

        for culture in ["A", "B"]:
            groups = []
            labels = []
            for stim in self.data.stimuli:
                vectors = self.data.get_spike_vectors(stim, "bio_stim", culture)
                for v in vectors:
                    total = v.sum()
                    groups.append(total)
                    labels.append(stim)

            if len(set(labels)) >= 2 and len(groups) >= 6:
                # Group by stimulus
                stim_groups = defaultdict(list)
                for g, l in zip(groups, labels):
                    stim_groups[l].append(g)

                group_arrays = [np.array(v) for v in stim_groups.values() if len(v) >= 2]
                if len(group_arrays) >= 2:
                    H, p = stats.kruskal(*group_arrays)
                    # Effect size: eta-squared from H statistic
                    N = sum(len(g) for g in group_arrays)
                    k = len(group_arrays)
                    eta_sq = (H - k + 1) / (N - k) if N > k else 0.0

                    results[culture] = {
                        "H_statistic": float(H), "p": float(p),
                        "eta_squared": float(eta_sq),
                        "n_stimuli": len(group_arrays),
                        "significant": p < CORRECTED_ALPHA,
                    }
                    sig = "✓" if p < CORRECTED_ALPHA else "✗"
                    print(f"  Culture {culture}: H={H:.2f}, p={p:.4f}, η²={eta_sq:.3f} [{sig}]")

        self.report["hypothesis_tests"]["H1_stimulus_specificity"] = results

    def _test_h2_reproducibility(self):
        """H2: Within-stimulus spike pattern correlation > between-stimulus."""
        print("H2: Within-stimulus reproducibility...")
        results = {}

        for culture in ["A", "B"]:
            within_corrs = []
            between_corrs = []

            for stim in self.data.stimuli:
                vectors = self.data.get_spike_vectors(stim, "bio_stim", culture)
                if len(vectors) < 2:
                    continue

                # Within-stimulus: correlate all pairs of reps
                for i in range(len(vectors)):
                    for j in range(i + 1, len(vectors)):
                        if np.std(vectors[i]) > 0 and np.std(vectors[j]) > 0:
                            r = np.corrcoef(vectors[i], vectors[j])[0, 1]
                            within_corrs.append(r)

                # Between-stimulus: correlate with other stimuli
                for other_stim in self.data.stimuli:
                    if other_stim == stim:
                        continue
                    other_vectors = self.data.get_spike_vectors(other_stim, "bio_stim", culture)
                    for v1 in vectors:
                        for v2 in other_vectors:
                            if np.std(v1) > 0 and np.std(v2) > 0:
                                r = np.corrcoef(v1, v2)[0, 1]
                                between_corrs.append(r)

            if within_corrs and between_corrs:
                test = mann_whitney_one_tailed(np.array(within_corrs), np.array(between_corrs))
                test["mean_within"] = float(np.mean(within_corrs))
                test["mean_between"] = float(np.mean(between_corrs))
                test["significant"] = test["p"] < CORRECTED_ALPHA
                results[culture] = test

                sig = "✓" if test["p"] < CORRECTED_ALPHA else "✗"
                print(f"  Culture {culture}: within r={np.mean(within_corrs):.3f}, "
                      f"between r={np.mean(between_corrs):.3f}, p={test['p']:.4f} [{sig}]")

        self.report["hypothesis_tests"]["H2_reproducibility"] = results

    def _test_h3_cross_culture(self):
        """H3: Culture A and B develop different representations."""
        print("H3: Cross-culture divergence...")

        within_corrs = []  # A-rep1 vs A-rep2 or B-rep1 vs B-rep2
        cross_corrs = []   # A-repX vs B-repY

        for stim in self.data.stimuli:
            vecs_a = self.data.get_spike_vectors(stim, "bio_stim", "A")
            vecs_b = self.data.get_spike_vectors(stim, "bio_stim", "B")

            # Within-culture
            for vecs in [vecs_a, vecs_b]:
                for i in range(len(vecs)):
                    for j in range(i + 1, len(vecs)):
                        if np.std(vecs[i]) > 0 and np.std(vecs[j]) > 0:
                            within_corrs.append(np.corrcoef(vecs[i], vecs[j])[0, 1])

            # Cross-culture
            for va in vecs_a:
                for vb in vecs_b:
                    if np.std(va) > 0 and np.std(vb) > 0:
                        cross_corrs.append(np.corrcoef(va, vb)[0, 1])

        result = {}
        if within_corrs and cross_corrs:
            test = mann_whitney_one_tailed(np.array(within_corrs), np.array(cross_corrs))
            test["mean_within"] = float(np.mean(within_corrs))
            test["mean_cross"] = float(np.mean(cross_corrs))
            test["significant"] = test["p"] < CORRECTED_ALPHA
            result = test

            sig = "✓" if test["p"] < CORRECTED_ALPHA else "✗"
            print(f"  Within-culture r={np.mean(within_corrs):.3f}, "
                  f"cross-culture r={np.mean(cross_corrs):.3f}, p={test['p']:.4f} [{sig}]")

        self.report["hypothesis_tests"]["H3_cross_culture"] = result

    def _test_h4_spatial_selectivity(self):
        """H4: Bio spike patterns have higher spatial selectivity than shuffled."""
        print("H4: Spatial selectivity (bio > shuffled)...")
        results = {}

        for culture in ["A", "B"]:
            bio_entropies = []
            shuffled_entropies = []

            for stim in self.data.stimuli:
                for vectors, target in [
                    (self.data.get_spike_vectors(stim, "bio_stim", culture), bio_entropies),
                    (self.data.get_spike_vectors(stim, "shuffled_stim", culture), shuffled_entropies),
                ]:
                    for v in vectors:
                        v_pos = v[v > 0]
                        if len(v_pos) > 0:
                            probs = v_pos / v_pos.sum()
                            entropy = -np.sum(probs * np.log2(probs + 1e-10))
                            target.append(entropy)

            if bio_entropies and shuffled_entropies:
                # Lower entropy = more selective (bio should be LOWER)
                # So test shuffled > bio
                test = mann_whitney_one_tailed(np.array(shuffled_entropies), np.array(bio_entropies))
                test["mean_bio_entropy"] = float(np.mean(bio_entropies))
                test["mean_shuffled_entropy"] = float(np.mean(shuffled_entropies))
                test["significant"] = test["p"] < CORRECTED_ALPHA
                results[culture] = test

                sig = "✓" if test["p"] < CORRECTED_ALPHA else "✗"
                print(f"  Culture {culture}: bio H={np.mean(bio_entropies):.3f}, "
                      f"shuffled H={np.mean(shuffled_entropies):.3f}, p={test['p']:.4f} [{sig}]")

        self.report["hypothesis_tests"]["H4_spatial_selectivity"] = results

    def _test_h5_cscore_increase(self):
        """H5: C-Score increases during sustained stimulation."""
        print("H5: C-Score temporal increase...")
        results = {}

        for culture in ["A", "B"]:
            early_cs = []
            late_cs = []

            for stim in self.data.stimuli:
                if stim == "control":
                    continue
                series_list = self.data.get_cscore(stim, "bio_stim", culture)
                for cs_series in series_list:
                    if len(cs_series) >= 4:
                        mid = len(cs_series) // 2
                        early_cs.extend(cs_series[:mid])
                        late_cs.extend(cs_series[mid:])

            if early_cs and late_cs:
                test = mann_whitney_one_tailed(np.array(late_cs), np.array(early_cs))
                test["mean_early"] = float(np.mean(early_cs))
                test["mean_late"] = float(np.mean(late_cs))
                test["significant"] = test["p"] < CORRECTED_ALPHA
                results[culture] = test

                sig = "✓" if test["p"] < CORRECTED_ALPHA else "✗"
                print(f"  Culture {culture}: early cs={np.mean(early_cs):.4f}, "
                      f"late cs={np.mean(late_cs):.4f}, p={test['p']:.4f} [{sig}]")

        self.report["hypothesis_tests"]["H5_cscore_increase"] = results

    def _test_h6_transfer_entropy(self):
        """H6: Transfer entropy (stim → spikes) is higher for bio than shuffled."""
        print("H6: Transfer entropy (stim→spikes)...")
        results = {}

        for culture in ["A", "B"]:
            bio_te = []
            shuffled_te = []

            for stim in self.data.stimuli:
                if stim == "control":
                    continue

                for condition, target in [("bio_stim", bio_te), ("shuffled_stim", shuffled_te)]:
                    sensor_mats = self.data.get_sensors(stim, condition, culture)
                    spike_mats = self.data.get_spikes(stim, condition, culture)

                    for sens, spk in zip(sensor_mats, spike_mats):
                        if sens.shape[0] > 10 and spk.shape[0] > 10:
                            # TE from primary sensor channel to total spikes
                            stim_signal = sens[:, 0]  # MQ-135 as primary
                            spike_signal = spk.sum(axis=1).astype(float)
                            n = min(len(stim_signal), len(spike_signal))
                            if n > 10:
                                from LLM_Encoder.consciousness import transfer_entropy as te_func
                                te = te_func(stim_signal[:n], spike_signal[:n], lag=1, bins=8)
                                target.append(te)

            if bio_te and shuffled_te:
                test = mann_whitney_one_tailed(np.array(bio_te), np.array(shuffled_te))
                test["mean_bio_te"] = float(np.mean(bio_te))
                test["mean_shuffled_te"] = float(np.mean(shuffled_te))
                test["significant"] = test["p"] < CORRECTED_ALPHA
                results[culture] = test

                sig = "✓" if test["p"] < CORRECTED_ALPHA else "✗"
                print(f"  Culture {culture}: bio TE={np.mean(bio_te):.4f}, "
                      f"shuffled TE={np.mean(shuffled_te):.4f}, p={test['p']:.4f} [{sig}]")

        self.report["hypothesis_tests"]["H6_transfer_entropy"] = results

    def _test_h7_fingerprint_prediction(self):
        """H7: Culture fingerprint predicts chemical response profile.

        Correlates the fingerprint's single-electrode response vectors with
        the actual chemical response vectors.
        """
        print("H7: Fingerprint predicts response...")
        results = {}

        for culture in ["A", "B"]:
            fp_json = self.data.f.attrs.get(f"fingerprint_{culture}", "{}")
            fp = json.loads(fp_json)

            if not fp or "spontaneous_rate" not in fp:
                print(f"  Culture {culture}: No fingerprint data")
                continue

            # Use active channels from fingerprint to predict which channels
            # will be most responsive during chemical stimulation
            active_channels = set(fp.get("active_channels", []))

            corrs = []
            for stim in self.data.stimuli:
                vectors = self.data.get_spike_vectors(stim, "bio_stim", culture)
                for v in vectors:
                    # Binary: was channel in fingerprint's active set?
                    predicted = np.array([1.0 if ch in active_channels else 0.0 for ch in range(64)])
                    if np.std(v) > 0 and np.std(predicted) > 0:
                        r = np.corrcoef(predicted, v)[0, 1]
                        corrs.append(r)

            if corrs:
                mean_r = float(np.mean(corrs))
                # One-sample t-test: is mean correlation > 0?
                t_stat, p_val = stats.ttest_1samp(corrs, 0.0)
                p_one = p_val / 2 if t_stat > 0 else 1.0

                result = {
                    "mean_correlation": mean_r,
                    "t_statistic": float(t_stat),
                    "p": float(p_one),
                    "n": len(corrs),
                    "significant": p_one < CORRECTED_ALPHA,
                }
                results[culture] = result

                sig = "✓" if p_one < CORRECTED_ALPHA else "✗"
                print(f"  Culture {culture}: fingerprint-response r={mean_r:.3f}, p={p_one:.4f} [{sig}]")

        self.report["hypothesis_tests"]["H7_fingerprint_prediction"] = results

    def _summarize(self):
        """Generate final summary."""
        n_sig = 0
        total = 0

        print(f"\n{'═'*70}")
        print(f"  SUMMARY")
        print(f"{'═'*70}")

        for h_name, h_data in self.report["hypothesis_tests"].items():
            if isinstance(h_data, dict) and "significant" in h_data:
                total += 1
                if h_data["significant"]:
                    n_sig += 1
            elif isinstance(h_data, dict):
                for culture, culture_data in h_data.items():
                    if isinstance(culture_data, dict) and "significant" in culture_data:
                        total += 1
                        if culture_data["significant"]:
                            n_sig += 1

        print(f"  {n_sig}/{total} tests significant at Bonferroni-corrected α={CORRECTED_ALPHA:.4f}")
        self.report["summary"]["n_significant"] = n_sig
        self.report["summary"]["n_total"] = total
        self.report["summary"]["bonferroni_alpha"] = CORRECTED_ALPHA

    def save_report(self, path: Optional[str] = None) -> str:
        """Save analysis report as JSON."""
        path = path or os.path.join(os.path.dirname(self.data.path), "analysis_report.json")
        with open(path, "w") as f:
            json.dump(self.report, f, indent=2, default=str)
        print(f"\nReport saved: {path}")
        return path


# ─── CLI ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Chemical Experiment Analysis")
    parser.add_argument("h5_path", type=str, help="Path to experiment HDF5 file")
    parser.add_argument("--report", action="store_true", help="Save JSON report")
    args = parser.parse_args()

    data = ExperimentData(args.h5_path)
    analysis = ChemicalAnalysis(data)
    report = analysis.run_all()

    if args.report:
        analysis.save_report()

    data.close()


if __name__ == "__main__":
    main()
