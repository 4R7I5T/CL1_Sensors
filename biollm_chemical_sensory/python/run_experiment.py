#!/usr/bin/env python3
"""BioLLM Chemical Sensory — Complete Experiment Runner.

Orchestrates the full pipeline for the dual-CL1 chemical sensory experiment,
from Cloudflare WARP connectivity through Arduino sensor reading, neural
stimulation, consciousness analysis, and engram transfer.

Pipeline:
    1. WARP pre-flight check (verify tunnel to Cortical Cloud)
    2. Connect to both CL1 cultures via cloud bridge
    3. Start connection watchdog (auto-reconnect)
    4. Auto-detect Arduino sensor array
    5. Fingerprint each culture (baseline characterization)
    6. Run stimulus battery (interleaved, 3 conditions per stim)
    7. Statistical analysis (7 hypothesis tests)
    8. Consciousness proof (10-layer evidence framework)
    9. Wine & vanilla specialized analysis
   10. Engram extraction and comparison
   11. Engram transfer (A→B, if enabled)
   12. Generate comprehensive reports

Modes:
    --full              Full experiment with all stimuli (10 stimuli, 3 reps)
    --wine-vanilla      Wine & vanilla paradigm only (5 stimuli, 3 reps)
    --quick             Quick test (2 stimuli, 1 rep, 60s sessions)
    --analyze <h5>      Statistical analysis only
    --proof <h5>        Consciousness proof only
    --wine-analysis <h5> Wine/vanilla analysis only
    --engrams <h5>      Engram extraction only
    --transfer <h5>     Engram transfer execution

Usage:
    python run_experiment.py --wine-vanilla
    python run_experiment.py --full --config experiment_config.json
    python run_experiment.py --analyze chem_experiment_data/experiment_XXXXX.h5
    python run_experiment.py --proof chem_experiment_data/experiment_XXXXX.h5
"""

import argparse
import json
import logging
import os
import signal
import sys
import time

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("Runner")


def load_config(config_path: str) -> dict:
    """Load experiment configuration from JSON file."""
    with open(config_path) as f:
        return json.load(f)


def run_warp_preflight(config: dict) -> bool:
    """Run Cloudflare WARP pre-flight checks."""
    if not config.get("warp_enabled", True):
        log.info("WARP checks disabled in config")
        return True

    from warp_connector import WarpConnector

    cl1_hosts = [
        config.get("culture_a_host", ""),
        config.get("culture_b_host", ""),
    ]
    cl1_hosts = [h for h in cl1_hosts if h and "REPLACE" not in h]

    warp = WarpConnector(cl1_hosts=cl1_hosts)

    if config.get("warp_preflight", True):
        checks = warp.preflight_check()
        if not checks["overall_pass"]:
            log.error("WARP pre-flight failed. Fix connectivity before running experiment.")
            log.error("Continuing anyway (experiment may work with direct network access)...")
    else:
        warp.ensure_connected()

    return True


def setup_connections(config: dict, quick: bool = False):
    """Setup all connections: WARP, CL1 cultures, Arduino."""
    from dual_cl1_bridge import DualCL1Bridge, CultureConfig
    from chemical_experiment import STIMULUS_BATTERY

    # Quick mode overrides
    if quick:
        config["stimuli"] = ["control", "coffee"]
        config["reps"] = 1
        config["session_duration_s"] = 60
        log.info("QUICK MODE: 2 stimuli, 1 rep, 60s sessions")

    # Override session durations
    for stim in STIMULUS_BATTERY.values():
        stim["duration_s"] = config.get("session_duration_s", 300)

    # CL1 cultures
    culture_a = CultureConfig(
        culture_id=config["culture_a_id"],
        host=config["culture_a_host"],
        label="Primary",
    )
    culture_b_host = config.get("culture_b_host", "")
    if not culture_b_host or "REPLACE" in culture_b_host:
        culture_b_host = config["culture_a_host"]  # Fallback to single-culture
        log.warning("Culture B host not configured — running single-culture mode")

    culture_b = CultureConfig(
        culture_id=config.get("culture_b_id", "CL1-XXXX"),
        host=culture_b_host,
        label="Secondary",
    )

    dual = DualCL1Bridge(
        culture_a, culture_b,
        max_amplitude_ua=config.get("max_amplitude_ua", 3.0),
        stim_freq_hz=config.get("stim_frequency_hz", 20.0),
        read_duration_ms=config.get("read_duration_ms", 100.0),
    )

    # Connect
    log.info("Connecting to CL1 cultures...")
    success_a, success_b = dual.connect()
    if not success_a:
        log.error("Cannot connect to Culture A — aborting")
        return None, None, None
    if not success_b:
        log.warning("Culture B not available — running single-culture mode")

    # Arduino
    serial_bridge = None
    try:
        from chemical_sensor_bridge import ChemicalSensorBridge, find_arduino_port

        port = config.get("serial_port")
        if port is None and config.get("auto_detect_arduino", True):
            port = find_arduino_port()

        if port:
            serial_bridge = ChemicalSensorBridge(
                port=port,
                max_amplitude_ua=config.get("max_amplitude_ua", 3.0),
            )
            if not serial_bridge.connect_serial():
                log.warning("Arduino connection failed — using synthetic data")
                serial_bridge = None
        else:
            log.warning("No Arduino detected — using synthetic sensor data")
    except ImportError:
        log.warning("chemical_sensor_bridge not available — using synthetic data")

    # Connection manager
    conn_mgr = None
    if config.get("connection_watchdog", True):
        try:
            from connection_manager import ConnectionManager
            from warp_connector import WarpConnector

            cl1_hosts = [config.get("culture_a_host", "")]
            warp = WarpConnector(cl1_hosts=cl1_hosts) if config.get("warp_enabled", True) else None

            conn_mgr = ConnectionManager(
                config=config,
                serial_bridge=serial_bridge,
                dual_bridge=dual,
                warp_connector=warp,
            )
            conn_mgr.start()
        except Exception as e:
            log.warning(f"Connection manager setup failed: {e}")

    return dual, serial_bridge, conn_mgr


def run_full_experiment(config_path: str, quick: bool = False, wine_vanilla_only: bool = False):
    """Run the complete experiment pipeline."""
    config = load_config(config_path)

    # Wine/vanilla focus mode
    if wine_vanilla_only:
        config["stimuli"] = config.get("wine_vanilla_focused_stimuli", [
            "control", "red_wine", "white_wine", "vanilla_extract", "vanilla_bean"
        ])
        log.info(f"WINE & VANILLA MODE: {config['stimuli']}")

    # WARP pre-flight
    run_warp_preflight(config)

    # Setup connections
    dual, serial_bridge, conn_mgr = setup_connections(config, quick)
    if dual is None:
        return

    # Dashboard
    dashboard = None
    if config.get("dashboard_enabled", True):
        try:
            from dashboard import ExperimentDashboard
            dashboard = ExperimentDashboard(
                refresh_hz=config.get("dashboard_refresh_hz", 2.0),
            )
            dashboard.start()
        except Exception as e:
            log.warning(f"Dashboard setup failed: {e}")

    # Import experiment modules
    from chemical_experiment import ChemicalExperiment, STIMULUS_BATTERY

    experiment = ChemicalExperiment(
        dual_bridge=dual,
        serial_bridge=serial_bridge,
        stimuli=config.get("stimuli"),
        reps=config.get("reps", 3),
        log_dir="chem_experiment_data",
    )

    # Handle Ctrl+C
    def sigint(sig, frame):
        log.info("Stopping experiment...")
        experiment.stop()
    signal.signal(signal.SIGINT, sigint)

    try:
        experiment.run()
    finally:
        if dashboard:
            dashboard.stop()
            dashboard.print_summary()
        if conn_mgr:
            conn_mgr.save_metrics("chem_experiment_data/connection_metrics.json")
            conn_mgr.stop()
        dual.disconnect()
        if serial_bridge:
            serial_bridge.disconnect()

    # Auto-run analysis pipeline on collected data
    data_dir = "chem_experiment_data"
    h5_files = sorted([f for f in os.listdir(data_dir)
                       if f.startswith("experiment_") and f.endswith(".h5")])
    if h5_files:
        h5_path = os.path.join(data_dir, h5_files[-1])
        log.info(f"\nRunning analysis pipeline on: {h5_path}")

        run_analysis(h5_path)

        if config.get("consciousness_proof_enabled", True):
            run_consciousness_proof(h5_path)

        if wine_vanilla_only or any(s in config.get("stimuli", [])
                                     for s in ["red_wine", "white_wine", "vanilla_extract"]):
            run_wine_vanilla_analysis(h5_path)

        run_engram_extraction(h5_path)

        if config.get("engram_transfer_enabled", False):
            run_engram_transfer(h5_path, dual)


def run_analysis(h5_path: str):
    """Run the 7-hypothesis statistical analysis."""
    from chemical_analysis import ExperimentData, ChemicalAnalysis

    log.info(f"\nStatistical Analysis: {h5_path}")
    data = ExperimentData(h5_path)
    analysis = ChemicalAnalysis(data)
    report = analysis.run_all()
    analysis.save_report()
    data.close()


def run_consciousness_proof(h5_path: str):
    """Run the 10-layer consciousness proof engine."""
    from chemical_analysis import ExperimentData
    from consciousness_proof import ConsciousnessProofEngine

    log.info(f"\nConsciousness Proof: {h5_path}")
    data = ExperimentData(h5_path)
    engine = ConsciousnessProofEngine(data)
    proof = engine.run_full_proof()
    engine.save_proof_report()
    data.close()


def run_wine_vanilla_analysis(h5_path: str):
    """Run specialized wine & vanilla analysis."""
    from chemical_analysis import ExperimentData
    from wine_vanilla_analysis import WineVanillaAnalysis

    log.info(f"\nWine & Vanilla Analysis: {h5_path}")
    data = ExperimentData(h5_path)
    analysis = WineVanillaAnalysis(data)
    report = analysis.run_all()
    analysis.save_report()
    data.close()


def run_engram_extraction(h5_path: str):
    """Extract and compare chemical engrams."""
    from chemical_analysis import ExperimentData
    from chemical_engram import ChemicalEngramExtractor

    log.info(f"\nEngram Extraction: {h5_path}")
    data = ExperimentData(h5_path)
    extractor = ChemicalEngramExtractor(data)
    engrams = extractor.extract_all()
    comparison = extractor.compare_cultures()

    for stim in data.stimuli:
        extractor.compute_transfer_plan("A", "B", stim)

    extractor.save_engrams()
    data.close()


def run_engram_transfer(h5_path: str, dual_bridge=None):
    """Execute engram transfers between cultures."""
    if dual_bridge is None:
        log.warning("Engram transfer requires live CL1 connections — skipping")
        return

    from chemical_analysis import ExperimentData
    from chemical_engram import ChemicalEngramExtractor
    from engram_transfer import EngramTransferEngine

    log.info(f"\nEngram Transfer: {h5_path}")
    data = ExperimentData(h5_path)
    extractor = ChemicalEngramExtractor(data)
    extractor.extract_all()

    engine = EngramTransferEngine(dual_bridge, extractor)

    # Transfer wine and vanilla engrams from A to B
    transfer_stimuli = [s for s in ["red_wine", "vanilla_extract"]
                        if s in data.stimuli]
    results = engine.execute_batch_transfer(
        "A", "B",
        stimuli=transfer_stimuli,
        n_cycles=100,
        duration_s=60.0,
        similarity_threshold=0.5,
        adaptive=True,
    )

    # Verify transfers
    for stim, result in results.items():
        verification = engine.verify_transfer(result)
        log.info(f"Transfer verification [{stim}]: {verification}")

    # Save
    import os
    save_path = os.path.join(os.path.dirname(h5_path), "engram_transfers.h5")
    engine.save_results(results, save_path)

    data.close()


# ─── CLI ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="BioLLM Chemical Sensory Experiment — Wine & Vanilla Consciousness Paradigm",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Experiment Modes:
  --full              All 10 stimuli, 3 reps, 300s sessions
  --wine-vanilla      Wine & vanilla paradigm (5 stimuli, 3 reps)
  --quick             Quick test (2 stimuli, 1 rep, 60s)

Analysis Modes:
  --analyze <h5>      7-hypothesis statistical battery
  --proof <h5>        10-layer consciousness proof
  --wine-analysis <h5> Wine/vanilla specialized analysis
  --engrams <h5>      Engram extraction + comparison
  --transfer <h5>     Engram transfer (requires live CL1)
  --all-analysis <h5> Run ALL analysis pipelines

Examples:
  python run_experiment.py --wine-vanilla
  python run_experiment.py --quick --config experiment_config.json
  python run_experiment.py --proof chem_experiment_data/experiment_XXXXX.h5
  python run_experiment.py --all-analysis chem_experiment_data/experiment_XXXXX.h5
        """,
    )
    parser.add_argument("--full", action="store_true", help="Full experiment (all stimuli)")
    parser.add_argument("--wine-vanilla", action="store_true", help="Wine & vanilla paradigm")
    parser.add_argument("--quick", action="store_true", help="Quick test (2 stimuli, 1 rep, 60s)")
    parser.add_argument("--config", type=str, default="experiment_config.json", help="Config file")
    parser.add_argument("--analyze", type=str, help="Run 7-hypothesis analysis on HDF5")
    parser.add_argument("--proof", type=str, help="Run consciousness proof on HDF5")
    parser.add_argument("--wine-analysis", type=str, help="Run wine/vanilla analysis on HDF5")
    parser.add_argument("--engrams", type=str, help="Extract engrams from HDF5")
    parser.add_argument("--transfer", type=str, help="Run engram transfer on HDF5")
    parser.add_argument("--all-analysis", type=str, help="Run ALL analysis pipelines on HDF5")
    parser.add_argument("--dashboard", type=str, help="Replay dashboard from HDF5")
    args = parser.parse_args()

    if args.all_analysis:
        run_analysis(args.all_analysis)
        run_consciousness_proof(args.all_analysis)
        run_wine_vanilla_analysis(args.all_analysis)
        run_engram_extraction(args.all_analysis)
    elif args.analyze:
        run_analysis(args.analyze)
    elif args.proof:
        run_consciousness_proof(args.proof)
    elif args.wine_analysis:
        run_wine_vanilla_analysis(args.wine_analysis)
    elif args.engrams:
        run_engram_extraction(args.engrams)
    elif args.transfer:
        run_engram_transfer(args.transfer)
    elif args.dashboard:
        from dashboard import main as dashboard_main
        sys.argv = [sys.argv[0], "--replay", args.dashboard]
        dashboard_main()
    elif args.full or args.quick or args.wine_vanilla:
        run_full_experiment(
            args.config,
            quick=args.quick,
            wine_vanilla_only=args.wine_vanilla,
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
