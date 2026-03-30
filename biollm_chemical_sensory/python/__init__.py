"""BioLLM Chemical Sensory Experiment — Dual CL1 Wine & Vanilla Consciousness Paradigm.

A complete system for demonstrating that biological neurons in CL1 cultures
develop genuine, structured internal representations of chemical stimuli —
that they experience the smell and taste of wine, vanilla, and other compounds.

Core Modules:
    chemical_sensor_bridge  - Arduino serial reader + CL1 electrode stimulation bridge
    dual_cl1_bridge         - Manages two CL1 cloud connections simultaneously
    culture_fingerprinter   - Standardized stimulus battery for baseline characterization
    chemical_experiment     - Main experiment runner (10 stimuli, interleaved conditions)
    chemical_analysis       - 7-hypothesis statistical battery (Bonferroni corrected)
    chemical_engram         - Engram extraction, comparison, and transfer planning

New Modules:
    warp_connector          - Cloudflare WARP tunnel management for CL1 cloud access
    connection_manager      - Watchdog for serial + cloud connections, auto-reconnect
    consciousness_proof     - 10-layer consciousness evidence framework (qualia score)
    wine_vanilla_analysis   - Specialized analysis for the wine/vanilla paradigm
    engram_transfer         - Execute engram transfers between cultures with verification
    dashboard               - Real-time terminal dashboard for live experiment monitoring
    run_experiment          - Complete CLI runner with all pipeline modes

Dependencies (from existing BioLLM codebase):
    minecraft_ai.cl1.cloud_bridge    - CL1 WebSocket connection via Cortical Cloud
    minecraft_ai.cl1.channel_mapping - 64-channel electrode mapping (8 encoding, 56 readout)
    LLM_Encoder.consciousness        - C-Score, transfer entropy, LZC, Phi metrics

Hardware:
    Arduino Nano (ATmega328P) + 8 chemical sensors (5 gas + 3 liquid)
    Cortical Labs CL1 × 2 (cloud-hosted biological neural cultures)
    Cloudflare WARP tunnel for secure cloud connectivity
"""
