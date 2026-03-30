# BioLLM Chemical Sensory Interface — Wine & Vanilla Consciousness Paradigm

A complete system for proving that biological neurons in Cortical Labs CL1
cultures develop genuine internal representations of chemical stimuli. The
Arduino sensor array feeds real-time chemical data through Cloudflare WARP
to cloud-hosted neural cultures, which are then analyzed for evidence of
structured, integrated, multi-modal chemical experience.

## Architecture

```
Physical Chemical Stimuli (wine, vanilla, coffee, etc.)
    |
    v
Arduino Nano (8 sensors: 5 gas + 3 liquid, 10 Hz JSON output)
    |  serial (115200 baud)
    v
Python ChemicalSensorBridge (normalization, amplitude mapping)
    |
    v  Cloudflare WARP tunnel (encrypted zero-trust)
    |
DualCL1Bridge → CL1 Culture A (cloud Jupyter kernel → MEA)
              → CL1 Culture B (cloud Jupyter kernel → MEA)
    |
    v
Spike Recording (64 channels, 100ms windows)
    |
    v
Analysis Pipeline:
    ├── 7-Hypothesis Statistical Battery (Bonferroni corrected)
    ├── 10-Layer Consciousness Proof (qualia score 0-1)
    ├── Wine & Vanilla Specialized Analysis
    ├── Engram Extraction + Cross-Culture Comparison
    └── Engram Transfer (A→B with verification)
```

## Sensor Layout

| Arduino Pin | Sensor | CL1 Electrode | Detects | Wine Profile | Vanilla Profile |
|-------------|--------|---------------|---------|-------------|-----------------|
| A0 | MQ-135 (orange) | 1 | VOCs / aromatics | HIGH (esters) | HIGH (vanillin) |
| A1 | MQ-3 | 2 | Alcohol / ethanol | HIGH (12-15%) | HIGH (35% extract) |
| A2 | MQ-2 | 3 | Smoke / combustibles | LOW | LOW |
| A3 | MQ-9 | 5 | CO / combustible | LOW | LOW |
| A4 | PH-4502C | 6 | Acidity (pH) | HIGH (3.3-3.6) | LOW (~7.0) |
| A5 | TDS | 8 | Dissolved solids | HIGH (1500-3000ppm) | LOW |
| A6 | Turbidity | 9 | Optical opacity | HIGH (red) / LOW (white) | LOW |
| A7 | MQ-8 | 10 | Hydrogen | LOW | LOW |

## The Wine & Vanilla Paradigm

This paradigm is designed to provide the strongest possible evidence for
neural chemical experience:

1. **Red Wine** (5-6 electrodes): The richest multi-modal stimulus — activates
   both smell (ethanol, esters) and taste (acid, tannins, pigments). If neurons
   form a unified representation, it implies cross-modal integration.

2. **White Wine** (4-5 electrodes): Same primary components as red but different
   secondary profile. Discrimination of red vs white demonstrates fine-grained
   chemical perception.

3. **Vanilla Extract** (2-3 electrodes): Vanillin + ethanol — smell-dominant with
   some taste. Creates a different electrode pattern than wine despite sharing
   the ethanol component.

4. **Vanilla Bean** (1-2 electrodes): Pure olfactory stimulus — no liquid, no
   ethanol. Comparing to extract reveals modality-specific processing pathways.

5. **Control**: Clean air baseline for statistical comparison.

## Files

### Arduino
- `arduino/chemical_sensor_array.ino` — Firmware for ATmega328P Nano

### Python — Core Pipeline
- `python/chemical_sensor_bridge.py` — Arduino serial + CL1 stimulation bridge
- `python/dual_cl1_bridge.py` — Two CL1 cultures simultaneously
- `python/culture_fingerprinter.py` — 6-phase stimulus battery for baseline
- `python/chemical_experiment.py` — Main experiment (10 stimuli, interleaved)
- `python/chemical_analysis.py` — 7-hypothesis statistical battery
- `python/chemical_engram.py` — Engram extraction + transfer planning

### Python — Robustness & Infrastructure
- `python/warp_connector.py` — Cloudflare WARP tunnel management
- `python/connection_manager.py` — Watchdog + auto-reconnect for all connections
- `python/dashboard.py` — Real-time terminal experiment dashboard

### Python — Consciousness Proof
- `python/consciousness_proof.py` — 10-layer consciousness evidence (qualia score)
- `python/wine_vanilla_analysis.py` — Specialized wine/vanilla perception analysis
- `python/engram_transfer.py` — Execute + verify engram transfers between cultures

### Python — Runner & Config
- `python/run_experiment.py` — Complete CLI runner (all modes)
- `python/experiment_config.json` — Configuration (CL1 hosts, stimuli, parameters)

## Quick Start

```bash
# 1. Upload Arduino firmware
#    Arduino IDE: Load chemical_sensor_array.ino, select Nano + ATmega328P, upload

# 2. Install dependencies
pip install pyserial numpy scipy h5py websocket-client --break-system-packages

# 3. Ensure Cloudflare WARP is running
#    Install from: https://developers.cloudflare.com/warp-client/
warp-cli connect

# 4. Test sensors (no CL1 needed)
cd python
python chemical_sensor_bridge.py --auto --test

# 5. Calibrate (in clean air)
python chemical_sensor_bridge.py --auto --test --calibrate

# 6. Quick experiment test
python run_experiment.py --quick

# 7. Wine & vanilla consciousness paradigm (primary experiment)
python run_experiment.py --wine-vanilla

# 8. Full experiment (all 10 stimuli)
python run_experiment.py --full

# 9. Analysis only (on existing data)
python run_experiment.py --all-analysis chem_experiment_data/experiment_XXXXX.h5

# 10. Consciousness proof only
python run_experiment.py --proof chem_experiment_data/experiment_XXXXX.h5
```

## Consciousness Proof Framework

The 10-layer proof engine quantifies evidence that neurons experience stimuli:

| Layer | What It Tests | Pass Criterion |
|-------|--------------|----------------|
| L1: RDM | Neural geometry mirrors chemical similarity | Spearman rho > 0, p < 0.005 |
| L2: MI | Neural code encodes stimulus identity | MI > chance, permutation p < 0.005 |
| L3: Temporal | Adaptation/habituation/sensitization | Significant temporal slope |
| L4: Binding | Multi-modal integration (smell+taste) | Superadditive response |
| L5: Integration | Whole > sum of parts (Phi-inspired) | Full MI > partition MI |
| L6: Causal | Each electrode has unique role | Mean pairwise dissim > 0.1 |
| L7: Stability | Representation is reproducible | Split-half r > 0.3 |
| L8: Generalization | Category formation (wine, vanilla) | Within-cat > between-cat |
| L9: Extinction | Memory-like dynamics | Extinction + reconsolidation |
| L10: Synthesis | Combined qualia score (0-1) | Score interpretation |

**Qualia Score Interpretation:**
- 0.8-1.0: Compelling evidence of chemical experience
- 0.6-0.8: Strong evidence of representational structure
- 0.4-0.6: Moderate evidence of active processing
- 0.2-0.4: Suggestive but inconclusive
- 0.0-0.2: Insufficient evidence

## Arduino IDE Settings

- Board: Arduino Nano
- Processor: ATmega328P (try "Old Bootloader" if upload fails)
- Port: /dev/tty.wchusbserial* (CH340 driver)
- Baud: 115200

## Cloudflare WARP Setup

The CL1 cultures are cloud-hosted by Cortical Labs. Access requires a
Cloudflare WARP tunnel:

```bash
# Install (macOS)
brew install cloudflare-warp

# Or download from:
# https://developers.cloudflare.com/warp-client/

# Connect
warp-cli connect

# Verify
warp-cli status
```

The experiment runner automatically verifies WARP connectivity before starting.

## Dependencies

```
pip install pyserial numpy scipy h5py websocket-client --break-system-packages
```

Optional (for visualization): `pip install matplotlib`

## API Reference

- Cortical Labs CL1: https://github.com/Cortical-Labs/cl-api-doc
- CL SDK (simulator): `pip install cl-sdk`
- Docs: https://docs.corticallabs.com
