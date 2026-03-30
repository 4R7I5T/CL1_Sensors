# CL1_Sensors

**Real-time chemical sensing to biological neural stimulation via Cortical Labs CL1**

This system connects physical gas sensors (MQ-3 alcohol, MQ-135 VOCs) through an Arduino Nano to a cloud-hosted biological neural culture (Cortical Labs CL1) via Cloudflare WARP. When the sensors detect a rising chemical signal — such as alcohol vapor from wine or vanillin from vanilla — the system stimulates living neurons proportionally: faster rise = more channels stimulated at higher amplitude.

The neurons respond with spike patterns that vary based on the chemical stimulus, forming the basis for investigating whether biological neural cultures develop distinct internal representations of different chemicals.

## How It Works

```
Chemical Stimulus (wine, vanilla, alcohol, etc.)
    |
    v
Arduino Nano (MQ-3 + MQ-135 gas sensors, 10 Hz JSON over serial)
    |
    v
Python Bridge (rate-of-change detection, amplitude mapping)
    |  Cloudflare WARP encrypted tunnel
    v
Cortical Labs CL1 (cloud-hosted biological neurons on 64-electrode MEA)
    |
    v
Spike Responses (up to 25 channels stimulated, spikes recorded)
```

### Rate-of-Change Driven Stimulation

The system only stimulates when sensor readings are **actively rising** — indicating new chemical exposure:

- **Flat or falling** → neurons rest (no stimulation)
- **Rising** → stimulate 1-25 random channels at 0.1-3.0 µA, proportional to rise rate
- Channels are randomly selected each cycle to prevent habituation on fixed electrodes

## Hardware

### Arduino Nano (ATmega328P)
- **A2** → MQ-3 (alcohol / ethanol vapor)
- **A3** → MQ-135 (VOCs / aromatics / vanillin)
- USB for serial data (115200 baud, JSON at 10 Hz)

### Power
- MQ sensor heaters powered by **MB102 breadboard PSU** (5V, barrel jack input)
- Arduino powered by USB (data only)
- **Shared GND** between MB102 and Arduino (required for ADC reference)
- Do NOT connect MB102 5V to Arduino 5V (backfeed risk)

### CL1 Device
- Cortical Labs CL1 biological neural culture
- 64-electrode Multi-Electrode Array (MEA), 25 kHz sampling
- Cloud-hosted, accessed via Cloudflare WARP + Jupyter kernel WebSocket
- Biphasic current stimulation: ±0.1-3.0 µA, 180 µs phases, 20 Hz bursts

## Setup

### Prerequisites

```bash
pip install pyserial numpy scipy h5py websocket-client requests
```

### Cloudflare WARP

```bash
# Install
brew install cloudflare-warp

# Connect
warp-cli connect

# Authenticate to CL1 (opens browser)
cloudflared access login https://cl1-2544-144.device.cloud.corticallabs.com
```

### Arduino Firmware

The firmware is in `biollm_chemical_sensory/arduino/chemical_sensor_array/`. Upload via Arduino IDE:

- **Board:** Arduino Nano
- **Processor:** ATmega328P (Old Bootloader)
- **Port:** /dev/cu.usbserial-* (CH340)

Or compile from CLI:

```bash
arduino-cli compile --fqbn arduino:avr:nano:cpu=atmega328old biollm_chemical_sensory/arduino/chemical_sensor_array
arduino-cli upload --fqbn arduino:avr:nano:cpu=atmega328old --port /dev/cu.usbserial-110 biollm_chemical_sensory/arduino/chemical_sensor_array
```

## Usage

### Test sensors (no CL1)

```bash
cd biollm_chemical_sensory/python
python smell_to_neurons.py --test
```

### Live stimulation

```bash
python smell_to_neurons.py
```

### With calibration (zero against clean air first)

```bash
python smell_to_neurons.py --calibrate
```

### Example output

```
[  12] MQ3=0.1005 MQ135=0.3341 rate=+0.00001 [FLAT] → rest
[  13] MQ3=0.1432 MQ135=0.3580 rate=+0.00850 [RISE] → 10ch@1.3µA → 156 SPIKES [ch19:14 ch1:12 ch42:10] total:812
[  14] MQ3=0.2105 MQ135=0.4012 rate=+0.01640 [RISE] → 20ch@2.5µA → 289 SPIKES [ch48:22 ch25:18 ch18:15] total:1101
[  15] MQ3=0.2098 MQ135=0.3998 rate=-0.00020 [DOWN] → rest
```

## Project Structure

```
biollm_chemical_sensory/
├── arduino/
│   └── chemical_sensor_array/
│       └── chemical_sensor_array.ino    # 2-sensor firmware (MQ-3 + MQ-135)
│
└── python/
    ├── smell_to_neurons.py              # Main bridge: sensors → CL1 stimulation
    ├── chemical_sensor_bridge.py        # Arduino serial reader + electrode mapping
    ├── dual_cl1_bridge.py               # Dual CL1 culture manager
    ├── culture_fingerprinter.py         # 6-phase stimulus battery for baselines
    ├── chemical_experiment.py           # Full experiment runner (10 stimuli)
    ├── chemical_analysis.py             # 7-hypothesis statistical battery
    ├── chemical_engram.py               # Engram extraction + transfer planning
    ├── consciousness_proof.py           # 10-layer consciousness evidence engine
    ├── wine_vanilla_analysis.py         # Specialized wine/vanilla analysis
    ├── engram_transfer.py               # Execute engram transfers between cultures
    ├── warp_connector.py                # Cloudflare WARP tunnel management
    ├── connection_manager.py            # Watchdog + auto-reconnect
    ├── dashboard.py                     # Real-time terminal dashboard
    ├── run_experiment.py                # CLI runner for all modes
    └── experiment_config.json           # Configuration
```

## Analysis Pipeline

Beyond the live stimulation bridge, the project includes a complete analysis framework:

- **7-hypothesis statistical battery** — stimulus specificity, reproducibility, cross-culture divergence, spatial selectivity, C-Score, transfer entropy, fingerprint prediction (Bonferroni corrected)
- **10-layer consciousness proof** — RDMs, mutual information, temporal dynamics, cross-modal binding, information integration (Phi-inspired), causal specificity, representational stability, stimulus generalization, extinction/reconsolidation, qualia synthesis score
- **Wine & vanilla analysis** — component decomposition, red vs white discrimination, modality isolation (extract vs bean), category formation, cross-modal integration, qualia signatures
- **Engram transfer** — extract neural signatures from one culture and imprint them on another

Run analysis on collected data:

```bash
python run_experiment.py --all-analysis chem_experiment_data/experiment_XXXXX.h5
```

## CL1 API Reference

The CL1 uses a Python API (`import cl`) running on the device via Jupyter kernel:

```python
import cl

with cl.open() as neurons:
    # Stimulate: biphasic current pulse on channel 27
    neurons.stim(
        cl.ChannelSet(27),
        cl.StimDesign(180, -2.0, 180, 2.0),  # 180µs phases, ±2µA
        cl.BurstDesign(5, 20.0)               # 5 pulses at 20 Hz
    )

    # Read spikes
    for tick in neurons.loop(1000, stop_after_seconds=0.5):
        for spike in tick.analysis.spikes:
            print(f"Channel {spike.channel}: spike at {spike.timestamp}")
```

- **Docs:** https://docs.corticallabs.com
- **API Reference:** https://github.com/Cortical-Labs/cl-api-doc
- **SDK (simulator):** `pip install cl-sdk`

## License

Research use. See Cortical Labs terms for CL1 device access.
