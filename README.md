# EvolutionaryAlgo

Standalone evolutionary robotics & morphology co-evolution built on **[JoltSim](https://github.com/parsany/JoltSim)** (`import joltsim`, `import joltsim.envs`).

<p align="center">
  <img src="public/AI.png" alt="EvolutionaryAlgo Isometric Checkered-Floor Viewer" width="48%" />
  <img src="public/AI01.png" alt="EvolutionaryAlgo Population Rollout" width="48%" />
</p>

## Overview

- **Truncation Genetic Algorithm (`evo.ga`):** Generation 0 starts completely random. Every generation evaluates all candidates in parallel, ranks by fitness (forward X-distance + survival bonus), keeps the **top 50% unchanged** (green), and replaces the **bottom 50%** with mutated copies + optional crossover (purple).
- **Track 1 — Neuroevolution on `A1Walk-v0` (`evo.track1_policy`):** `VecWorld(num_envs=64)` + batched PyTorch `torch.bmm` MLP (`35 → 32 → 12`), reaching **72.6 gens/min (~18k–23k SPS)** on CPU.
- **Track 2 — Morphology + CPG Co-Evolution (`evo.track2_morphology`):** Karl Sims–style procedural variable-topology creatures (`ArticulationDesc` / `BodyDesc` / `JointDesc`, 2–6 1/2-segment limbs) stepped in parallel across `joltsim.World()` instances via `ThreadPoolExecutor` (GIL-free), reaching **358+ gens/min (~37k–47k SPS)**.
- **Isometric Checkered-Floor Viewer & Studio Replay (`evo.iso_viewer`, `evo.replay`):** True orthographic isometric Three.js viewer with a **Speed (`1x`–`20x`)** slider, **Steps/Gen** control, **Pause / Next Gen** buttons, plus **JoltSim Studio** (`ViewerServer`) replay.

---

## Installation

`EvolutionaryAlgo` uses `joltsim` as a standard installed Python package (`import joltsim`, `import joltsim.envs`):

```bash
git clone git@github.com:parsany/EvolutionaryAlgo.git
cd EvolutionaryAlgo

python -m venv .venv
source .venv/bin/activate

# Install JoltSim + RL/UI extras, then this repo:
pip install "joltsim[rl,ui]"
pip install -e .
```

*(If `joltsim` is not yet on PyPI for your platform, install it from a local JoltSim checkout first: `pip install -e "/path/to/JoltSim[rl,ui]"`.)*

---

## Usage

### 1. Live Isometric Checkered-Floor GUI (Both Tracks)

```bash
# Track 1 (A1Walk-v0 PyTorch neuroevolution) — Isometric Checkered-Floor GUI:
python -m evo.replay --track 1 --mode iso

# Track 2 (Procedural creatures) — Isometric Checkered-Floor GUI:
python -m evo.replay --track 2 --mode iso
```

### 2. Fast Headless Evolution + JoltSim Studio Replay

```bash
# Train Track 1 (10 gens, 64 envs):
python -m evo.track1_policy --generations 10 --num-envs 64 --steps 240

# Train Track 2 (5 gens, 24 creatures):
python -m evo.track2_morphology --generations 5 --pop-size 24 --steps 240

# Replay the saved winners in JoltSim Studio:
python -m evo.replay --track 1 --mode studio
python -m evo.replay --track 2 --mode studio
```
