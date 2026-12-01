"""Track 2: Karl Sims-style morphology + CPG co-evolution using parallel JoltSim Worlds."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import joltsim

from evo.ga import GenerationStats, truncation_select_and_reproduce


@dataclass
class LimbSpec:
    attach_x: float      # normalized [-0.85, 0.85] along torso X
    side_y: float        # -1.0 (right) or +1.0 (left)
    length: float        # upper limb length (m)
    radius: float        # capsule/box half-thickness (m)
    axis_idx: int        # 0=X, 1=Y, 2=Z
    amp: float           # CPG amplitude (rad)
    freq: float          # CPG frequency (Hz)
    phase: float         # CPG phase (rad)
    has_knee: bool       # variable topology: 1-segment vs 2-segment limb
    knee_length: float   # lower limb length (m)
    knee_amp: float      # knee CPG amplitude (rad)
    knee_phase: float    # knee CPG phase (rad)


@dataclass
class CreatureGenome:
    torso_hx: float
    torso_hy: float
    torso_hz: float
    limbs: List[LimbSpec]


def random_limb(rng: np.random.Generator) -> LimbSpec:
    return LimbSpec(
        attach_x=float(rng.uniform(-0.85, 0.85)),
        side_y=float(rng.choice([-1.0, 1.0])),
        length=float(rng.uniform(0.14, 0.34)),
        radius=float(rng.uniform(0.025, 0.055)),
        axis_idx=int(rng.integers(0, 3)),
        amp=float(rng.uniform(0.3, 1.1)),
        freq=float(rng.uniform(0.8, 2.5)),
        phase=float(rng.uniform(0.0, 2.0 * math.pi)),
        has_knee=bool(rng.random() < 0.6),
        knee_length=float(rng.uniform(0.12, 0.28)),
        knee_amp=float(rng.uniform(0.2, 0.9)),
        knee_phase=float(rng.uniform(0.0, 2.0 * math.pi)),
    )


def random_creature(rng: np.random.Generator) -> CreatureGenome:
    n_limbs = int(rng.integers(2, 7))
    return CreatureGenome(
        torso_hx=float(rng.uniform(0.14, 0.30)),
        torso_hy=float(rng.uniform(0.08, 0.18)),
        torso_hz=float(rng.uniform(0.05, 0.11)),
        limbs=[random_limb(rng) for _ in range(n_limbs)],
    )


def mutate_creature(g: CreatureGenome, rng: np.random.Generator) -> CreatureGenome:
    limbs: List[LimbSpec] = []
    for lb in g.limbs:
        limbs.append(
            LimbSpec(
                attach_x=float(np.clip(lb.attach_x + rng.normal(0.0, 0.15), -0.85, 0.85)),
                side_y=lb.side_y if rng.random() > 0.05 else -lb.side_y,
                length=float(np.clip(lb.length + rng.normal(0.0, 0.03), 0.10, 0.42)),
                radius=float(np.clip(lb.radius + rng.normal(0.0, 0.005), 0.02, 0.07)),
                axis_idx=lb.axis_idx if rng.random() > 0.10 else int(rng.integers(0, 3)),
                amp=float(np.clip(lb.amp + rng.normal(0.0, 0.15), 0.1, 1.3)),
                freq=float(np.clip(lb.freq + rng.normal(0.0, 0.25), 0.4, 3.5)),
                phase=float((lb.phase + rng.normal(0.0, 0.4)) % (2.0 * math.pi)),
                has_knee=lb.has_knee if rng.random() > 0.10 else (not lb.has_knee),
                knee_length=float(np.clip(lb.knee_length + rng.normal(0.0, 0.03), 0.10, 0.35)),
                knee_amp=float(np.clip(lb.knee_amp + rng.normal(0.0, 0.15), 0.1, 1.2)),
                knee_phase=float((lb.knee_phase + rng.normal(0.0, 0.4)) % (2.0 * math.pi)),
            )
        )

    # Variable-topology mutation: add or remove a limb
    if len(limbs) < 6 and rng.random() < 0.15:
        limbs.append(random_limb(rng))
    elif len(limbs) > 2 and rng.random() < 0.15:
        limbs.pop(int(rng.integers(0, len(limbs))))

    return CreatureGenome(
        torso_hx=float(np.clip(g.torso_hx + rng.normal(0.0, 0.02), 0.10, 0.35)),
        torso_hy=float(np.clip(g.torso_hy + rng.normal(0.0, 0.02), 0.06, 0.22)),
        torso_hz=float(np.clip(g.torso_hz + rng.normal(0.0, 0.01), 0.04, 0.14)),
        limbs=limbs,
    )


def _axis_vec(axis_idx: int) -> List[float]:
    if axis_idx == 0:
        return [1.0, 0.0, 0.0]
    if axis_idx == 1:
        return [0.0, 1.0, 0.0]
    return [0.0, 0.0, 1.0]


def build_creature_desc(
    genome: CreatureGenome,
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Tuple[joltsim.ArticulationDesc, List[Tuple[float, float, float]]]:
    """Build an ArticulationDesc and per-joint CPG (amp, freq, phase) list."""
    max_drop = max(
        (lb.length + (lb.knee_length if lb.has_knee else 0.0) + lb.radius)
        for lb in genome.limbs
    )
    spawn_z = origin[2] + max_drop + genome.torso_hz + 0.04
    ox, oy = origin[0], origin[1]

    desc = joltsim.ArticulationDesc()
    desc.fixed_base = False

    links: List[joltsim.BodyDesc] = []
    joints: List[joltsim.JointDesc] = []
    cpg_params: List[Tuple[float, float, float]] = []

    # Link 0: Torso
    torso = joltsim.BodyDesc()
    torso.name = "torso"
    torso.pos = [ox, oy, spawn_z]
    torso.mass = max(0.5, 8.0 * genome.torso_hx * genome.torso_hy * genome.torso_hz * 50.0)
    torso.friction = 0.9
    ts = joltsim.ShapeDesc()
    ts.type = joltsim.ShapeType.Box
    ts.half_extents = [genome.torso_hx, genome.torso_hy, genome.torso_hz]
    torso.collision_shapes = [ts]
    links.append(torso)

    motor = joltsim.MotorConfig()
    motor.mode = joltsim.MotorMode.Position
    motor.kp = 45.0
    motor.kd = 2.5
    motor.max_effort = 35.0

    for idx, lb in enumerate(genome.limbs):
        anchor_x = ox + lb.attach_x * genome.torso_hx
        anchor_y = oy + lb.side_y * (genome.torso_hy + lb.radius * 1.2)
        anchor_z = spawn_z - genome.torso_hz * 0.5

        # Upper limb extends downward & slightly outward
        upper_mid_z = anchor_z - 0.5 * lb.length
        upper = joltsim.BodyDesc()
        upper.name = f"limb_{idx}_upper"
        upper.pos = [anchor_x, anchor_y, upper_mid_z]
        upper.mass = max(0.15, 2.5 * lb.length * lb.radius)
        upper.friction = 1.0
        us = joltsim.ShapeDesc()
        us.type = joltsim.ShapeType.Box
        us.half_extents = [lb.radius, lb.radius, 0.5 * lb.length]
        upper.collision_shapes = [us]
        upper_link_idx = len(links)
        links.append(upper)

        hip = joltsim.JointDesc()
        hip.name = f"hip_{idx}"
        hip.type = joltsim.JointType.Revolute
        hip.parent_link_idx = 0
        hip.child_link_idx = upper_link_idx
        hip.anchor_world = [anchor_x, anchor_y, anchor_z]
        hip.axis_world = _axis_vec(lb.axis_idx)
        hip.lower_limit = -1.3
        hip.upper_limit = 1.3
        hip.motor = motor
        joints.append(hip)
        cpg_params.append((lb.amp, lb.freq, lb.phase))

        if lb.has_knee:
            knee_z = anchor_z - lb.length
            lower_mid_z = knee_z - 0.5 * lb.knee_length
            lower = joltsim.BodyDesc()
            lower.name = f"limb_{idx}_lower"
            lower.pos = [anchor_x, anchor_y, lower_mid_z]
            lower.mass = max(0.1, 2.0 * lb.knee_length * lb.radius)
            lower.friction = 1.2
            ls = joltsim.ShapeDesc()
            ls.type = joltsim.ShapeType.Box
            ls.half_extents = [lb.radius * 0.85, lb.radius * 0.85, 0.5 * lb.knee_length]
            lower.collision_shapes = [ls]
            lower_link_idx = len(links)
            links.append(lower)

            knee = joltsim.JointDesc()
            knee.name = f"knee_{idx}"
            knee.type = joltsim.JointType.Revolute
            knee.parent_link_idx = upper_link_idx
            knee.child_link_idx = lower_link_idx
            knee.anchor_world = [anchor_x, anchor_y, knee_z]
            knee.axis_world = [0.0, 1.0, 0.0]
            knee.lower_limit = -1.4
            knee.upper_limit = 1.4
            knee.motor = motor
            joints.append(knee)
            cpg_params.append((lb.knee_amp, lb.freq, lb.knee_phase))

    desc.links = links
    desc.joints = joints
    return desc, cpg_params


def evaluate_creature(
    genome: CreatureGenome,
    steps: int = 240,
    dt: float = 1.0 / 60.0,
    substeps: int = 4,
) -> float:
    """Evaluate one creature in an isolated JoltSim World (safe for ThreadPoolExecutor)."""
    cfg = joltsim.SolverConfig()
    cfg.num_velocity_steps = 12
    cfg.num_position_steps = 4
    w = joltsim.World(cfg)
    w.add_ground_plane(z=0.0, friction=1.0)
    desc, cpg_params = build_creature_desc(genome)
    w.add_articulation(desc)
    w.optimize_broadphase()

    torso_idx = w.body_id("torso")
    start_x = float(w.body_pos[torso_idx, 0])
    amps = np.array([p[0] for p in cpg_params], dtype=np.float32)
    freqs = np.array([p[1] for p in cpg_params], dtype=np.float32)
    phases = np.array([p[2] for p in cpg_params], dtype=np.float32)

    for s in range(steps):
        t = s * dt
        w.ctrl[:] = amps * np.sin(2.0 * math.pi * freqs * t + phases)
        w.step(dt, substeps=substeps)

    end_x = float(w.body_pos[torso_idx, 0])
    end_z = float(w.body_pos[torso_idx, 2])
    return (end_x - start_x) + (0.1 if end_z > 0.06 else 0.0)


def save_creature_checkpoint(
    path: Path,
    genome: CreatureGenome,
    best_fitness: float,
    history: List[GenerationStats],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "best_fitness": best_fitness,
        "genome": asdict(genome),
        "history": [h.__dict__ for h in history],
    }
    path.write_text(json.dumps(payload, indent=2))


def load_creature_checkpoint(path: Path) -> Tuple[CreatureGenome, float]:
    data = json.loads(path.read_text())
    gd = data["genome"]
    genome = CreatureGenome(
        torso_hx=gd["torso_hx"],
        torso_hy=gd["torso_hy"],
        torso_hz=gd["torso_hz"],
        limbs=[LimbSpec(**lb) for lb in gd["limbs"]],
    )
    return genome, float(data["best_fitness"])


def run_track2(
    generations: int = 5,
    pop_size: int = 24,
    steps: int = 240,
    seed: int = 42,
    workers: int = 0,
    checkpoint_path: Path = Path("checkpoints/track2_best.json"),
) -> Tuple[CreatureGenome, List[GenerationStats]]:
    rng = np.random.default_rng(seed)
    population = [random_creature(rng) for _ in range(pop_size)]
    n_workers = workers if workers > 0 else min(os.cpu_count() or 8, pop_size)

    print(f"[Track 2] Variable-Topology Creatures | pop_size={pop_size} | workers={n_workers} | steps/gen={steps}")
    best_overall_fit = -np.inf
    best_overall_genome = population[0]
    history: List[GenerationStats] = []
    t_total_start = time.perf_counter()

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
        for gen in range(generations):
            t0 = time.perf_counter()
            fitnesses = list(pool.map(lambda g: evaluate_creature(g, steps=steps), population))
            dt_gen = time.perf_counter() - t0
            sps = (pop_size * steps) / max(1e-6, dt_gen)

            new_pop, _, ranked = truncation_select_and_reproduce(
                population,
                fitnesses,
                mutate_fn=mutate_creature,
                elite_frac=0.5,
                rng=rng,
            )

            best_fit = float(fitnesses[ranked[0]])
            mean_fit = float(np.mean(fitnesses))
            med_fit = float(np.median(fitnesses))
            if best_fit > best_overall_fit:
                best_overall_fit = best_fit
                best_overall_genome = population[int(ranked[0])]

            n_limbs_best = len(population[int(ranked[0])].limbs)
            history.append(GenerationStats(gen, best_fit, mean_fit, med_fit, dt_gen, sps))
            print(
                f"  Gen {gen:02d} | best={best_fit:+.4f} ({n_limbs_best} limbs) "
                f"| mean={mean_fit:+.4f} | {dt_gen:.2f}s | {sps:,.0f} SPS"
            )
            population = new_pop

    total_elapsed = time.perf_counter() - t_total_start
    gens_per_min = (generations / max(1e-6, total_elapsed)) * 60.0
    print(f"[Track 2] Done in {total_elapsed:.2f}s ({gens_per_min:.1f} gens/min) | best={best_overall_fit:+.4f}")

    save_creature_checkpoint(checkpoint_path, best_overall_genome, best_overall_fit, history)
    print(f"[Track 2] Saved checkpoint -> {checkpoint_path}")
    return best_overall_genome, history


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 2: Morphology + CPG co-evolution on JoltSim")
    parser.add_argument("--generations", type=int, default=5)
    parser.add_argument("--pop-size", type=int, default=24)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("checkpoints/track2_best.json"))
    args = parser.parse_args()

    run_track2(
        generations=args.generations,
        pop_size=args.pop_size,
        steps=args.steps,
        seed=args.seed,
        workers=args.workers,
        checkpoint_path=args.out,
    )


if __name__ == "__main__":
    main()
