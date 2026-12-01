"""Replay & live visualization CLI for Track 1 (A1Walk-v0) and Track 2 (Procedural Creatures)."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import List

import numpy as np
import torch

import joltsim
import joltsim.envs as jenvs
from joltsim.viewer import ViewerServer
from evo.ga import truncation_select_and_reproduce
from evo.iso_viewer import IsoCreatureSpec, IsometricViewerServer
from evo.track1_policy import BatchedMLPPolicy, _crossover_genome, _mutate_genome, evaluate_generation
from evo.track2_morphology import (
    CreatureGenome,
    build_creature_desc,
    load_creature_checkpoint,
    mutate_creature,
    random_creature,
)


def _grid_offset(idx: int, total: int, spacing: float = 2.0) -> tuple[float, float, float]:
    cols = max(1, int(math.ceil(math.sqrt(total))))
    r = idx // cols
    c = idx % cols
    return ((c - (cols - 1) * 0.5) * spacing, (r - (cols - 1) * 0.5) * spacing, 0.0)


def replay_track2_studio(checkpoint: Path, port: int = 8765, open_browser: bool = True) -> None:
    genome, best_fit = load_creature_checkpoint(checkpoint)
    print(f"[Replay] Loaded Track 2 winner (fitness={best_fit:+.4f}, limbs={len(genome.limbs)})")

    w = joltsim.World()
    w.add_ground_plane(z=0.0, friction=1.0)
    desc, cpg_params = build_creature_desc(genome)
    w.add_articulation(desc)
    w.optimize_broadphase()

    amps = np.array([p[0] for p in cpg_params], dtype=np.float32)
    freqs = np.array([p[1] for p in cpg_params], dtype=np.float32)
    phases = np.array([p[2] for p in cpg_params], dtype=np.float32)

    srv = ViewerServer(w, port=port, title="EvolutionaryAlgo — Track 2 Winner").start(
        block=False, open_browser=open_browser
    )
    print(f"[Replay] JoltSim Studio running at {srv.url} (Ctrl+C to stop)")
    try:
        step = 0
        while True:
            t = step * (1.0 / 60.0)
            w.ctrl[:] = amps * np.sin(2.0 * math.pi * freqs * t + phases)
            step += 1
            time.sleep(1.0 / 60.0)
    except KeyboardInterrupt:
        srv.stop()


def replay_track1_studio(checkpoint: Path, port: int = 8765, open_browser: bool = True) -> None:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    best_g = ckpt["best_genome"]
    env = jenvs.make("A1Walk-v0", num_envs=16)
    policy = BatchedMLPPolicy(
        num_envs=16,
        obs_dim=ckpt["obs_dim"],
        hidden_dim=ckpt["hidden_dim"],
        act_dim=ckpt["act_dim"],
        device="cpu",
    )
    policy.load_genomes([best_g for _ in range(16)])

    srv = ViewerServer(env.vec_world, port=port, title="EvolutionaryAlgo — A1Walk-v0 Winner").start(
        block=False, open_browser=open_browser
    )
    print(f"[Replay] JoltSim Studio running at {srv.url} (Ctrl+C to stop)")
    try:
        obs, _ = env.reset()
        while True:
            env.vec_world.ctrl[:] = env._nominal + 0.4 * policy.act(obs)
            obs = env._compute_observations()
            time.sleep(1.0 / 60.0)
    except KeyboardInterrupt:
        srv.stop()
        env.close()


def run_track2_iso(
    pop_size: int = 16,
    generations: int = 20,
    steps: int = 240,
    port: int = 8766,
    open_browser: bool = True,
    speed: float = 1.0,
) -> None:
    rng = np.random.default_rng(42)
    pop: List[CreatureGenome] = [random_creature(rng) for _ in range(pop_size)]
    is_survivor = np.ones(pop_size, dtype=bool)
    srv = IsometricViewerServer(port=port, steps_per_gen=steps).start(open_browser=open_browser)
    srv.speed = float(speed)
    print(f"[IsoViewer] Track 2 Isometric Checkered-Floor Viewer at {srv.url} (Ctrl+C to stop)")

    best_fit = 0.0
    mean_fit = 0.0
    try:
        for gen in range(generations):
            worlds = []
            cpgs = []
            specs = []
            for idx, g in enumerate(pop):
                w = joltsim.World()
                w.add_ground_plane(z=0.0, friction=1.0)
                desc, cpg = build_creature_desc(g)
                w.add_articulation(desc)
                w.optimize_broadphase()
                worlds.append(w)
                cpgs.append(cpg)
                boxes = [tuple(b.collision_shapes[0].half_extents) for b in desc.links]
                specs.append(IsoCreatureSpec(boxes=boxes, offset=_grid_offset(idx, pop_size, spacing=1.8), survivor=bool(is_survivor[idx])))

            srv.set_scene(specs)
            srv.skip_gen_requested = False
            dt = 1.0 / 60.0
            s = 0
            while s < srv.steps_per_gen and not srv.skip_gen_requested:
                if srv.paused:
                    time.sleep(0.03)
                    continue
                k_steps = max(1, int(round(srv.speed)))
                poses = []
                for _ in range(k_steps):
                    if s >= srv.steps_per_gen or srv.skip_gen_requested:
                        break
                    t = s * dt
                    for wi, w in enumerate(worlds):
                        amps = np.array([p[0] for p in cpgs[wi]], dtype=np.float32)
                        freqs = np.array([p[1] for p in cpgs[wi]], dtype=np.float32)
                        phases = np.array([p[2] for p in cpgs[wi]], dtype=np.float32)
                        w.ctrl[:] = amps * np.sin(2.0 * math.pi * freqs * t + phases)
                        w.step(dt, substeps=4)
                    s += 1
                for w in worlds:
                    bpos = w.body_pos[1:]
                    bquat = w.body_quat[1:]
                    poses.append([[*bpos[k].tolist(), *bquat[k].tolist()] for k in range(len(bpos))])
                srv.send_frame(gen, s, best_fit, mean_fit, poses)
                time.sleep(max(0.001, dt / max(1.0, srv.speed)))

            fitnesses = [float(w.body_pos[w.body_id("torso"), 0]) for w in worlds]
            best_fit = float(np.max(fitnesses))
            mean_fit = float(np.mean(fitnesses))
            pop, is_survivor, _ = truncation_select_and_reproduce(pop, fitnesses, mutate_creature, elite_frac=0.5, rng=rng)
    except KeyboardInterrupt:
        pass
    finally:
        srv.stop()


def run_track1_iso(
    num_envs: int = 16,
    generations: int = 20,
    steps: int = 240,
    port: int = 8766,
    open_browser: bool = True,
    speed: float = 1.0,
) -> None:
    rng = np.random.default_rng(42)
    env = jenvs.make("A1Walk-v0", num_envs=num_envs, max_episode_steps=1005)
    policy = BatchedMLPPolicy(num_envs=num_envs, obs_dim=35, act_dim=12, device="cuda", seed=42)
    srv = IsometricViewerServer(port=port, steps_per_gen=steps).start(open_browser=open_browser)
    srv.speed = float(speed)
    print(f"[IsoViewer] Track 1 Isometric Checkered-Floor Viewer at {srv.url} (Ctrl+C to stop)")

    is_survivor = np.ones(num_envs, dtype=bool)
    best_fit = 0.0
    mean_fit = 0.0
    try:
        for gen in range(generations):
            # Body 0 is ground; bodies 1..nb-1 are A1 links
            nb = int(env.vec_world.num_bodies) - 1
            boxes = [(0.18, 0.08, 0.06)] + [(0.04, 0.04, 0.08)] * max(0, nb - 1)
            specs = [
                IsoCreatureSpec(boxes=boxes, offset=_grid_offset(i, num_envs, spacing=1.8), survivor=bool(is_survivor[i]))
                for i in range(num_envs)
            ]
            srv.set_scene(specs)
            srv.skip_gen_requested = False
            obs, _ = env.reset()
            start_x = env.vec_world.qpos[:, 0].copy()
            s = 0
            while s < srv.steps_per_gen and not srv.skip_gen_requested:
                if srv.paused:
                    time.sleep(0.03)
                    continue
                k_steps = max(1, int(round(srv.speed)))
                for _ in range(k_steps):
                    if s >= srv.steps_per_gen or srv.skip_gen_requested:
                        break
                    obs, _, _, _, _ = env.step(policy.act(obs))
                    s += 1
                bpos = env.vec_world.body_pos[:, 1:, :]
                bquat = env.vec_world.body_quat[:, 1:, :]
                poses = [
                    [[*bpos[ei, bi].tolist(), *bquat[ei, bi].tolist()] for bi in range(nb)]
                    for ei in range(num_envs)
                ]
                srv.send_frame(gen, s, best_fit, mean_fit, poses)
                time.sleep(max(0.001, (1.0 / 60.0) / max(1.0, srv.speed)))

            fitnesses = (env.vec_world.qpos[:, 0] - start_x).astype(np.float64)
            best_fit = float(np.max(fitnesses))
            mean_fit = float(np.mean(fitnesses))
            new_pop, is_survivor, _ = truncation_select_and_reproduce(
                policy.to_genomes(),
                fitnesses,
                mutate_fn=lambda g, r: _mutate_genome(g, r, sigma=0.08),
                crossover_fn=_crossover_genome,
                elite_frac=0.5,
                rng=rng,
            )
            policy.load_genomes(new_pop)
    except KeyboardInterrupt:
        pass
    finally:
        srv.stop()
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay or watch live evolution in JoltSim Studio or Isometric Viewer")
    parser.add_argument("--track", type=int, choices=[1, 2], default=2)
    parser.add_argument("--mode", choices=["iso", "studio"], default="iso")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    if args.mode == "studio":
        if args.track == 2:
            ckpt = args.checkpoint or Path("checkpoints/track2_best.json")
            replay_track2_studio(ckpt, port=args.port, open_browser=not args.no_browser)
        else:
            ckpt = args.checkpoint or Path("checkpoints/track1_best.pt")
            replay_track1_studio(ckpt, port=args.port, open_browser=not args.no_browser)
    else:
        if args.track == 2:
            run_track2_iso(port=args.port, open_browser=not args.no_browser)
        else:
            run_track1_iso(port=args.port, open_browser=not args.no_browser)


if __name__ == "__main__":
    main()
