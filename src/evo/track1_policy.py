"""Track 1: Truncation GA policy evolution on JoltSim A1Walk-v0 (VecWorld + CUDA torch.bmm)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

import joltsim.envs as jenvs
from evo.ga import GenerationStats, truncation_select_and_reproduce


class BatchedMLPPolicy:
    """Batched 2-layer MLP evaluated across all N candidates via torch.bmm."""

    def __init__(
        self,
        num_envs: int,
        obs_dim: int = 35,
        hidden_dim: int = 32,
        act_dim: int = 12,
        device: str = "cuda",
        seed: int = 0,
    ) -> None:
        self.num_envs = num_envs
        self.obs_dim = obs_dim
        self.hidden_dim = hidden_dim
        self.act_dim = act_dim
        self.device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")

        gen = torch.Generator(device="cpu").manual_seed(seed)
        self.w1 = (torch.randn(num_envs, obs_dim, hidden_dim, generator=gen) * 0.25).to(self.device)
        self.b1 = torch.zeros(num_envs, 1, hidden_dim, device=self.device)
        self.w2 = (torch.randn(num_envs, hidden_dim, act_dim, generator=gen) * 0.25).to(self.device)
        self.b2 = torch.zeros(num_envs, 1, act_dim, device=self.device)

    @torch.no_grad()
    def act(self, obs_np: np.ndarray) -> np.ndarray:
        obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device).unsqueeze(1)
        h = torch.tanh(torch.bmm(obs_t, self.w1) + self.b1)
        out = torch.tanh(torch.bmm(h, self.w2) + self.b2).squeeze(1)
        return out.cpu().numpy()

    def to_genomes(self) -> List[Dict[str, np.ndarray]]:
        w1 = self.w1.detach().cpu().numpy()
        b1 = self.b1.detach().cpu().numpy()
        w2 = self.w2.detach().cpu().numpy()
        b2 = self.b2.detach().cpu().numpy()
        return [
            {
                "w1": w1[i].copy(),
                "b1": b1[i].copy(),
                "w2": w2[i].copy(),
                "b2": b2[i].copy(),
            }
            for i in range(self.num_envs)
        ]

    def load_genomes(self, genomes: List[Dict[str, np.ndarray]]) -> None:
        self.w1.copy_(torch.from_numpy(np.stack([g["w1"] for g in genomes])).to(self.device))
        self.b1.copy_(torch.from_numpy(np.stack([g["b1"] for g in genomes])).to(self.device))
        self.w2.copy_(torch.from_numpy(np.stack([g["w2"] for g in genomes])).to(self.device))
        self.b2.copy_(torch.from_numpy(np.stack([g["b2"] for g in genomes])).to(self.device))


def _mutate_genome(g: Dict[str, np.ndarray], rng: np.random.Generator, sigma: float = 0.08) -> Dict[str, np.ndarray]:
    return {k: v + rng.normal(0.0, sigma, size=v.shape).astype(np.float32) for k, v in g.items()}


def _crossover_genome(
    g1: Dict[str, np.ndarray],
    g2: Dict[str, np.ndarray],
    rng: np.random.Generator,
) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for k in g1:
        mask = rng.random(g1[k].shape) < 0.5
        out[k] = np.where(mask, g1[k], g2[k]).astype(np.float32)
    return out


def evaluate_generation(env, policy: BatchedMLPPolicy, steps: int) -> np.ndarray:
    """Roll out all N envs in parallel and return fitness = forward X distance + upright bonus."""
    obs, _ = env.reset()
    start_x = env.vec_world.qpos[:, 0].copy()
    alive_steps = np.zeros(policy.num_envs, dtype=np.float32)

    for _ in range(steps):
        actions = policy.act(obs)
        obs, _, _, _, _ = env.step(actions)
        trunk_z = env.vec_world.qpos[:, 2]
        alive_steps += (trunk_z > 0.18).astype(np.float32)

    end_x = env.vec_world.qpos[:, 0]
    forward_dist = end_x - start_x
    return (forward_dist + 0.25 * (alive_steps / max(1, steps))).astype(np.float64)


def run_track1(
    generations: int = 10,
    num_envs: int = 64,
    steps: int = 240,
    sigma: float = 0.08,
    device: str = "cuda",
    seed: int = 42,
    checkpoint_path: Path = Path("checkpoints/track1_best.pt"),
) -> Tuple[Dict[str, np.ndarray], List[GenerationStats]]:
    rng = np.random.default_rng(seed)
    env = jenvs.make("A1Walk-v0", num_envs=num_envs, max_episode_steps=steps + 10)
    obs_dim = int(env.single_observation_space.shape[0])
    act_dim = int(env.single_action_space.shape[0])

    policy = BatchedMLPPolicy(num_envs=num_envs, obs_dim=obs_dim, act_dim=act_dim, device=device, seed=seed)
    print(f"[Track 1] A1Walk-v0 | num_envs={num_envs} | device={policy.device} | steps/gen={steps}")

    best_overall_fit = -np.inf
    best_overall_genome = policy.to_genomes()[0]
    history: List[GenerationStats] = []
    t_total_start = time.perf_counter()

    try:
        for gen in range(generations):
            t0 = time.perf_counter()
            fitnesses = evaluate_generation(env, policy, steps=steps)
            dt_gen = time.perf_counter() - t0
            sps = (num_envs * steps) / max(1e-6, dt_gen)

            genomes = policy.to_genomes()
            new_pop, _, ranked = truncation_select_and_reproduce(
                genomes,
                fitnesses,
                mutate_fn=lambda g, r: _mutate_genome(g, r, sigma=sigma),
                crossover_fn=_crossover_genome,
                elite_frac=0.5,
                rng=rng,
            )

            best_fit = float(fitnesses[ranked[0]])
            mean_fit = float(np.mean(fitnesses))
            med_fit = float(np.median(fitnesses))
            if best_fit > best_overall_fit:
                best_overall_fit = best_fit
                best_overall_genome = {k: v.copy() for k, v in genomes[int(ranked[0])].items()}

            history.append(GenerationStats(gen, best_fit, mean_fit, med_fit, dt_gen, sps))
            print(
                f"  Gen {gen:02d} | best={best_fit:+.4f} | mean={mean_fit:+.4f} "
                f"| {dt_gen:.2f}s | {sps:,.0f} SPS"
            )
            policy.load_genomes(new_pop)
    finally:
        env.close()

    total_elapsed = time.perf_counter() - t_total_start
    gens_per_min = (generations / max(1e-6, total_elapsed)) * 60.0
    print(f"[Track 1] Done in {total_elapsed:.2f}s ({gens_per_min:.1f} gens/min) | best={best_overall_fit:+.4f}")

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "best_fitness": best_overall_fit,
            "best_genome": best_overall_genome,
            "obs_dim": obs_dim,
            "hidden_dim": policy.hidden_dim,
            "act_dim": act_dim,
            "history": [h.__dict__ for h in history],
        },
        checkpoint_path,
    )
    print(f"[Track 1] Saved checkpoint -> {checkpoint_path}")
    return best_overall_genome, history


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 1: Truncation GA policy evolution on A1Walk-v0")
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--sigma", type=float, default=0.08)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("checkpoints/track1_best.pt"))
    args = parser.parse_args()

    run_track1(
        generations=args.generations,
        num_envs=args.num_envs,
        steps=args.steps,
        sigma=args.sigma,
        device=args.device,
        seed=args.seed,
        checkpoint_path=args.out,
    )


if __name__ == "__main__":
    main()
