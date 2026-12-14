"""DQN and maskable PPO of the proposal, from Stable-Baselines3 and sb3-contrib
(spec v2.0, section 8, v2).

Stable-Baselines3 assumes the reward follows the action. Here results arrive
at week end, or `pca_delay_weeks` later for blue controls. The models are
therefore driven step by step instead of through `learn()`:

1. During the week the agent acts without learning and stores its transitions.
2. At week end, yellow and red results complete the week's transitions, which
   are then used for learning. Green is worth 0 and needs no result.
3. Blue controls get a provisional reward, the agent's current estimate for
   the cell (eq. 20). DQN replaces it in its replay buffer with the real
   result when that arrives, if the transition is still there. PPO, which
   learns from recent trajectories only, keeps the provisional value; the
   real result corrects the estimate used for later weeks.

Both use the same state as the bandit (profile, importer class, broker class,
regime, SYDONIA channel) plus the three capacity levels. Resource prices
(eq. 17): DQN learns the raw reward and subtracts the prices when choosing,
like the bandit; PPO learns from the penalised reward r - sum_k lambda_k u_k(a)
and its prices follow the subgradient rule of eq. (17). Random controls
(eq. 22) and the drift alarm (eq. 21) come from `Adaptation`, as for the bandit.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from crtsim.agents.adaptation import Adaptation, AdaptationConfig, legal_actions
from crtsim.interfaces import B, USAGE, V, AgentContext, Feedback, Observation


def encode(obs: Observation, n_profiles: int, n_levels: int) -> np.ndarray:
    """State vector: one-hot profile, importer class, broker class, regime and
    SYDONIA channel, then the three capacity levels scaled to [0, 1]."""
    P = n_profiles
    x = np.zeros(P + 4 + 3 + 3 + 4 + 3, dtype=np.float32)
    x[obs.profile] = 1.0
    x[P + obs.importer_class] = 1.0
    x[P + 4 + obs.broker_class] = 1.0
    x[P + 7 + obs.regime] = 1.0
    x[P + 10 + int(obs.features[-1])] = 1.0
    x[P + 14:] = np.asarray(obs.budget_levels, dtype=np.float32) / max(1, n_levels - 1)
    return x


def _key(obs: Observation) -> tuple:
    return (obs.profile, obs.importer_class, obs.broker_class, obs.regime,
            int(obs.features[-1]), tuple(obs.budget_levels))


def _spaces_env(dim: int):
    """A placeholder environment that only carries the spaces SB3 needs."""
    import gymnasium as gym
    from gymnasium import spaces

    class _Spaces(gym.Env):
        observation_space = spaces.Box(0.0, 1.0, shape=(dim,), dtype=np.float32)
        action_space = spaces.Discrete(4)

        def reset(self, *, seed=None, options=None):
            return np.zeros(dim, dtype=np.float32), {}

        def step(self, action):
            return np.zeros(dim, dtype=np.float32), 0.0, True, False, {}

        def action_masks(self):
            return np.ones(4, dtype=bool)

    return _Spaces()


def _quiet_logger():
    from stable_baselines3.common.logger import configure
    return configure(folder=None, format_strings=[])


class _SB3Base:
    """Shared bookkeeping: adaptation, provisional rewards, weekly transitions."""

    name = "sb3"

    def __init__(self, adaptation: Optional[dict], reward_signal: str = "realised") -> None:
        if reward_signal not in ("realised", "hit_amount"):
            raise ValueError(f"Unknown reward signal: {reward_signal}")
        self.adapt_cfg = AdaptationConfig(**(adaptation or {}))
        self.reward_signal = reward_signal

    def _setup(self, ctx: AgentContext, rng: np.random.Generator) -> None:
        import torch

        torch.set_num_threads(1)
        self.ctx, self.rng = ctx, rng
        self.adapt = Adaptation(self.adapt_cfg, ctx, rng)
        self.dim = len(encode(_dummy_obs(), ctx.n_profiles, ctx.n_levels))
        self.seed = int(rng.integers(2**31 - 1))
        self.week_steps: list[dict] = []
        self._cache: dict = {}

    def _vec(self, obs: Observation) -> np.ndarray:
        return encode(obs, self.ctx.n_profiles, self.ctx.n_levels)

    def provisional(self, obs: Observation, a: int) -> float:
        """Reward of a control whose result is not known yet: current estimate
        of the amount recovered in this cell with this channel, minus its cost."""
        return self.adapt.estimates.reward(obs.profile, a, default=0.0) - float(self.adapt.cost[a])

    def _week_rewards(self, results) -> dict:
        """Map id(obs) -> reward of this week's revealed agent decisions.

        "realised": the amount actually recovered minus the cost.
        "hit_amount": whether an irregularity was found, times the cell's mean
        amount when one is found, minus the cost. Same expectation given the
        cell, much lower variance: the amounts are heavy-tailed.
        """
        out = {}
        for obs, a, reward, irregular, age, _e in results:
            if age != 0:
                continue
            if self.reward_signal == "hit_amount":
                reward = (float(irregular) * self.adapt.estimates.hit_amount(obs.profile, a)
                          - float(self.adapt.cost[a]))
            out[id(obs)] = reward
        return out

    # protocol helpers
    def policy_table(self):
        return None

    def estimates(self):
        return self.adapt.estimates_table()

    def alarms(self) -> list:
        return list(self.adapt.alarm_weeks)

    def prices(self) -> np.ndarray:
        return self.adapt.prices.value.copy()

    def explored_flags(self) -> np.ndarray:
        return np.asarray(self.adapt.week_explored, dtype=bool)

    def counterfactual_actions(self) -> np.ndarray:
        return np.asarray(self.adapt.week_counterfactual, dtype=np.int64)


# --------------------------------------------------------------------------- #
class DQNAgent(_SB3Base):
    name = "dqn"

    def __init__(self, learning_rate: float = 1e-3, gamma: float = 0.9, batch_size: int = 256,
                 gradient_steps: int = 50, net_arch=(64, 64), memory_weeks: int = 13,
                 full_memory_weeks: int = 104, alarm_keep_weeks: int = 2, decl_per_week: int = 1000,
                 eps_start: float = 0.2, eps_weeks: int = 10, reward_signal: str = "realised",
                 adaptation: Optional[dict] = None) -> None:
        super().__init__(adaptation, reward_signal)
        self.lr, self.gamma_rl, self.batch_size = float(learning_rate), float(gamma), int(batch_size)
        self.gradient_steps, self.net_arch = int(gradient_steps), list(net_arch)
        self.memory_weeks, self.full_memory_weeks = int(memory_weeks), int(full_memory_weeks)
        self.alarm_keep_weeks, self.decl_per_week = int(alarm_keep_weeks), int(decl_per_week)
        self.eps_start, self.eps_weeks = float(eps_start), int(eps_weeks)

    def reset(self, ctx: AgentContext, rng: np.random.Generator) -> None:
        from stable_baselines3 import DQN

        self._setup(ctx, rng)
        weeks = self.memory_weeks if self.adapt_cfg.memory else self.full_memory_weeks
        self.buffer_size = weeks * self.decl_per_week
        self.model = DQN("MlpPolicy", _spaces_env(self.dim), learning_rate=self.lr,
                         buffer_size=self.buffer_size, learning_starts=0, batch_size=self.batch_size,
                         gamma=self.gamma_rl, policy_kwargs={"net_arch": self.net_arch},
                         seed=self.seed, device="cpu", verbose=0)
        self.model.set_logger(_quiet_logger())
        self.added = 0                 # transitions ever added
        self.base = 0                  # global index stored at buffer position 0 (after truncation)
        self.pending_blue: dict[int, int] = {}   # id(obs) -> global index of its transition
        self.week = 0

    def _q(self, obs: Observation) -> np.ndarray:
        key = _key(obs)
        q = self._cache.get(key)
        if q is None:
            import torch
            with torch.no_grad():
                t = torch.as_tensor(self._vec(obs)[None, :])
                q = self.model.q_net(t).numpy()[0].astype(float)
            self._cache[key] = q
        return q

    def scores(self, obs: Observation) -> np.ndarray:
        return self._q(obs).copy()

    def act(self, obs: Observation) -> int:
        eps = self.eps_start * max(0.0, 1.0 - self.week / max(1, self.eps_weeks))
        scores = self.scores(obs)
        if eps > 0 and self.rng.random() < eps:
            scores = self.rng.normal(0.0, 1.0, 4)        # random preference among legal channels
        a = self.adapt.choose(obs, scores)
        self.week_steps.append({"obs": obs, "a": a})
        return a

    def _position(self, g: int) -> Optional[int]:
        if g < self.base or self.added - g > self.buffer_size:
            return None
        return (g - self.base) % self.buffer_size

    def end_of_week(self, feedback: Feedback) -> None:
        from stable_baselines3.common.utils import polyak_update

        alarms_before = len(self.adapt.alarm_weeks)
        results = self.adapt.end_week(feedback)
        rb = self.model.replay_buffer
        # late blue results: attach them to their original transition
        for obs, a, reward, _irr, age, _e in results:
            if a == B and age > 0:
                g = self.pending_blue.pop(id(obs), None)
                pos = self._position(g) if g is not None else None
                if pos is not None:
                    rb.rewards[pos, 0] = reward
        now = self._week_rewards(results)
        steps = self.week_steps
        for t, step in enumerate(steps):
            obs, a = step["obs"], step["a"]
            if a == V:
                r = 0.0
            elif id(obs) in now:
                r = now[id(obs)]
            else:                                         # blue: provisional
                r = self.provisional(obs, a)
                self.pending_blue[id(obs)] = self.added
            last = t == len(steps) - 1
            nxt = steps[t + 1]["obs"] if not last else obs
            rb.add(self._vec(obs)[None, :], self._vec(nxt)[None, :], np.array([a]),
                   np.array([r], dtype=np.float32), np.array([last]), [{}])
            self.added += 1
        self.week_steps = []
        if len(self.adapt.alarm_weeks) > alarms_before and self.adapt_cfg.memory:
            self._truncate(self.alarm_keep_weeks * self.decl_per_week)
        if rb.size() >= self.batch_size:
            self.model.train(gradient_steps=self.gradient_steps, batch_size=self.batch_size)
            polyak_update(self.model.q_net.parameters(), self.model.q_net_target.parameters(), 1.0)
        self._cache = {}
        self.week += 1
        self.adapt.update_prices(self.scores)

    def _truncate(self, keep: int) -> None:
        """Short memory after an alarm: keep only the most recent transitions."""
        rb = self.model.replay_buffer
        n = rb.size()
        keep = min(keep, n)
        if keep >= n:
            return
        order = [(self.added - keep + i - self.base) % self.buffer_size for i in range(keep)]
        for name in ("observations", "next_observations", "actions", "rewards", "dones", "timeouts"):
            arr = getattr(rb, name)
            arr[:keep] = arr[order].copy()
        rb.pos, rb.full = keep, False
        self.base = self.added - keep
        self.pending_blue = {k: g for k, g in self.pending_blue.items() if g >= self.base}


# --------------------------------------------------------------------------- #
class MaskablePPOAgent(_SB3Base):
    name = "ppo"

    def __init__(self, learning_rate: float = 3e-4, gamma: float = 0.9, gae_lambda: float = 0.95,
                 n_steps: int = 2048, batch_size: int = 256, n_epochs: int = 5,
                 ent_coef: float = 0.01, net_arch=(64, 64), reward_signal: str = "realised",
                 capacity_prior: bool = True, adaptation: Optional[dict] = None) -> None:
        super().__init__(adaptation, reward_signal)
        self.capacity_prior = bool(capacity_prior)
        self.lr, self.gamma_rl, self.gae_lambda = float(learning_rate), float(gamma), float(gae_lambda)
        self.n_steps, self.batch_size, self.n_epochs = int(n_steps), int(batch_size), int(n_epochs)
        self.ent_coef, self.net_arch = float(ent_coef), list(net_arch)

    def reset(self, ctx: AgentContext, rng: np.random.Generator) -> None:
        from sb3_contrib import MaskablePPO

        self._setup(ctx, rng)
        self.model = MaskablePPO("MlpPolicy", _spaces_env(self.dim), learning_rate=self.lr,
                                 n_steps=self.n_steps, batch_size=self.batch_size,
                                 n_epochs=self.n_epochs, gamma=self.gamma_rl,
                                 gae_lambda=self.gae_lambda, ent_coef=self.ent_coef,
                                 policy_kwargs={"net_arch": self.net_arch}, seed=self.seed,
                                 device="cpu", verbose=0)
        self.model.set_logger(_quiet_logger())
        self.model.rollout_buffer.reset()
        if self.capacity_prior:
            # start from channel shares that match the capacities (most
            # declarations green) instead of a uniform policy, which spends the
            # whole week's capacity on the first hundred declarations
            import torch
            doc, vis, pca = ctx.capacity_shares
            p = np.array([max(1e-3, 1 - doc - pca), pca, max(1e-3, doc - vis), vis])
            with torch.no_grad():
                self.model.policy.action_net.bias.copy_(torch.as_tensor(np.log(p / p.sum())))

    def _dist(self, obs: Observation, mask: np.ndarray) -> tuple[np.ndarray, float]:
        key = (_key(obs), tuple(bool(m) for m in mask))
        out = self._cache.get(key)
        if out is None:
            import torch
            with torch.no_grad():
                t = torch.as_tensor(self._vec(obs)[None, :])
                dist = self.model.policy.get_distribution(t, action_masks=mask[None, :])
                probs = dist.distribution.probs.numpy()[0].astype(float)
                value = float(self.model.policy.predict_values(t).numpy()[0, 0])
            probs = probs * mask
            out = (probs / probs.sum(), value)
            self._cache[key] = out
        return out

    def act(self, obs: Observation) -> int:
        explored = self.adapt.explore(obs)
        if explored is not None:
            self.adapt.record_choice(obs, explored[0], explored)
            self.week_steps.append({"obs": obs, "a": explored[0], "explored": True})
            return explored[0]
        legal = legal_actions(obs)
        p_legal, _ = self._dist(obs, legal)
        preferred = int(self.rng.choice(4, p=p_legal))       # demand, before capacity
        mask = np.asarray(obs.action_mask, dtype=bool)
        probs, value = self._dist(obs, mask)
        a = preferred if mask[preferred] else int(self.rng.choice(4, p=probs))
        self.adapt.record_choice(obs, preferred, None)
        self.week_steps.append({"obs": obs, "a": a, "explored": False, "mask": mask,
                                "logp": float(np.log(max(probs[a], 1e-12))), "value": value})
        return a

    def end_of_week(self, feedback: Feedback) -> None:
        import torch

        lam = self.adapt.prices.value.copy()                 # prices used this week
        results = self.adapt.end_week(feedback)
        now = self._week_rewards(results)
        steps = [s for s in self.week_steps if not s["explored"]]   # on-policy steps only
        rb = self.model.rollout_buffer
        for t, step in enumerate(steps):
            obs, a = step["obs"], step["a"]
            if a == V:
                r = 0.0
            elif id(obs) in now:
                r = now[id(obs)]
            else:
                r = self.provisional(obs, a)
            r -= float(USAGE[a] @ lam)                        # penalised reward, eq. (17)
            rb.add(self._vec(obs)[None, :], np.array([[a]]), np.array([r], dtype=np.float32),
                   np.array([t == 0]), torch.tensor([step["value"]]),
                   torch.tensor([step["logp"]]), action_masks=step["mask"][None, :])
            if rb.full:
                last = t == len(steps) - 1
                nxt_value = 0.0 if last else steps[t + 1]["value"]
                rb.compute_returns_and_advantage(last_values=torch.tensor([nxt_value]),
                                                 dones=np.array([last]))
                self.model.train()
                rb.reset()
                self._cache = {}
        self.week_steps = []
        self._cache = {}
        self.adapt.update_prices(self.cell_scores)

    def cell_scores(self, obs: Observation) -> np.ndarray:
        """Expected reward per channel from the cell estimates (eq. 20), used to
        price resources when the prices follow the dual rule."""
        s = np.array([0.0] + [self.adapt.estimates.reward(obs.profile, a, default=0.0)
                              for a in (1, 2, 3)]) - self.adapt.cost
        s[V] = 0.0
        return s


def _dummy_obs() -> Observation:
    return Observation(0, 0, 0, 0, (0, 0, 0), (True,) * 4, np.zeros(1))
