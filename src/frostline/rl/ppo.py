"""PPO for the throttle-only environment, written by hand to learn PyTorch.

The pieces, in the order one training iteration uses them:
    Agent            actor (3 action scores) and critic (value), two separate MLPs
    collect_rollout  drive the vector env for num_steps and record everything
    compute_gae      advantages and critic targets, walking backwards through time
    ppo_update       clipped policy loss + value loss - entropy bonus, minibatch epochs

The training loop lives in scripts/train_ppo.py.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from frostline.rl.throttle import DEMANDS, OBS_NAMES

OBS_DIM = len(OBS_NAMES)        # 23
ACTION_DIM = len(DEMANDS)       # 3: brake, coast, accelerate


def mlp(n_in: int, n_out: int, hidden: int = 64) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(n_in, hidden), nn.Tanh(),
        nn.Linear(hidden, hidden), nn.Tanh(),
        nn.Linear(hidden, n_out),
    )


class Agent(nn.Module):
    """Policy (actor) and value function (critic). They share no weights."""

    def __init__(self, obs_dim: int = OBS_DIM, action_dim: int = ACTION_DIM, hidden: int = 64):
        super().__init__()
        self.actor = mlp(obs_dim, action_dim, hidden)
        self.critic = mlp(obs_dim, 1, hidden)

    def get_value(self, x):
        """(batch, obs_dim) -> (batch,): expected discounted reward still to come."""
        return self.critic(x).squeeze(-1)

    def get_action(self, x, action=None):
        """Sample an action, or re-score a given one.

        Returns (action, log_prob, entropy, value), each of shape (batch,).

        The same operations as torch.distributions.Categorical(logits=...), written out:
        building the distribution object cost half the time of a rollout step. Samples,
        log-probabilities, entropies and gradients are bit-identical to it (tested).
        """
        logits = self.actor(x)
        logits = logits - logits.logsumexp(dim=-1, keepdim=True)        # normalised log-probs
        probs = None
        if action is None:
            probs = F.softmax(logits, dim=-1)
            action = torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1, True).T.reshape(probs.shape[:-1])
        log_prob = logits.gather(-1, action.long().unsqueeze(-1)).squeeze(-1)
        clamped = logits.clamp(min=torch.finfo(logits.dtype).min)
        if probs is None:       # created here, after the clamp, as Categorical does: the order in
            probs = F.softmax(logits, dim=-1)   # which autograd sums gradients changes the last bits
        entropy = -(clamped * probs).sum(-1)
        return action, log_prob, entropy, self.get_value(x)


def collect_rollout(agent, envs, obs, num_steps: int, gamma: float):
    """Drive every env for num_steps decisions with the current policy.

    obs is where the cars are now; the returned obs is where they are afterwards, so races carry
    over from one rollout to the next. Row t of each buffer is one decision: what was seen, what
    was chosen, what it earned and whether the race ended after it.

    Truncated races (time limit) still had a future, so gamma * V(final_obs) is folded into the
    reward of their last step; done then cuts the chain as for a finished race.

    Returns (obs_buf, actions, log_probs, values, rewards, dones, obs, episodes), where episodes
    lists the summaries of races that ended during the rollout.
    """
    num_envs, obs_dim = envs.num_envs, obs.shape[-1]
    obs_buf = torch.zeros(num_steps, num_envs, obs_dim)
    actions = torch.zeros(num_steps, num_envs, dtype=torch.long)
    log_probs = torch.zeros(num_steps, num_envs)
    values = torch.zeros(num_steps, num_envs)
    rewards = torch.zeros(num_steps, num_envs)
    dones = torch.zeros(num_steps, num_envs)
    episodes = []

    for t in range(num_steps):
        obs_t = torch.as_tensor(obs)
        with torch.inference_mode():
            action, log_prob, _, value = agent.get_action(obs_t)
        obs_buf[t] = obs_t
        actions[t] = action
        log_probs[t] = log_prob
        values[t] = value

        obs, reward, terminated, truncated, info = envs.step(action.numpy())

        rewards[t] = torch.as_tensor(reward, dtype=torch.float32)
        if truncated.any():
            final = torch.as_tensor(info["final_obs"][truncated])
            with torch.inference_mode():
                rewards[t, truncated] += gamma * agent.get_value(final)
        dones[t] = torch.as_tensor(terminated | truncated, dtype=torch.float32)
        episodes.extend(info["episodes"])

    return obs_buf, actions, log_probs, values, rewards, dones, obs, episodes


def compute_gae(rewards, values, dones, next_value, gamma: float, lam: float):
    """Generalised advantage estimation over a (T, num_envs) rollout.

    next_value is V of the obs after the last step, one per env. Returns (advantages, returns);
    returns = advantages + values are the critic's targets.
    """
    advantages = torch.zeros_like(rewards)
    last = 0
    T = rewards.shape[0]
    for t in reversed(range(T)):
        next_v = next_value if t == T - 1 else values[t + 1]
        not_done = 1 - dones[t]
        delta = rewards[t] + gamma * next_v * not_done - values[t]
        last = delta + gamma * lam * not_done * last
        advantages[t] = last
    return advantages, advantages + values


def ppo_update(agent, optimizer, b_obs, b_actions, b_log_probs, b_advantages, b_returns, *,
               epochs: int = 4, minibatch_size: int = 256, clip: float = 0.2,
               vf_coef: float = 0.5, ent_coef: float = 0.01, max_grad_norm: float = 0.5) -> dict:
    """Clipped PPO update on a flattened rollout (n samples).

    Sanity checks, raised as errors: the policy ratio is 1 on the first minibatch (before
    any step), and every gradient norm is finite. Returns diagnostics averaged over every minibatch
    of every epoch: approx_kl, clip_frac, value_loss, entropy, grad_norm (before clipping).
    """
    n = b_obs.shape[0]
    totals = {"approx_kl": 0.0, "clip_frac": 0.0, "value_loss": 0.0, "entropy": 0.0, "grad_norm": 0.0}
    steps = 0
    for epoch in range(epochs):
        idx = torch.randperm(n)
        for k in range(n // minibatch_size):
            mb = idx[k * minibatch_size:(k + 1) * minibatch_size]

            _, new_log_prob, entropy, new_value = agent.get_action(b_obs[mb], b_actions[mb])
            log_ratio = new_log_prob - b_log_probs[mb]
            ratio = log_ratio.exp()
            if epoch == 0 and k == 0 and not torch.allclose(ratio, torch.ones_like(ratio), atol=1e-4):
                # nothing has been updated yet: the rollout and the re-scoring must agree
                raise RuntimeError(f"policy ratio before the first update is not 1 "
                                   f"(max |ratio - 1| = {(ratio - 1).abs().max().item():.3g})")

            adv = b_advantages[mb]
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1 - clip, 1 + clip) * adv
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = ((new_value - b_returns[mb]) ** 2).mean()

            loss = policy_loss + vf_coef * value_loss - ent_coef * entropy.mean()
            optimizer.zero_grad()
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
            if not torch.isfinite(grad_norm):
                raise RuntimeError(f"non-finite gradient (norm {grad_norm.item()}) in epoch {epoch}")
            optimizer.step()

            with torch.no_grad():
                totals["approx_kl"] += ((ratio - 1) - log_ratio).mean().item()
                totals["clip_frac"] += ((ratio - 1).abs() > clip).float().mean().item()
                totals["value_loss"] += value_loss.item()
                totals["entropy"] += entropy.mean().item()
                totals["grad_norm"] += grad_norm.item()
            steps += 1
    return {k: v / max(steps, 1) for k, v in totals.items()}


class PPOPolicy:
    """A trained Agent behind the evaluation protocol: reset(), act(obs, snap) -> action index.

    Greedy (most likely action) by default. With greedy=False it samples, from its own seeded
    generator, so evaluation stays deterministic. It reads only the observation; snap is ignored.
    """

    def __init__(self, agent: Agent, name: str = "PPO", greedy: bool = True, seed: int = 0):
        self.agent, self.name, self.greedy, self.seed = agent.eval(), name, greedy, seed
        self._gen = torch.Generator()

    @classmethod
    def load(cls, path, **kwargs) -> "PPOPolicy":
        agent = Agent()
        agent.load_state_dict(torch.load(path, weights_only=True))
        return cls(agent, **kwargs)

    def reset(self) -> None:
        self._gen.manual_seed(self.seed)

    def act(self, obs, snap=None) -> int:
        with torch.no_grad():
            logits = self.agent.actor(torch.as_tensor(obs).unsqueeze(0))[0]
        if self.greedy:
            return int(logits.argmax())
        return int(torch.multinomial(logits.softmax(-1), 1, generator=self._gen))


def load_policy(model, **kwargs) -> tuple[PPOPolicy, str]:
    """A trained agent and the memory mode it was trained with (from config.json beside it)."""
    import json
    from pathlib import Path
    model = Path(model)
    config = model.parent / "config.json"
    memory = json.loads(config.read_text()).get("memory", "on") if config.exists() else "on"
    run = model.parent.name if model.name == "agent.pt" else model.stem
    kwargs.setdefault("name", f"PPO (learned) {memory} {run}")
    return PPOPolicy.load(model, **kwargs), memory


def record_policy_run(model, scenario, seed: int):
    """Race a trained agent in its own throttle environment and record it tick by tick.

    Returns (recording, memory tables, memory mode). The recording replays exactly in the game.
    """
    from .evaluate import run_race
    policy, memory = load_policy(model)
    _, rec, tables = run_race(policy, scenario, seed, memory, record=True)
    return rec, tables, memory
