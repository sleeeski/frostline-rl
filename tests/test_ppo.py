"""PPO pieces: GAE against hand calculations, rollout bookkeeping, update direction."""
import numpy as np
import torch

from frostline.rl.ppo import OBS_DIM, Agent, collect_rollout, compute_gae, ppo_update
from frostline.rl.vector import VectorThrottleEnv


def test_gae_matches_hand_calculation():
    rewards, values, next_value = torch.ones(3, 1), torch.zeros(3, 1), torch.zeros(1)
    adv, ret = compute_gae(rewards, values, torch.zeros(3, 1), next_value, gamma=0.5, lam=1.0)
    assert torch.allclose(adv.flatten(), torch.tensor([1.75, 1.5, 1.0]))
    assert torch.allclose(ret, adv + values)
    # the race ends after step 1: step 2 belongs to a new race and must not leak back
    dones = torch.tensor([[0.0], [1.0], [0.0]])
    adv, _ = compute_gae(rewards, values, dones, next_value, gamma=0.5, lam=1.0)
    assert torch.allclose(adv.flatten(), torch.tensor([1.5, 1.0, 1.0]))


def test_gae_bootstraps_from_next_value():
    adv, _ = compute_gae(torch.zeros(1, 2), torch.zeros(1, 2), torch.zeros(1, 2),
                         torch.tensor([2.0, 4.0]), gamma=0.5, lam=0.95)
    assert torch.allclose(adv[0], torch.tensor([1.0, 2.0]))


def test_rollout_shapes_and_continuation():
    torch.manual_seed(0)
    agent, envs = Agent(), VectorThrottleEnv(2, seed=0)
    obs = envs.reset()
    out = collect_rollout(agent, envs, obs, 16, 0.99)
    obs_buf, actions, log_probs, values, rewards, dones, next_obs, episodes = out
    assert obs_buf.shape == (16, 2, OBS_DIM)
    assert actions.shape == log_probs.shape == values.shape == rewards.shape == dones.shape == (16, 2)
    assert actions.dtype == torch.long and episodes == []
    obs_buf2 = collect_rollout(agent, envs, next_obs, 4, 0.99)[0]
    assert torch.equal(obs_buf2[0], torch.as_tensor(next_obs))     # the races carry on


class _TruncatingEnvs:
    """Two envs; env 1 hits the time limit on the first step."""
    num_envs = 2

    def step(self, actions):
        obs = np.zeros((2, OBS_DIM), np.float32)
        final = np.full_like(obs, np.nan)
        final[1] = 0.5
        return (obs, np.array([1.0, 1.0]), np.array([False, False]), np.array([False, True]),
                {"final_obs": final, "episodes": [{"return": 1.0, "finished": False}]})


def test_truncation_bootstraps_from_final_obs():
    torch.manual_seed(0)
    agent = Agent()
    rewards, dones = collect_rollout(agent, _TruncatingEnvs(), np.zeros((2, OBS_DIM), np.float32), 1, 0.9)[4:6]
    with torch.no_grad():
        v_final = agent.get_value(torch.full((1, OBS_DIM), 0.5))[0]
    assert rewards[0, 0] == 1.0
    assert torch.isclose(rewards[0, 1], 1.0 + 0.9 * v_final)
    assert dones[0].tolist() == [0.0, 1.0]


def test_update_moves_probabilities_toward_advantage():
    torch.manual_seed(0)
    agent, envs = Agent(), VectorThrottleEnv(4, seed=0)
    obs_buf, actions, log_probs, values, rewards, dones, obs, _ = collect_rollout(
        agent, envs, envs.reset(), 256, 0.99)
    with torch.no_grad():
        next_value = agent.get_value(torch.as_tensor(obs))
    adv, ret = compute_gae(rewards, values, dones, next_value, 0.99, 0.95)
    b_obs, b_act = obs_buf.reshape(-1, OBS_DIM), actions.reshape(-1)
    b_adv = adv.reshape(-1)
    with torch.no_grad():
        before = agent.get_action(b_obs, b_act)[1]
    stats = ppo_update(agent, torch.optim.Adam(agent.parameters(), lr=3e-4),
                       b_obs, b_act, log_probs.reshape(-1), b_adv, ret.reshape(-1))
    with torch.no_grad():
        after = agent.get_action(b_obs, b_act)[1]
    pos, neg = b_adv > 0, b_adv < 0
    assert after[pos].mean() > before[pos].mean()
    assert after[neg].mean() < before[neg].mean()
    assert set(stats) == {"approx_kl", "clip_frac", "value_loss", "entropy", "grad_norm"}
    assert stats["grad_norm"] > 0
    assert 0 <= stats["approx_kl"] < 0.1


def test_policy_wrapper_is_deterministic(tmp_path):
    from frostline.rl.ppo import PPOPolicy
    torch.manual_seed(0)
    torch.save(Agent().state_dict(), tmp_path / "agent.pt")
    obs = np.zeros(OBS_DIM, np.float32)
    greedy = PPOPolicy.load(tmp_path / "agent.pt")
    assert greedy.act(obs) in (0, 1, 2) and len({greedy.act(obs) for _ in range(5)}) == 1
    sampled = PPOPolicy.load(tmp_path / "agent.pt", greedy=False, seed=3)
    runs = []
    for _ in range(2):
        sampled.reset()
        runs.append([sampled.act(obs) for _ in range(30)])
    assert runs[0] == runs[1] and len(set(runs[0])) > 1


def test_recorded_policy_run_plays_back_in_the_game_session(tmp_path):
    """frostline play/run --driver ppo: the policy races in its throttle env, the game replays it."""
    import json

    from frostline.app import Playback, Session
    from frostline.rl.ppo import record_policy_run
    from frostline.scenario import load_scenario
    torch.manual_seed(0)
    torch.save(Agent().state_dict(), tmp_path / "agent.pt")
    (tmp_path / "config.json").write_text(json.dumps({"memory": "masked"}))
    scenario = load_scenario("dry", 3)
    rec, tables, memory = record_policy_run(tmp_path / "agent.pt", scenario, 3)
    assert memory == "masked" and rec.driver.startswith("PPO (learned)")
    session = Session(scenario, 3, None, Playback(rec.actions), name=rec.driver, replay=True)
    while not session.done:
        session.tick((0.0, 0.0))
    assert session.world.snapshot.elapsed_ticks == rec.snapshots[-1].elapsed_ticks
    assert session.world.snapshot.progress == rec.snapshots[-1].progress


def test_update_refuses_stale_log_probs():
    """The ratio-is-one check catches a rollout that does not match the network being updated."""
    import pytest
    torch.manual_seed(0)
    agent = Agent()
    obs = torch.zeros(256, OBS_DIM)
    actions = torch.zeros(256, dtype=torch.long)
    with torch.no_grad():
        good = agent.get_action(obs, actions)[1]
    opt = torch.optim.Adam(agent.parameters(), lr=3e-4)
    ppo_update(agent, opt, obs, actions, good, torch.randn(256), torch.zeros(256), epochs=1)
    with pytest.raises(RuntimeError, match="ratio"):
        ppo_update(agent, opt, obs, actions, good - 0.5, torch.randn(256), torch.zeros(256), epochs=1)


def test_get_action_is_bit_identical_to_categorical():
    """Agent.get_action may avoid building a distribution object for speed, but it must give
    exactly what torch.distributions.Categorical gives: samples, log-probs, entropy, gradients."""
    from torch.distributions import Categorical
    torch.manual_seed(0)
    agent, x = Agent(), torch.randn(64, OBS_DIM)
    torch.manual_seed(7)
    a, lp, ent, _ = agent.get_action(x)
    torch.manual_seed(7)
    dist = Categorical(logits=agent.actor(x))
    ref = dist.sample()
    assert torch.equal(a, ref)
    assert torch.equal(lp, dist.log_prob(ref)) and torch.equal(ent, dist.entropy())

    def grads(score):
        agent.zero_grad()
        score().backward()
        return [p.grad.clone() for p in agent.actor.parameters()]

    def ours():
        _, lp, ent, _ = agent.get_action(x, ref)
        return lp.sum() - 0.01 * ent.sum()

    def theirs():
        d = Categorical(logits=agent.actor(x))
        return d.log_prob(ref).sum() - 0.01 * d.entropy().sum()
    assert all(torch.equal(g, h) for g, h in zip(grads(ours), grads(theirs)))
