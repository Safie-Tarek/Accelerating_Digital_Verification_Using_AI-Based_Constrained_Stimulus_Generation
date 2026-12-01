"""Tests for fifo_rl/agents/dqn.py: acting, learning, the DQN / DDQN target, saving and loading."""

import numpy as np
import pytest
import torch

from fifo_rl.agents.dqn import DQNAgent
from fifo_rl.agents.replay_buffer import ReplayBuffer
from fifo_rl.agents.schedules import LinearEpsilon
from fifo_rl.config import load_config
from fifo_rl.plan.actions import ACTION_INDEX, END_TEST_ID


def small_cfg(**overrides):
    """The default config with small numbers, so the tests run in milliseconds."""
    return load_config(overrides={"learning_starts": 8, "batch_size": 8, "target_sync": 1000, **overrides})


def filled_buffer(n=32, state_dim=87, n_actions=22, seed=0):
    """A buffer holding n random transitions."""
    rng = np.random.default_rng(seed)
    buf = ReplayBuffer(100, state_dim, seed=seed)
    for _ in range(n):
        buf.push(rng.random(state_dim), int(rng.integers(n_actions)), rng.random(), rng.random(state_dim), 0.0)
    return buf


def same_weights(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


# --- acting -------------------------------------------------------------------------------------


def test_scores_and_action_shapes():
    agent = DQNAgent(87, 22, small_cfg())
    assert agent.q_values(np.zeros(87)).shape == (22,)
    assert agent.q_values(np.zeros((5, 87))).shape == (5, 22)
    action = agent.act(np.zeros(87, dtype=np.float32))
    assert isinstance(action, int) and 0 <= action < 22


def test_name_follows_double():
    assert DQNAgent(87, 22, small_cfg(double=True)).name == "ddqn"
    assert DQNAgent(87, 22, small_cfg(double=False)).name == "dqn"


def test_greedy_picks_the_best_score_and_never_explores():
    """Even with epsilon = 1 (always explore), greedy=True always takes the highest score."""
    always_explore = LinearEpsilon(1.0, 1.0, 1)
    agent = DQNAgent(87, 22, small_cfg(), epsilon_schedule=always_explore)
    state = np.random.default_rng(0).random(87).astype(np.float32)
    best = int(np.argmax(agent.q_values(state)))
    assert {agent.act(state, greedy=True) for _ in range(200)} == {best}


def test_epsilon_1_explores_every_action():
    agent = DQNAgent(87, 22, small_cfg(), epsilon_schedule=LinearEpsilon(1.0, 1.0, 1))
    picks = {agent.act(np.zeros(87, dtype=np.float32)) for _ in range(2000)}
    assert picks == set(range(22))


def test_epsilon_follows_the_schedule_and_is_0_without_one():
    agent = DQNAgent(87, 22, small_cfg(), buffer=filled_buffer(0), epsilon_schedule=LinearEpsilon(1.0, 0.0, 10))
    assert agent.epsilon == 1.0
    for _ in range(5):
        agent.observe(np.zeros(87), 0, 0.0, np.zeros(87), False)
    assert agent.steps == 5 and agent.epsilon == pytest.approx(0.5)
    assert DQNAgent(87, 22, small_cfg()).epsilon == 0.0


def test_observe_stores_the_turn():
    buf = ReplayBuffer(10, 87)
    agent = DQNAgent(87, 22, small_cfg(), buffer=buf)
    agent.observe(np.ones(87), 3, 0.5, np.zeros(87), True)
    assert len(buf) == 1 and agent.steps == 1
    batch = buf.sample(1)
    assert batch.actions[0] == 3 and batch.rewards[0] == 0.5 and batch.dones[0] == 1.0


def test_same_seed_same_agent():
    a, b = DQNAgent(87, 22, small_cfg(), seed=4), DQNAgent(87, 22, small_cfg(), seed=4)
    assert same_weights(a.online, b.online)
    c = DQNAgent(87, 22, small_cfg(), seed=5)
    assert not same_weights(a.online, c.online)


# --- the learning target: DQN vs DDQN, worked out by hand ---------------------------------------


def hand_set_agent(double):
    """2 numbers in, 2 actions out, no hidden layer, weights chosen by hand.

    For the next state s' = [1, 0]:
        online scores = [1, 2]  -> the online net's best next action is 1
        target scores = [5, 3]  -> the target net's best score is 5 (action 0)
    """
    agent = DQNAgent(2, 2, small_cfg(hidden=[], double=double))
    with torch.no_grad():
        agent.online.layers[0].weight.copy_(torch.tensor([[1.0, 0.0], [2.0, 0.0]]))
        agent.online.layers[0].bias.zero_()
        agent.target.layers[0].weight.copy_(torch.tensor([[5.0, 0.0], [3.0, 0.0]]))
        agent.target.layers[0].bias.zero_()
    return agent


def test_dqn_and_ddqn_targets_by_hand():
    r, s2 = torch.tensor([1.0]), torch.tensor([[1.0, 0.0]])
    not_done, done = torch.tensor([0.0]), torch.tensor([1.0])
    gamma = small_cfg()["gamma"]  # 0.9

    # DQN: the target net picks and scores the next action -> max(5, 3) = 5
    y = hand_set_agent(double=False).td_target(r, s2, not_done)
    assert y.item() == pytest.approx(1 + gamma * 5)  # 5.5

    # DDQN: the online net picks action 1, the target net scores it -> 3
    y = hand_set_agent(double=True).td_target(r, s2, not_done)
    assert y.item() == pytest.approx(1 + gamma * 3)  # 3.7

    # Last turn of an episode: no next state, the target is just the reward
    for double in (False, True):
        assert hand_set_agent(double).td_target(r, s2, done).item() == pytest.approx(1.0)


# --- learning ------------------------------------------------------------------------------------


def test_no_learning_before_learning_starts():
    buf = ReplayBuffer(100, 87)
    agent = DQNAgent(87, 22, small_cfg(learning_starts=10), buffer=buf)
    for i in range(10):
        assert agent.learn() is None
        agent.observe(np.zeros(87), 0, 0.0, np.zeros(87), False)
    assert isinstance(agent.learn(), float)
    assert agent.updates == 1
    assert DQNAgent(87, 22, small_cfg()).learn() is None  # no buffer at all


def test_target_net_is_copied_every_target_sync_steps():
    agent = DQNAgent(87, 22, small_cfg(target_sync=3), buffer=filled_buffer())
    assert same_weights(agent.online, agent.target)
    agent.learn()
    agent.learn()
    assert not same_weights(agent.online, agent.target)  # online moved, target still old
    agent.learn()
    assert same_weights(agent.online, agent.target)      # 3rd gradient step: copied
    agent.learn()
    assert not same_weights(agent.online, agent.target)


def test_loss_falls_on_a_fixed_batch():
    """The same 8 finished turns over and over: the network must learn to predict their rewards."""
    buf = ReplayBuffer(8, 87, seed=0)
    rng = np.random.default_rng(1)
    for _ in range(8):
        buf.push(rng.random(87), int(rng.integers(22)), rng.random(), rng.random(87), 1.0)
    agent = DQNAgent(87, 22, small_cfg(), buffer=buf)
    losses = [agent.learn() for _ in range(300)]
    assert np.mean(losses[-20:]) < 0.1 * np.mean(losses[:20])


def test_learn_only_changes_the_online_net():
    agent = DQNAgent(87, 22, small_cfg(), buffer=filled_buffer())
    before = {k: v.clone() for k, v in agent.target.state_dict().items()}
    agent.learn()
    assert all(torch.equal(before[k], v) for k, v in agent.target.state_dict().items())
    assert not same_weights(agent.online, agent.target)


# --- saving and loading --------------------------------------------------------------------------


def test_save_then_load_gives_the_same_agent(tmp_path):
    agent = DQNAgent(87, 22, small_cfg(double=False), buffer=filled_buffer(), seed=3)
    for _ in range(5):
        agent.observe(np.zeros(87), 1, 0.1, np.zeros(87), False)
        agent.learn()
    agent.save(tmp_path / "agent.pt")

    loaded = DQNAgent.load(tmp_path / "agent.pt")  # no cfg, buffer or schedule needed
    states = np.random.default_rng(0).random((4, 87)).astype(np.float32)
    assert np.array_equal(loaded.q_values(states), agent.q_values(states))
    assert same_weights(loaded.target, agent.target)
    assert (loaded.name, loaded.steps, loaded.updates, loaded.seed) == ("dqn", agent.steps, agent.updates, 3)
    assert loaded.epsilon == 0.0  # a loaded agent only plays


def test_loaded_agent_can_keep_learning(tmp_path):
    agent = DQNAgent(87, 22, small_cfg(), buffer=filled_buffer())
    agent.learn()
    agent.save(tmp_path / "agent.pt")
    loaded = DQNAgent.load(tmp_path / "agent.pt", buffer=filled_buffer(), epsilon_schedule=LinearEpsilon(1, 0.05, 10))
    assert isinstance(loaded.learn(), float) and loaded.updates == 2


# ---------- BASELINE is not one of the agent's actions (default, 2026-11-30) ----------


def test_dqn_forbidden_action_is_never_the_learning_targets_next_action():
    """The next-state action in the DDQN / DQN target skips forbidden actions, even when their
    (never trained) score is the highest."""
    import torch
    from fifo_rl.agents.dqn import DQNAgent
    for double in (True, False):
        agent = DQNAgent(4, 3, load_config(overrides={"hidden": [8], "double": double, "gamma": 1.0}), seed=0)
        with torch.no_grad():                         # scores: action 0 -> 100 (forbidden), 1 -> 1, 2 -> 0
            for net in (agent.online, agent.target):
                last = net.layers[-1]
                last.weight.zero_()
                last.bias.copy_(torch.tensor([100.0, 1.0, 0.0]))
        agent.set_forbidden((0,))
        y = agent.td_target(torch.zeros(2), torch.zeros(2, 4), torch.zeros(2))
        assert torch.allclose(y, torch.ones(2))      # value of action 1, not the forbidden 100
        agent.set_forbidden(())
        assert torch.allclose(agent.td_target(torch.zeros(1), torch.zeros(1, 4), torch.zeros(1)),
                              torch.tensor([100.0]))


def test_dqn_exploration_without_forbidden_blocks_is_unchanged():
    """No forbidden blocks: the same seed gives exactly the same random actions as before."""
    from fifo_rl.agents.dqn import DQNAgent
    from fifo_rl.agents.schedules import make_schedule
    cfg = load_config(overrides={"eps_start": 1.0, "eps_end": 1.0})
    a = DQNAgent(93, 9, cfg, epsilon_schedule=make_schedule(cfg), seed=3)
    expected = np.random.default_rng(3)
    for _ in range(30):
        expected.random()
        assert a.act(np.zeros(93, np.float32)) == int(expected.integers(9))


def test_dqn_checkpoint_keeps_the_forbidden_blocks(tmp_path):
    from fifo_rl.agents.dqn import DQNAgent
    agent = DQNAgent(93, 9, load_config(), seed=0)
    agent.set_forbidden((ACTION_INDEX["BASELINE"], ACTION_INDEX["RAND50"]))
    agent.save(tmp_path / "a.pt")
    assert DQNAgent.load(tmp_path / "a.pt").forbidden == tuple(sorted((ACTION_INDEX["BASELINE"], ACTION_INDEX["RAND50"])))
    with pytest.raises(ValueError, match="END_TEST"):
        agent.set_forbidden((END_TEST_ID,))
