"""Tests for fifo_rl/agents/a2c.py: the legality mask, the two networks, choosing a block, learning."""

import copy

import numpy as np
import pytest
import torch

from fifo_rl.agents.a2c import A2CAgent, legal_mask
from fifo_rl.agents.players import GreedyWrapper
from fifo_rl.campaign.campaign_store import CampaignStore
from fifo_rl.config import load_config
from fifo_rl.plan.actions import ACTION_INDEX, END_TEST_ID, N_ACTIONS
from fifo_rl.plan.state_encoder import StateEncoder
from fifo_rl.plan.stimulus_plan import StimulusPlan


WRITE = ACTION_INDEX["WRITE"]


STATE_DIM = 93


PLAN_MAX_LEN = 10


def a2c_cfg(**overrides):
    """The Contract F settings, small hidden layers so the tests run in milliseconds."""
    return {"gamma": 0.99, "a2c_hidden": [32, 32], "a2c_lr": 7e-4, "a2c_grad_clip": 0.5, "vf_coef": 0.5,
            "ent_coef": 0.01, "gae_lambda": 0.95, "a2c_rollout_tests": 4, "a2c_normalize_adv": True, **overrides}


def make_agent(seed=0, **overrides):
    return A2CAgent(STATE_DIM, N_ACTIONS, a2c_cfg(**overrides), seed=seed)


def real_state(n_blocks):
    """The state the real StateEncoder gives after n_blocks WRITE blocks in the current plan."""
    encoder, store = StateEncoder(PLAN_MAX_LEN), CampaignStore(30)
    plan = StimulusPlan(0, 0, PLAN_MAX_LEN)
    for _ in range(n_blocks):
        plan.add(WRITE, encoder.encode(store, plan))
    return encoder.encode(store, plan)


def same_weights(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


# --- the legality mask --------------------------------------------------------------------------


def test_mask_allows_everything_until_the_plan_is_full():
    for n_blocks in (0, 1, PLAN_MAX_LEN - 1):
        assert legal_mask(real_state(n_blocks), N_ACTIONS).all()


def test_mask_allows_only_end_test_in_a_full_plan():
    mask = legal_mask(real_state(PLAN_MAX_LEN), N_ACTIONS)
    assert mask[END_TEST_ID] and mask.sum() == 1


def test_mask_works_row_by_row_on_a_batch():
    batch = np.stack([real_state(0), real_state(PLAN_MAX_LEN), real_state(3)])
    mask = legal_mask(batch, N_ACTIONS)
    assert mask.shape == (3, N_ACTIONS)
    assert mask[0].all() and mask[2].all() and mask[1].tolist() == [i == END_TEST_ID for i in range(N_ACTIONS)]


# --- the networks -------------------------------------------------------------------------------


def test_name_epsilon_counters_and_shapes():
    agent = make_agent()
    assert agent.name == "a2c" and agent.epsilon == 0.0 and agent.steps == 0 and agent.updates == 0
    batch = np.random.default_rng(0).random((5, STATE_DIM)).astype(np.float32)
    probs = agent.probabilities(batch)
    assert probs.shape == (5, N_ACTIONS) and np.allclose(probs.sum(axis=1), 1.0) and (probs > 0).all()
    assert agent.probabilities(batch[0]).shape == (N_ACTIONS,)
    assert agent.values(batch).shape == (5,) and isinstance(agent.values(batch[0]), float)


def test_full_plan_gives_end_test_probability_1():
    agent = make_agent()
    probs = agent.probabilities(real_state(PLAN_MAX_LEN))
    assert probs[END_TEST_ID] == 1.0 and probs.sum() == 1.0


# --- choosing a block ---------------------------------------------------------------------------


def test_illegal_blocks_are_never_chosen():
    agent = make_agent()
    full = real_state(PLAN_MAX_LEN)
    assert {agent.act(full) for _ in range(200)} == {END_TEST_ID}
    assert agent.act(full, greedy=True) == END_TEST_ID


def test_sampling_tries_every_block():
    agent = make_agent()
    state = real_state(0)
    assert {agent.act(state) for _ in range(2000)} == set(range(N_ACTIONS))


def test_greedy_is_the_most_likely_block_every_time():
    agent = make_agent()
    state = real_state(2)
    best = int(np.argmax(agent.probabilities(state)))
    assert all(agent.act(state, greedy=True) == best for _ in range(20))
    assert GreedyWrapper(agent).act(state) == best        # the wrapper evaluation uses


def test_same_seed_same_agent_other_seed_other_agent():
    a, b, c = make_agent(seed=3), make_agent(seed=3), make_agent(seed=4)
    assert same_weights(a.actor, b.actor) and same_weights(a.critic, b.critic)
    state = real_state(1)
    assert [a.act(state) for _ in range(30)] == [b.act(state) for _ in range(30)]
    assert not same_weights(a.actor, c.actor)


def test_acting_does_not_change_the_networks():
    agent = make_agent()
    before = make_agent()
    for _ in range(50):
        agent.act(real_state(0))
    assert same_weights(agent.actor, before.actor) and same_weights(agent.critic, before.critic)


# --- learning -----------------------------------------------------------------------------------


def observe_test(agent, blocks, reward=0.1, done=False):
    """One finished test as CampaignRunner hands it over: the blocks, then END_TEST."""
    for k, block in enumerate(blocks):
        agent.observe(real_state(k), block, reward, real_state(k + 1), False)
    agent.observe(real_state(len(blocks)), END_TEST_ID, reward, real_state(0), done)


def test_observe_counts_and_learn_waits_for_whole_tests():
    agent = make_agent(a2c_rollout_tests=2)
    agent.observe(real_state(0), WRITE, 0.1, real_state(1), False)
    agent.observe(real_state(1), WRITE, 0.1, real_state(2), False)
    assert agent.steps == 2 and agent.learn() is None             # half a test: never update here
    agent.observe(real_state(2), END_TEST_ID, 0.1, real_state(0), False)
    assert agent.learn() is None and len(agent.rollout) == 3      # 1 test of the 2 needed
    observe_test(agent, [WRITE])
    loss = agent.learn()
    assert isinstance(loss, float) and agent.updates == 1 and len(agent.rollout) == 0
    assert set(agent.last_stats) == {"policy_loss", "value_loss", "entropy", "n_transitions", "ent_coef"}
    assert agent.last_stats["n_transitions"] == 5


def test_campaign_end_updates_at_once():
    agent = make_agent(a2c_rollout_tests=4)
    observe_test(agent, [WRITE, WRITE], done=True)               # 1 test, but the campaign is over
    assert isinstance(agent.learn(), float) and agent.updates == 1


def test_forced_end_test_does_not_move_the_actor():
    """A full plan: PlanBuilder chose END_TEST, not the agent, so only the critic may learn from it."""
    agent = make_agent()
    actor_before, critic_before = copy.deepcopy(agent.actor), copy.deepcopy(agent.critic)
    agent.observe(real_state(PLAN_MAX_LEN), END_TEST_ID, 1.0, real_state(0), True)
    agent.learn()
    assert same_weights(agent.actor, actor_before)
    assert not same_weights(agent.critic, critic_before)


def repeat_one_choice(agent, reward, n_updates):
    """Learn n_updates times from: in state s, WRITE gave `reward`, and the campaign ended."""
    for _ in range(n_updates):
        agent.observe(real_state(0), WRITE, reward, real_state(1), True)
        agent.learn()


def test_a_block_that_did_better_than_expected_becomes_likelier():
    agent = make_agent(a2c_lr=1e-2, ent_coef=0.0)
    before = agent.probabilities(real_state(0))[WRITE]
    repeat_one_choice(agent, reward=1.0, n_updates=30)
    assert agent.probabilities(real_state(0))[WRITE] > before + 0.05


def test_a_block_that_did_worse_than_expected_becomes_rarer():
    agent = make_agent(a2c_lr=1e-2, ent_coef=0.0)
    before = agent.probabilities(real_state(0))[WRITE]
    repeat_one_choice(agent, reward=-1.0, n_updates=30)
    assert agent.probabilities(real_state(0))[WRITE] < before - 0.05


def test_the_critic_learns_what_comes_back():
    agent = make_agent(a2c_lr=1e-2)
    repeat_one_choice(agent, reward=1.0, n_updates=1)
    first = agent.last_stats["value_loss"]
    repeat_one_choice(agent, reward=1.0, n_updates=60)
    assert agent.last_stats["value_loss"] < first / 10
    assert abs(agent.values(real_state(0)) - 1.0) < 0.1          # V(s) -> the reward that came back


def test_entropy_bonus_keeps_the_dice_open():
    """With a big entropy weight the policy stays spread out even when one block keeps paying."""
    greedy, curious = make_agent(a2c_lr=1e-2, ent_coef=0.0), make_agent(a2c_lr=1e-2, ent_coef=1.0)
    repeat_one_choice(greedy, reward=1.0, n_updates=40)
    repeat_one_choice(curious, reward=1.0, n_updates=40)
    assert curious.probabilities(real_state(0))[WRITE] < greedy.probabilities(real_state(0))[WRITE]


def test_learn_computes_the_losses_of_the_formulas():
    """The numbers of one update, rebuilt by hand from the critic's V(s), V(s2) and the policy.

    One test (WRITE, WRITE, END_TEST) that does not end the campaign, so every step needs the value
    of its NEXT state: A, R = compute_gae(r, V(s), V(s2), done); 3 transitions -> no normalization.
    """
    from fifo_rl.agents.rollout_buffer import compute_gae

    agent = make_agent(a2c_rollout_tests=1)
    states = np.stack([real_state(0), real_state(1), real_state(2)])
    next_states = np.stack([real_state(1), real_state(2), real_state(0)])
    actions, rewards = [WRITE, WRITE, END_TEST_ID], [0.3, 0.0, 0.1]
    probs = agent.probabilities(states)
    advantages, returns = compute_gae(rewards, agent.values(states), agent.values(next_states), [0, 0, 0],
                                      gamma=0.99, lam=0.95)
    policy_loss = -np.mean(np.log(probs[np.arange(3), actions]) * advantages)
    value_loss = np.mean((returns - agent.values(states)) ** 2)
    entropy = np.mean(-(probs * np.log(probs)).sum(axis=1))

    for s, a, r, s2 in zip(states, actions, rewards, next_states):
        agent.observe(s, a, r, s2, False)
    loss = agent.learn()
    stats = agent.last_stats
    assert stats["policy_loss"] == pytest.approx(policy_loss, abs=1e-5)
    assert stats["value_loss"] == pytest.approx(value_loss, abs=1e-6)
    assert stats["entropy"] == pytest.approx(entropy, abs=1e-5)
    assert loss == pytest.approx(policy_loss + 0.5 * value_loss - 0.01 * entropy, abs=1e-5)


def test_tiny_and_big_rollouts_give_finite_numbers():
    tiny = make_agent()
    tiny.observe(real_state(0), END_TEST_ID, 0.5, real_state(0), True)    # an empty test, campaign over
    assert np.isfinite(tiny.learn()) and all(np.isfinite(v) for v in tiny.last_stats.values())
    big = make_agent(a2c_rollout_tests=4)
    for _ in range(4):
        observe_test(big, [WRITE, WRITE, WRITE])                          # 16 transitions: normalized
    assert np.isfinite(big.learn()) and big.last_stats["n_transitions"] == 16


def trained_agent(n_updates=3, **overrides):
    """An agent that has already learned a little (so Adam's momentum is not zero)."""
    agent = make_agent(**overrides)
    for _ in range(n_updates):
        observe_test(agent, [WRITE, WRITE], reward=0.3, done=True)
        agent.learn()
    return agent


# --- saving and loading -------------------------------------------------------------------------


def test_save_then_load_gives_the_same_agent(tmp_path):
    agent = trained_agent()
    agent.save(tmp_path / "a2c.pt")
    loaded = A2CAgent.load(tmp_path / "a2c.pt")             # nothing but the file is needed
    batch = np.stack([real_state(k) for k in range(PLAN_MAX_LEN + 1)])
    np.testing.assert_array_equal(loaded.probabilities(batch), agent.probabilities(batch))
    np.testing.assert_array_equal(loaded.values(batch), agent.values(batch))
    assert [loaded.act(s, greedy=True) for s in batch] == [agent.act(s, greedy=True) for s in batch]
    assert (loaded.name, loaded.steps, loaded.updates, loaded.seed) == ("a2c", agent.steps, agent.updates, agent.seed)
    assert loaded.cfg == agent.cfg and len(loaded.rollout) == 0


def test_loaded_agent_keeps_learning_exactly_where_it_stopped(tmp_path):
    """Same next update for the original and the loaded agent: Adam's momentum was saved too."""
    agent = trained_agent()
    agent.save(tmp_path / "a2c.pt")
    loaded = A2CAgent.load(tmp_path / "a2c.pt")
    for a in (agent, loaded):
        observe_test(a, [WRITE, WRITE, WRITE], reward=0.7, done=True)
        assert isinstance(a.learn(), float)
    assert loaded.updates == agent.updates == 4
    assert same_weights(loaded.actor, agent.actor) and same_weights(loaded.critic, agent.critic)


def test_load_refuses_a_dqn_checkpoint(tmp_path):
    from fifo_rl.agents.dqn import DQNAgent
    from fifo_rl.config import load_config

    DQNAgent(STATE_DIM, N_ACTIONS, load_config()).save(tmp_path / "dqn.pt")
    with pytest.raises(ValueError, match="dqn"):
        A2CAgent.load(tmp_path / "dqn.pt")


# --- with the real campaign loop (CampaignRunner + fake FIFO, step-2 reward) ---------------------


def test_trains_and_plays_whole_campaigns_on_the_fake_fifo(tmp_path):
    from fifo_rl.campaign.campaign_runner import CampaignRunner, RunConfig
    from fifo_rl.agents.players import GreedyWrapper
    from fifo_rl.launchers.fake_launcher import FakeLauncher

    config = RunConfig(campaign_budget=5, reward_mode="action", run_root=tmp_path)
    runner = CampaignRunner(config, FakeLauncher(per_action=True))
    agent = A2CAgent(runner.state_size, runner.n_actions, a2c_cfg(a2c_rollout_tests=2), seed=0)
    losses, n_transitions = [], []
    for _ in range(3):
        result = runner.run_campaign(agent, train=True, train_freq=1,
                                     on_test=lambda summary, transitions, test_losses: n_transitions.append(len(transitions)))
        losses += result.losses
        assert len(agent.rollout) == 0                      # every campaign ends with an update (done)
    assert agent.updates == len(losses) >= 3 and all(np.isfinite(losses))
    assert agent.steps == sum(n_transitions)                # every block of every test was observed once
    played = runner.run_campaign(GreedyWrapper(agent))      # evaluation: greedy, no learning
    assert played.tests_used >= 1 and agent.updates == len(losses)


def test_gradient_is_clipped():
    """A huge reward gives a huge gradient; what the optimizer receives is cut to a2c_grad_clip."""
    agent = make_agent(a2c_grad_clip=0.5)
    agent.observe(real_state(0), WRITE, 1e6, real_state(1), True)
    agent.learn()
    grads = [p.grad for p in list(agent.actor.parameters()) + list(agent.critic.parameters())]
    total_norm = torch.norm(torch.stack([torch.norm(g) for g in grads])).item()
    assert total_norm <= 0.5 + 1e-4


# --- entropy decay (ent_coef -> ent_coef_end over ent_decay_campaigns) ---------------------------


def test_ent_coef_is_used_in_the_loss_and_logged():
    a, b = make_agent(seed=1), make_agent(seed=1)
    b.set_ent_coef(0.0)
    for agent in (a, b):
        for t in range(4):
            s = real_state(0)
            agent.observe(s, END_TEST_ID, 0.1 * t, s, False)
    la, lb = a.learn(), b.learn()
    assert a.last_stats["ent_coef"] == 0.01 and b.last_stats["ent_coef"] == 0.0
    assert la == pytest.approx(lb - 0.01 * a.last_stats["entropy"], abs=1e-5)   # only the bonus differs


def test_ent_coef_is_saved_and_negative_refused(tmp_path):
    agent = make_agent()
    agent.set_ent_coef(0.003)
    agent.save(tmp_path / "a.pt")
    assert A2CAgent.load(tmp_path / "a.pt").ent_coef == pytest.approx(0.003)
    with pytest.raises(ValueError):
        agent.set_ent_coef(-0.1)


BASELINE, RAND50 = ACTION_INDEX["BASELINE"], ACTION_INDEX["RAND50"]


RANDOM_IDS = (BASELINE, RAND50)


def curriculum_a2c_cfg(**kw):
    return {"gamma": 0.99, "a2c_hidden": [16, 16], "a2c_lr": 7e-4, "a2c_grad_clip": 0.5, "vf_coef": 0.5,
            "ent_coef": 0.01, "gae_lambda": 0.95, "a2c_rollout_tests": 4, "a2c_normalize_adv": True, **kw}


def state(position=0.0):
    s = np.zeros(STATE_DIM, dtype=np.float32)
    s[-2], s[-1] = position, 1.0
    return s


# ---------- the mask ----------


def test_forbidden_blocks_are_masked_in_every_open_state():
    mask = legal_mask(np.stack([state(0.0), state(0.5), state(1.0)]), N_ACTIONS, forbidden=RANDOM_IDS)
    for row in mask[:2]:
        assert not row[BASELINE] and not row[RAND50] and row.sum() == N_ACTIONS - 2
    assert mask[2].tolist() == [i == END_TEST_ID for i in range(N_ACTIONS)]      # full plan: only END_TEST


def test_nothing_forbidden_is_the_old_mask():
    states = np.stack([state(0.0), state(1.0)])
    assert (legal_mask(states, N_ACTIONS, forbidden=()) == legal_mask(states, N_ACTIONS)).all()


def test_end_test_can_never_be_forbidden():
    with pytest.raises(ValueError, match="END_TEST"):
        legal_mask(state(), N_ACTIONS, forbidden=(END_TEST_ID,))
    with pytest.raises(ValueError, match="END_TEST"):
        A2CAgent(STATE_DIM, N_ACTIONS, curriculum_a2c_cfg()).set_forbidden((END_TEST_ID,))
    with pytest.raises(ValueError, match="0..8"):
        A2CAgent(STATE_DIM, N_ACTIONS, curriculum_a2c_cfg()).set_forbidden((9,))


# ---------- the agent ----------


def test_forbidden_blocks_get_probability_zero_and_are_never_chosen():
    agent = A2CAgent(STATE_DIM, N_ACTIONS, curriculum_a2c_cfg(), seed=1)
    agent.set_forbidden(RANDOM_IDS)
    probs = agent.probabilities(state())
    assert probs[BASELINE] == 0.0 and probs[RAND50] == 0.0 and probs.sum() == pytest.approx(1.0)
    picks = {agent.act(state()) for _ in range(2000)}
    assert not picks & set(RANDOM_IDS) and len(picks) == N_ACTIONS - 2
    agent.set_forbidden(())
    assert agent.probabilities(state())[BASELINE] > 0


def test_learning_with_forbidden_blocks_leaves_their_scores_untouched():
    """Masked blocks get no gradient through their own output weights (the last layer's rows)."""
    agent = A2CAgent(STATE_DIM, N_ACTIONS, curriculum_a2c_cfg(ent_coef=0.0), seed=2)
    agent.set_forbidden(RANDOM_IDS)
    last = list(agent.actor.parameters())[-2]                       # weight of the output layer (9 x hidden)
    before = last.detach().clone()
    rng = np.random.default_rng(0)
    for t in range(12):
        a = END_TEST_ID if t % 3 == 2 else ACTION_INDEX["WRITE"]
        agent.observe(state(t % 3 / 10), a, float(rng.normal()), state(), t == 11)
    assert agent.learn() is not None and np.isfinite(agent.last_stats["policy_loss"])
    changed = (last.detach() - before).abs().sum(dim=1)
    assert changed[BASELINE] == 0 and changed[RAND50] == 0 and changed[ACTION_INDEX["WRITE"]] > 0


def test_checkpoint_keeps_the_forbidden_blocks(tmp_path):
    agent = A2CAgent(STATE_DIM, N_ACTIONS, curriculum_a2c_cfg(), seed=3)
    agent.set_forbidden(RANDOM_IDS)
    agent.save(tmp_path / "a.pt")
    loaded = A2CAgent.load(tmp_path / "a.pt")
    assert loaded.forbidden == tuple(sorted(RANDOM_IDS))
    assert loaded.probabilities(state()) == pytest.approx(agent.probabilities(state()))


def test_checkpoint_from_before_the_curriculum_loads_with_nothing_forbidden(tmp_path):
    agent = A2CAgent(STATE_DIM, N_ACTIONS, curriculum_a2c_cfg(), seed=3)
    agent.save(tmp_path / "a.pt")
    data = torch.load(tmp_path / "a.pt", weights_only=True)
    del data["forbidden"]
    torch.save(data, tmp_path / "old.pt")
    assert A2CAgent.load(tmp_path / "old.pt").forbidden == ()
