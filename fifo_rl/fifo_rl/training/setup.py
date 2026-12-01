"""Building what a run needs from the config: the launcher (fake FIFO or Questa), the campaign
runner of each phase, a new or resumed learning agent, and the player for an evaluation.

Seeds: training campaigns use base seed `seed`, validation seed + VALIDATION_SEED_OFFSET (the same
campaigns at every validation), evaluation seed + EVAL_SEED_OFFSET (unseen campaigns).
"""

from pathlib import Path

import numpy as np

from fifo_rl.agents.a2c import A2CAgent
from fifo_rl.agents.dqn import DQNAgent
from fifo_rl.agents.players import BaselineAgent, GreedyWrapper, SampledPlay
from fifo_rl.agents.random_agent import RandomAgent
from fifo_rl.agents.replay_buffer import ReplayBuffer
from fifo_rl.agents.schedules import make_schedule
from fifo_rl.agents.stub_agent import StubAgent
from fifo_rl.campaign.campaign_runner import CampaignRunner, RunConfig
from fifo_rl.launchers.fake_launcher import FakeLauncher
from fifo_rl.launchers.questa_launcher import QuestaLauncher
from fifo_rl.plan.actions import N_ACTIONS

VALIDATION_SEED_OFFSET = 1000
EVAL_SEED_OFFSET = 2000

# settings a resumed agent keeps from its checkpoint unless the user gives them (see the module doc)
RESUMABLE_KEYS = ("lr", "gamma", "batch_size", "learning_starts", "target_sync", "grad_clip", "buffer_capacity",
                  "eps_schedule", "eps_start", "eps_end", "eps_decay_steps")
FIXED_KEYS = ("hidden", "double")  # the network shape: a resumed agent cannot change them


def make_launcher(kind, cfg):
    """Input: "fake" or "questa", config. Output: the launcher (Questa: compiled once here)."""
    if kind == "fake":
        return FakeLauncher(per_action=cfg["reward_mode"] == "action")
    launcher = QuestaLauncher(cfg["questa_work_dir"], cfg["questa_src_list"], test_name=cfg["questa_test"],
                              top=cfg["questa_top"], questa_bin=cfg["questa_bin"] or "",
                              tool_suffix=cfg["questa_tool_suffix"] or "", timeout_s=cfg["questa_timeout_s"],
                              per_action=cfg["reward_mode"] == "action")
    launcher.compile()
    return launcher


PHASES = ("train", "validation", "eval")


def warmup_phases(cfg):
    """Input: the config. Output: the phases whose campaigns start after a warm-up (warmup_phases)."""
    phases = tuple(cfg.get("warmup_phases") or ())
    bad = [p for p in phases if p not in PHASES]
    if bad:
        raise SystemExit(f"warmup_phases must be among {PHASES}, got {list(phases)}")
    return phases

def make_runner(cfg, launcher, name, seed_offset, phase="eval"):
    """Input: config, launcher, a folder name, the seed offset of this phase, the phase ("train",
           "validation" or "eval": its campaigns start after a warm-up if it is in warmup_phases).
    Output: a CampaignRunner.

    Logic: the fake FIFO reuses one folder per phase; Questa keeps one folder per test, inside its
           work dir (vsim runs there and gets relative paths).
    """
    if isinstance(launcher, QuestaLauncher):
        run_root, keep = launcher.work_dir / "tests" / name, True
    else:
        run_root, keep = Path("runs/campaign/sims") / name, False
    config = RunConfig.from_cfg(cfg, warmup=phase in warmup_phases(cfg), base_seed=cfg["seed"] + seed_offset,
                                run_root=run_root, keep_runs=keep)
    return CampaignRunner(config, launcher)

def resume_agent(path, cfg, state_size, n_actions, explicit=()):
    """Load a saved DQN agent so that training can go on.

    Input:  path, a best.pt / last.pt; cfg, the config of this run; state_size, n_actions, the
            env sizes; explicit, the config keys the user gave (config.explicit_keys).
    Output: the DQNAgent with the saved networks, optimizer and step counters, an empty replay
            buffer and its exploration schedule.
    Logic:  1. the checkpoint must fit this env (no 22-action checkpoints) and keep its network shape
            2. the RESUMABLE_KEYS the user gave replace the saved ones (lr also inside the optimizer)
            3. new buffer, schedule and exploration generator from the merged settings and this seed
    """
    agent = DQNAgent.load(path)
    if (agent.state_dim, agent.n_actions) != (state_size, n_actions):
        raise SystemExit(f"{path} has a {agent.state_dim}-number state and {agent.n_actions} actions, "
                         f"this run needs {state_size} and {n_actions}")
    changed = [k for k in FIXED_KEYS if k in explicit and cfg[k] != agent.cfg[k]]
    if changed:
        raise SystemExit(f"--resume cannot change the network shape ({', '.join(changed)}): "
                         f"the checkpoint has {', '.join(f'{k}={agent.cfg[k]}' for k in changed)}")
    agent.cfg.update({k: cfg[k] for k in RESUMABLE_KEYS if k in explicit})
    for group in agent.optimizer.param_groups:
        group["lr"] = agent.cfg["lr"]
    agent.buffer = ReplayBuffer(agent.cfg["buffer_capacity"], state_size, seed=cfg["seed"])
    agent.epsilon_schedule = make_schedule(agent.cfg)
    agent.rng = np.random.default_rng(cfg["seed"])
    return agent

def make_agent(cls, cfg, state_dim, n_actions):
    """Input: agent class (DQNAgent or StubAgent), config, env sizes. Output: the agent with its own buffer and schedule."""
    buffer = ReplayBuffer(cfg["buffer_capacity"], state_dim, seed=cfg["seed"])
    return cls(state_dim=state_dim, n_actions=n_actions, cfg=cfg, buffer=buffer,
               epsilon_schedule=make_schedule(cfg), seed=cfg["seed"])

def new_agent(agent_cls, cfg, state_size, n_actions):
    """Input: agent class (DQNAgent, A2CAgent or StubAgent), config, env sizes. Output: a new agent.
    Logic:  A2C needs no replay buffer or epsilon schedule (make_agent builds those for the DQN),
            so it gets its own constructor call (Contract F).
    """
    if agent_cls is A2CAgent:
        return A2CAgent(state_size, n_actions, cfg, seed=cfg["seed"])
    return make_agent(agent_cls, cfg, state_size, n_actions)

def eval_agent(kind, checkpoint, cfg, sample=False):
    """Input: agent kind, checkpoint path, config; sample, A2C only: sampled instead of greedy play.
    Output: an agent that plays without learning."""
    if sample and kind != "a2c":
        raise SystemExit("--sample is for --agent a2c (the DQN has no policy to sample from)")
    if kind == "random":
        return RandomAgent(n_actions=N_ACTIONS, seed=cfg["seed"])
    if kind == "baseline":
        return BaselineAgent()
    if kind == "stub":
        return GreedyWrapper(StubAgent(n_actions=N_ACTIONS, seed=cfg["seed"]))
    if checkpoint is None:
        raise SystemExit(f"eval --agent {kind} needs --checkpoint <best.pt>")
    if kind == "a2c":
        agent = A2CAgent.load(checkpoint)
        return SampledPlay(agent, cfg["seed"] + EVAL_SEED_OFFSET) if sample else GreedyWrapper(agent)
    return GreedyWrapper(DQNAgent.load(checkpoint))
