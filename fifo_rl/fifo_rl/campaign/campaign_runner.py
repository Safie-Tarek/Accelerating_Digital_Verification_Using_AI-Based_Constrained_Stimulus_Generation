"""The conductor of the plan-based design: runs tests until the campaign ends.

    runner = CampaignRunner(RunConfig.from_cfg(cfg), FakeLauncher())
    agent  = DQNAgent(runner.state_size, runner.n_actions, cfg, buffer, schedule)   # unchanged agent
    result = runner.run_campaign(agent, train=True, train_freq=cfg["train_freq"])

One test (run_one_test):
    1. PlanBuilder asks the agent for blocks until END_TEST          -> StimulusPlan
    2. TextPlanWriter writes it                                       -> run_dir/plan.txt
    3. the launcher simulates it (fake FIFO or Questa)                -> RunOutput
    4. ResultParser: did it pass?   report_parser: which bins?        -> RunResult, bool[64]
    5. RewardAttributor: one reward per planned action                -> AttributionResult
       (reward_mode "test" = step 1: the test's coverage reward on END_TEST; "action" = step 2:
       every block gets the bins it was first to hit, from the report's act_<idx> instances)
    6. CampaignStore.commit: the campaign's coverage grows
    7. TrajectoryBuilder: one transition per planned action (next state of END_TEST = the first
       state of the next test, encoded after step 6)
When training, every transition goes to agent.observe() and agent.learn() runs every train_freq
transitions - the same calls scripts/train.py makes, so DQNAgent needs no change.

Varied start coverage (warmup_max_blocks > 0): reset() first simulates a warm-up test of 0 to
warmup_max_blocks blocks, each drawn at random from warmup_blocks, and the campaign starts with its
bins already covered. The warm-up is not a test: it uses none of the budget, gives no reward and no
transition, and its cycles are not counted. It puts the agent in many different situations ("these
bins are already done, what now?") instead of always the empty start, so it learns to use the
coverage it is given. scripts/run_campaign.py turns it on per phase (warmup_phases). A warm-up that
would cover all 64 bins is dropped (that campaign starts empty).
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from fifo_rl.campaign.campaign_store import CampaignStore, TestSummary
from fifo_rl.campaign.reward_attributor import ActionRewardAttributor, RewardAttributor
from fifo_rl.campaign.trajectory_builder import TrajectoryBuilder
from fifo_rl.launchers.base import SimulationError
from fifo_rl.plan.actions import ACTION_INDEX, END_TEST_ID, N_ACTIONS
from fifo_rl.plan.plan_builder import PlanBuilder
from fifo_rl.plan.plan_file import TextPlanWriter
from fifo_rl.plan.state_encoder import StateEncoder
from fifo_rl.plan.stimulus_plan import StimulusPlan
from fifo_rl.questa.report_parser import hits_per_action, hits_vector
from fifo_rl.questa.result_parser import ResultParser
from fifo_rl.reward import RewardConfig

WARMUP_SEED_KEY = 1_000_003   # warm-up draws come from (base_seed, campaign, this): never a test number


def warmup_block_ids(cfg):
    """Input: the config. Output: the block ids a warm-up draws from (warmup_blocks).
    Logic:  every name must be a block (not END_TEST); an empty list is an error when warm-ups are on."""
    names = cfg.get("warmup_blocks") or []
    bad = [n for n in names if n not in ACTION_INDEX or n == "END_TEST"]
    if bad or (cfg.get("warmup_max_blocks", 0) and not names):
        raise ValueError(f"warmup_blocks must name blocks (not END_TEST), got {names}")
    return tuple(ACTION_INDEX[n] for n in names)


def random_block_costs(cfg):
    """Input: the config dict. Output: dict block id -> random_block_cost for every block named in
    random_blocks (cost 0.0 when the cost is off: the blocks are still known, for the logs).
    Logic: an unknown block name is an error (a typo would otherwise silently charge nothing).
    """
    names = cfg.get("random_blocks") or []
    unknown = [n for n in names if n not in ACTION_INDEX]
    if unknown:
        raise ValueError(f"random_blocks: unknown block(s) {unknown}; known: {sorted(ACTION_INDEX)}")
    return {ACTION_INDEX[n]: float(cfg.get("random_block_cost", 0.0)) for n in names}


@dataclass(frozen=True)
class RunConfig:
    campaign_budget: int = 30          # tests per campaign (= one DQN episode)
    plan_max_len: int = 10             # blocks per plan before END_TEST is added
    n_history: int = 3                 # last blocks shown in the state
    cycle_cost: float = 0.0            # bins charged per simulated cycle
    block_costs: dict = field(default_factory=dict)   # block id -> bins charged per use (the random blocks)
    base_seed: int = 0                 # every test's seed comes from (base_seed, campaign, test)
    run_root: Path = field(default=Path("runs/campaign/sims"))
    keep_runs: bool = False            # True: one folder per test; False: one folder reused
    stop_on_failure: bool = True       # a failed test (UVM error, assertion) stops the campaign
    reward_mode: str = "test"          # "test" (step 1) or "action" (step 2, needs act_<idx> in the report)
    warmup_max_blocks: int = 0         # warm-up of 0..this many blocks before each campaign (0 = off)
    warmup_blocks: tuple = ()          # block ids the warm-up draws from

    @classmethod
    def from_cfg(cls, cfg, warmup=False, **overrides):
        """Input: the config dict (configs/default.yaml keys); warmup, True for a phase that starts
               its campaigns after a warm-up (scripts/run_campaign.py: warmup_phases); overrides.
        Output: a RunConfig.
        """
        values = dict(campaign_budget=cfg["campaign_budget"], plan_max_len=cfg["plan_max_len"],
                      n_history=cfg["plan_history"], cycle_cost=cfg["cycle_cost"], base_seed=cfg["seed"],
                      reward_mode=cfg.get("reward_mode", "test"), block_costs=random_block_costs(cfg),
                      warmup_max_blocks=int(cfg.get("warmup_max_blocks", 0)) if warmup else 0,
                      warmup_blocks=warmup_block_ids(cfg))
        values.update(overrides)
        return cls(**values)

    def seed_for(self, campaign, test_no):
        """Input: campaign and test numbers. Output: a 32-bit seed usable as -sv_seed.
        Logic:  numpy's SeedSequence mixes (base seed, campaign, test): every test differs and the
                same base seed replays the same seeds.
        """
        return int(np.random.SeedSequence([self.base_seed, campaign, test_no]).generate_state(1)[0])


@dataclass(eq=False)
class CampaignResult:
    campaign: int
    tests: list            # TestSummary per test
    closed: bool           # 64/64 reached within the budget
    losses: list           # learn() losses (training only; None entries dropped)
    warmup: tuple = ()     # block ids of the warm-up before the first test (() = none)
    start_bins: int = 0    # bins the campaign started with (covered by the warm-up)

    @property
    def tests_used(self):
        return len(self.tests)

    @property
    def final_bins(self):
        return self.tests[-1].total_bins if self.tests else 0

    @property
    def total_cycles(self):
        return sum(t.plan.sim_cycles() for t in self.tests)

    @property
    def wall_time(self):
        return sum(t.output.wall_time for t in self.tests)

    @property
    def episode_return(self):
        return float(sum(sum(t.attribution.rewards) for t in self.tests))


class CampaignRunner:
    def __init__(self, config, launcher, reward=RewardConfig(), result_parser=None):
        """Input:  config, a RunConfig; launcher, a FakeLauncher or QuestaLauncher;
                reward, the RewardConfig; result_parser, a ResultParser (default one).
        Output: nothing; call reset() (run_campaign does) before the first test.
        """
        self.config = config
        self.launcher = launcher
        self.encoder = StateEncoder(config.plan_max_len, config.n_history)
        self.planner = PlanBuilder(self.encoder, config.plan_max_len)
        self.writer = TextPlanWriter()
        self.result_parser = result_parser or ResultParser()
        attributors = {"test": RewardAttributor, "action": ActionRewardAttributor}
        if config.reward_mode not in attributors:
            raise ValueError(f"reward_mode must be 'test' or 'action', got {config.reward_mode!r}")
        if config.warmup_max_blocks < 0:
            raise ValueError(f"warmup_max_blocks must be >= 0, got {config.warmup_max_blocks}")
        if config.warmup_max_blocks and not config.warmup_blocks:
            raise ValueError("warmup_max_blocks > 0 needs warmup_blocks to draw from")
        self.attributor = attributors[config.reward_mode](reward, config.cycle_cost, config.block_costs)
        self.traj_builder = TrajectoryBuilder()
        self.store = CampaignStore(config.campaign_budget)
        self.campaign = -1
        self.warmup = ((), 0)   # (block ids, bins it left covered) of the current campaign

    @property
    def state_size(self):
        """Input: nothing. Output: length of the state vector (93 by default)."""
        return self.encoder.size

    @property
    def n_actions(self):
        """Input: nothing. Output: number of actions (9)."""
        return N_ACTIONS

    def reset(self):
        """Start the next campaign. Input: nothing. Output: its first state.
        Logic: empty coverage, then the warm-up when it is on (see the module doc)."""
        self.campaign += 1
        self.store.reset()
        self.warmup = self._warm_up()
        return self.encoder.encode(self.store)

    def _warm_up(self):
        """Input: nothing. Output: (warm-up block ids, bins it left covered); ((), 0) when off or empty.
        Logic:  one generator from (base_seed, campaign, WARMUP_SEED_KEY) draws the number of blocks
                (0..warmup_max_blocks), each block (uniform over warmup_blocks) and the simulation seed,
                so the same seed replays the same warm-ups; the hits go in with preload() (not a test)."""
        if self.config.warmup_max_blocks == 0:
            return ((), 0)
        rng = np.random.default_rng(np.random.SeedSequence([self.config.base_seed, self.campaign, WARMUP_SEED_KEY]))
        n_blocks = int(rng.integers(0, self.config.warmup_max_blocks + 1))
        blocks = tuple(int(b) for b in rng.choice(self.config.warmup_blocks, size=n_blocks))
        seed = int(rng.integers(0, 2**32))
        if not blocks:
            return ((), 0)
        name = f"c{self.campaign:05d}_warmup" if self.config.keep_runs else "warmup"
        hits = self.simulate_blocks(blocks, seed, name)
        if hits.all():
            return (blocks, 0)   # nothing left to play: start from empty instead
        return (blocks, self.store.preload(hits))

    def simulate_blocks(self, block_ids, seed, name, plan_id=0):
        """Simulate one plan nobody chose (a warm-up): the given blocks, then END_TEST.

        Input:  block_ids (at least one); seed, the simulation seed; name, its folder under run_root;
                plan_id, written in the plan file.
        Output: bool[64], the bins the test hit.
        Logic:  the same checks as a real test (passed, cycles as planned); the campaign is not touched.
        """
        plan = StimulusPlan(plan_id, seed, len(block_ids))
        state = np.zeros(self.state_size, dtype=np.float32)
        for b in block_ids:
            plan.add(b, state)
        plan.add(END_TEST_ID, state, forced=True)
        _, _, report_text = self._simulate(plan, Path(self.config.run_root) / name, what=f"warm-up {name}")
        return hits_vector(report_text)

    def _simulate(self, plan, run_dir, what):
        """Input: a closed plan, its folder, what to call it in errors.
        Output: (RunOutput, RunResult, coverage report text).
        Logic:  write the plan file, launch, refuse a failed test (stop_on_failure) or a cycle count
                that differs from the plan."""
        plan_file = self.writer.write(plan, run_dir / "plan.txt")
        output = self.launcher.launch(plan_file, plan.seed, run_dir)
        result = self.result_parser.parse(output.result_file, output.log_file)
        if not result.passed and self.config.stop_on_failure:
            raise SimulationError(f"{what} failed ({result}); see {run_dir}")
        if result.cycles is not None and result.cycles != plan.sim_cycles():
            raise SimulationError(f"the simulator ran {result.cycles} cycles, the plan has {plan.sim_cycles()}; "
                                  f"the plan file was not applied as written ({plan_file})")
        return output, result, Path(output.coverage_report).read_text()

    def run_dir(self, test_no):
        """Input: test number. Output: the folder for this test's files."""
        name = f"c{self.campaign:05d}_t{test_no:03d}" if self.config.keep_runs else "current"
        return Path(self.config.run_root) / name

    def run_one_test(self, agent):
        """Plan, simulate and score one test.

        Input:  agent, anything with act(state) -> action id.
        Output: (TestSummary, list of Transition).
        """
        if self.store.done():
            raise RuntimeError("the campaign is over: call reset() first")
        test_no = self.store.tests_done
        seed = self.config.seed_for(self.campaign, test_no)
        plan = self.planner.build(agent, self.store, test_no, seed)
        output, result, report_text = self._simulate(plan, self.run_dir(test_no),
                                                     what=f"test {test_no} of campaign {self.campaign}")
        test_hits = hits_vector(report_text)
        action_hits = hits_per_action(report_text, plan.n_blocks) if self.config.reward_mode == "action" else None

        attribution = self.attributor.attribute(plan, test_hits, self.store.covered, action_hits)
        total_bins = self.store.commit(test_hits)
        done = self.store.done()
        next_state = self.encoder.encode(self.store)
        transitions = self.traj_builder.build(plan, attribution, next_state, done)
        summary = TestSummary(self.campaign, test_no, seed, plan, result, attribution, output, total_bins)
        self.store.record(summary)
        return summary, transitions

    def run_campaign(self, agent, train=False, train_freq=1, on_test=None):
        """Play one whole campaign.

        Input:  agent; train, call agent.observe() for every transition and agent.learn() every
                train_freq transitions (needs a learning agent); on_test, optional
                callback(summary, transitions, losses) after each test (logging).
        Output: a CampaignResult.
        """
        self.reset()
        losses = []
        while not self.store.done():
            summary, transitions = self.run_one_test(agent)
            test_losses = []
            if train:
                for t in transitions:
                    agent.observe(t.state, t.action, t.reward, t.next_state, t.done)
                    if agent.steps % train_freq == 0:
                        loss = agent.learn()
                        if loss is not None:
                            test_losses.append(loss)
            losses += test_losses
            if on_test is not None:
                on_test(summary, transitions, test_losses)
        return CampaignResult(self.campaign, list(self.store.history), self.store.all_covered(), losses,
                              *self.warmup)
