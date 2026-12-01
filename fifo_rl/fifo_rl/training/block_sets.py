"""Which blocks the agent may choose: forbidden_blocks (the whole training) and the curriculum's
first-phase blocks (curriculum_campaigns / curriculum_blocks), read from the config.
"""

from fifo_rl.plan.actions import ACTION_INDEX


def block_ids(cfg, key, required=False):
    """Input: the config, a key holding block names, required (an empty list is an error).
    Output: the block ids. Logic: every name must be a block; END_TEST cannot be forbidden."""
    names = cfg.get(key) or []
    bad = [n for n in names if n not in ACTION_INDEX or n == "END_TEST"]
    if bad or (required and not names):
        raise SystemExit(f"{key} must name blocks to forbid (not END_TEST), got {names}")
    return tuple(ACTION_INDEX[n] for n in names)

def curriculum_ids(cfg):
    """Input: the config. Output: the block ids forbidden in the first phase only, () when curriculum is off.
    Logic:  curriculum_campaigns > 0 turns it on; curriculum_blocks must name at least one block."""
    if not cfg.get("curriculum_campaigns"):
        return ()
    return block_ids(cfg, "curriculum_blocks", required=True)

def forbidden_ids(cfg):
    """Input: the config. Output: the block ids forbidden during the WHOLE training (forbidden_blocks)."""
    return block_ids(cfg, "forbidden_blocks")
