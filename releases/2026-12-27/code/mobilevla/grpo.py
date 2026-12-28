"""Episode reward and the clipped GRPO objective."""
import math

import torch


def episode_reward(metrics):
    """Success, path efficiency and, at half weight, how close the robot stopped to the goal (within 10 m)."""
    distance = metrics["distance_to_goal"]
    if not math.isfinite(distance) or not math.isfinite(metrics["spl"]):  # a goal off the navigation mesh
        return 0.0
    return metrics["success"] + metrics["spl"] + 0.5 * max(0.0, 1 - distance / 10)


def progress_returns(remaining, success, stopped, discount=0.8, cost=0.05, bonus=2.0):
    """Discounted return of every decision: metres gained along the path, a small cost, and the outcome of the stop.

    One score for a whole episode also rewards its wrong turns. Progress assigns credit to single decisions.
    A right stop earns ``bonus`` and a wrong stop loses it. An episode that runs out of steps ends with zero.
    The bonus has to exceed the return of a good move, about one metre, or right stops would count as below average.
    """
    after = remaining[1:] + remaining[-1:]
    value, out = bonus if success else -bonus if stopped else 0.0, []
    for before, then in zip(reversed(remaining), reversed(after)):
        value = before - then - cost + discount * value
        out.append(value)
    return out[::-1]


def progress_advantages(returns):
    """Returns of all decisions in one group, normalized over the group."""
    value = torch.tensor(sum(returns, []), dtype=torch.float32)
    value = (value - value.mean()) / (value.std(unbiased=False) + 1e-4)
    return list(value.split([len(r) for r in returns]))


def group_advantages(rewards):
    rewards = torch.as_tensor(rewards, dtype=torch.float32)
    if rewards.ndim != 1 or len(rewards) < 2 or not torch.isfinite(rewards).all():
        raise ValueError("Expected finite rewards for one complete group")
    return (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-4)


def grpo_loss(current, old, reference, advantages, weights=None, beta=0.04, clip=0.2):
    """Clipped surrogate on whole-answer likelihood ratios plus a KL penalty to the reference policy.

    ``current``, ``old`` and ``reference`` are lists of per-token log-probabilities, one tensor per answer.
    ``weights`` counts repeated answers in a group, so that equal samples are scored once.
    """
    total = torch.stack([c.sum() for c in current])
    ratio = (total - torch.stack([o.sum() for o in old]).detach()).exp()
    adv = advantages.to(ratio)
    surrogate = torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)
    delta = [r.detach() - c for c, r in zip(current, reference)]
    penalty = torch.stack([(torch.expm1(d) - d).sum() for d in delta])
    weights = torch.ones_like(adv) if weights is None else weights.to(ratio)
    loss = ((beta * penalty - surrogate) * weights).sum() / weights.sum()
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite GRPO loss")
    return loss
