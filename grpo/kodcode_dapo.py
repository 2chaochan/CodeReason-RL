"""DAPO on verified KodCode rollouts. See https://arxiv.org/abs/2503.14476."""
import math

import torch

from grpo.kodcode_policy import token_statistics

POOL_SHA256 = 'fc6c4761e9bf0754313ccc5ddb46b78b95529a926d3b793dd7d0b4c0d7a1e0c9'


def configure(cfg, options):
    if set(options) != {'clip_low', 'clip_high', 'soft_buffer', 'policy_epochs'}:
        raise ValueError('Unexpected DAPO options')
    low, high = options['clip_low'], options['clip_high']
    if not (0 < low <= high < 1):
        raise ValueError('Expected 0 < clip_low <= clip_high < 1')
    buffer = options['soft_buffer']
    if type(buffer) is not int or not 0 < buffer <= cfg['max_completion_length']:
        raise ValueError('Invalid soft buffer')
    if type(options['policy_epochs']) is not int or options['policy_epochs'] < 2:
        raise ValueError('Need multiple updates against a fixed rollout policy')
    if cfg['beta'] != 0 or cfg['num_generations'] != 8:
        raise ValueError('DAPO requires beta=0 and G=8')
    # Match the temperature-scaled likelihood used by token_statistics.
    return dict(cfg, dapo=dict(options), top_p=1.0)


def length_penalty(length, limit, buffer):
    return max(-1., min(0., (limit - length) / buffer - 1.))


def prepare(groups, cfg):
    """Filter on correctness upstream. Shape only the training advantages."""
    rows = []
    limit = cfg['max_completion_length']
    for group in groups:
        rewards, candidates = group['rewards'], group['candidates']
        if (len(rewards) != 8 or len(candidates) != 8 or not 0 < sum(rewards) < 8
                or any(type(r) is not int or r not in (0, 1) for r in rewards)):
            raise ValueError('Expected a mixed binary G=8 group')
        lengths = [len(c['tokens']) for c in candidates]
        if not all(0 < n <= limit for n in lengths):
            raise ValueError('Invalid completion length')
        penalties = [length_penalty(n, limit, cfg['dapo']['soft_buffer']) for n in lengths]
        shaped = torch.tensor([2*r - 1 + p for r, p in zip(rewards, penalties)], dtype=torch.float32)
        advantages = (shaped - shaped.mean()) / (shaped.std() + 1e-6)
        for c, a, penalty in zip(candidates, advantages.tolist(), penalties):
            rows.append((group['prompt_ids'], c['tokens'], a, penalty))
    if not rows:
        raise ValueError('No mixed groups')
    return rows


def surrogate(logp, old, advantage, low, high):
    ratio = (logp - old).exp()
    clipped = ratio.clamp(1 - low, 1 + high)
    objective = torch.minimum(ratio * advantage, clipped * advantage)
    return objective, ratio.detach()


def update(model, optimizer, groups, cfg):
    opts = cfg['dapo']
    rows = prepare(groups, cfg)
    total = sum(len(tokens) for _, tokens, _, _ in rows)
    params = [p for p in model.parameters() if p.requires_grad]
    low, high = opts['clip_low'], opts['clip_high']
    # The first forward doubles as the snapshot. No optimizer step until every
    # old likelihood has been copied. Keep only sampled-token logps on CPU.
    snapshot, history = [], []
    for epoch in range(opts['policy_epochs']):
        optimizer.zero_grad(set_to_none=True)
        loss_sum = entropy_sum = 0.
        lower = upper = 0
        smallest, largest = math.inf, 0.
        for i, (prompt, tokens, adv, _) in enumerate(rows):
            logp, entropy, count = token_statistics(model, prompt, tokens, cfg['temperature'])
            if epoch == 0:
                snapshot.append(logp.detach().cpu().clone())
            old = snapshot[i].to(logp.device)
            objective, ratio = surrogate(logp, old, adv, low, high)
            loss = -objective.sum() / total
            if count != len(tokens) or not torch.isfinite(loss) or not math.isfinite(entropy):
                raise RuntimeError('Invalid DAPO token statistics')
            loss.backward()
            loss_sum += loss.item()
            entropy_sum += entropy
            smallest = min(smallest, ratio.min().item())
            largest = max(largest, ratio.max().item())
            if adv < 0:
                lower += (ratio < 1 - low).sum().item()
            elif adv > 0:
                upper += (ratio > 1 + high).sum().item()
        norm = torch.nn.utils.clip_grad_norm_(params, cfg['max_grad_norm'], error_if_nonfinite=True)
        optimizer.step()
        history.append(dict(policy_epoch=epoch + 1, loss=loss_sum, grad_norm=float(norm),
                            entropy_nats=entropy_sum / total, ratio_min=smallest, ratio_max=largest,
                            clip_low_tokens=lower, clip_high_tokens=upper,
                            clip_fraction=(lower + upper) / total))
    optimizer.zero_grad(set_to_none=True)
    return dict(effective_groups=len(groups), total_groups=len(groups), optimizer_step_skipped=False,
                optimizer_steps_taken=len(history), train_reward=sum(sum(g['rewards']) for g in groups)/len(rows),
                mean_completion_tokens=total/len(rows), response_tokens=total,
                penalized_candidates=sum(p < 0 for _, _, _, p in rows),
                mean_length_penalty=sum(p for _, _, _, p in rows)/len(rows),
                entropy_nats=history[0]['entropy_nats'], loss=history[-1]['loss'],
                grad_norm=history[-1]['grad_norm'], policy_updates=history)
