"""Single-update on-policy GRPO with explicit effective-group normalization."""
import math
import torch


def advantages(rewards, group_size=8):
    if not rewards or any(len(group) != group_size or any(type(v) is not int or v not in (0, 1) for v in group) for group in rewards):
        raise ValueError('Need complete binary groups')
    result, active = [], []
    for i, group in enumerate(rewards):
        mean = sum(group) / group_size
        if 0 < mean < 1:
            std = math.sqrt(sum((r-mean)**2 for r in group) / (group_size-1))
            result.append([(r-mean)/(std+1e-4) for r in group]); active.append(i)
        else: result.append([0.] * group_size)
    return result, active


def token_statistics(model, prompt_ids, completion_ids, temperature):
    """No padding/prompt/EOS-pad tokens enter loss or entropy. One sequence at a time."""
    device = next(model.parameters()).device
    full = torch.tensor([prompt_ids + completion_ids[:-1]], device=device)
    target = torch.tensor(completion_ids, device=device)
    if not prompt_ids or not completion_ids: raise ValueError('Empty token sequence')
    logits = model(input_ids=full, attention_mask=torch.ones_like(full),
                   use_cache=False, logits_to_keep=len(completion_ids)).logits[0]
    # Selective log probabilities, float32 normalization; entropy has no graph.
    logits = logits.float() / temperature
    logps = logits.gather(1, target[:, None]).squeeze(1) - torch.logsumexp(logits, dim=-1)
    with torch.no_grad():
        entropy = torch.zeros((), device=device)
        for part in logits.detach().split(32):
            lp = part.log_softmax(-1); entropy += -(lp.exp() * lp).sum()
    return logps, float(entropy.cpu()), len(completion_ids)


def update(model, optimizer, groups, cfg):
    adv, active = advantages([g['rewards'] for g in groups], cfg['num_generations'])
    optimizer.zero_grad(set_to_none=True)
    entropy_sum = 0.; entropy_tokens = 0; loss_sum = 0.
    # Micro prompt chunks are accumulated into ONE update. Invalid groups never
    # enter the loss denominator, regardless of which micro chunk contains them.
    for offset in range(0, len(groups), cfg['prompts_per_microbatch']):
        for i in range(offset, min(len(groups), offset + cfg['prompts_per_microbatch'])):
            group = groups[i]
            for j, candidate in enumerate(group['candidates']):
                if i in active:
                    logps, entropy, count = token_statistics(model, group['prompt_ids'], candidate['tokens'], cfg['temperature'])
                    # num_iterations=1; no optimizer changes between sampling and
                    # backward. pi_old==pi.detach(): exact on-policy GRPO gradient.
                    ratio = (logps - logps.detach()).exp()
                    loss = -(ratio * adv[i][j]).mean() / (len(active) * cfg['num_generations'])
                    loss.backward(); loss_sum += float(loss.detach().cpu())
                else:
                    with torch.no_grad():
                        _, entropy, count = token_statistics(model, group['prompt_ids'], candidate['tokens'], cfg['temperature'])
                entropy_sum += entropy; entropy_tokens += count
    if active:
        grad_norm = float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg['max_grad_norm']))
        if not math.isfinite(grad_norm): raise RuntimeError('Non-finite gradient; optimizer not stepped')
        optimizer.step()
    else: grad_norm = 0.
    optimizer.zero_grad(set_to_none=True)
    lengths = [len(c['tokens']) for g in groups for c in g['candidates']]
    return {'effective_groups': len(active), 'total_groups': len(groups), 'optimizer_step_skipped': not active,
            'train_reward': sum(sum(g['rewards']) for g in groups) / len(lengths),
            'mean_completion_tokens': sum(lengths)/len(lengths), 'entropy_nats': entropy_sum / entropy_tokens,
            'entropy_scope': 'all sampled completion tokens; temperature-scaled full categorical distribution before top-p',
            'loss': loss_sum, 'grad_norm': grad_norm}
