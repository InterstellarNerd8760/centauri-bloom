"""One learning-rate schedule for the whole run, across every Kaggle session.

Warmup-stable-decay: linear warmup, flat at peak, then linear decay to final_frac * peak over
the last decay_frac of total_steps. The LR is a pure function of the global step, so a resumed
session lands exactly where the previous one stopped. total_steps may be raised (e.g. 2B -> 3B
tokens) only while the run is still before the decay phase; see can_extend().
"""


def lr_at(step, total_steps, peak, warmup, decay_frac=0.15, final_frac=0.1):
    if step < warmup:
        return peak * (step + 1) / warmup
    decay_start = decay_start_step(total_steps, decay_frac)
    if step < decay_start:
        return peak
    span = max(1, total_steps - decay_start)
    t = min(1.0, (step - decay_start) / span)
    return peak * (1.0 - (1.0 - final_frac) * t)


def decay_start_step(total_steps, decay_frac=0.15):
    return int(round(total_steps * (1.0 - decay_frac)))


def can_extend(current_step, old_total, new_total, decay_frac=0.15):
    return new_total >= old_total and current_step < decay_start_step(old_total, decay_frac)
