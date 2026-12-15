"""The small inherited program. Units are normalized by the public receptors.

All 32 loci have the same symmetric, linear decoder. Fixed developmental anatomy
and acquired synaptic tensors are accounted separately from these alleles.
"""

import numpy as np
import torch

# name, G0, radius of allowed variation at a signed excursion of 96
LOCI = (
    ("fast_learning", 1., .32), ("fast_retention", .88, .065),
    ("hold_mix", .080, .05), ("hold_surprise", 18., 6.),
    ("trace_retention", .52, .19), ("static_unload", .19, .075),
    ("load_floor", .245, .040), ("rise_sensitivity", 3.15, 1.65),
    ("reaction", 1.65, .9), ("closing_speed", .49, .12),
    ("coupled_mass", .64, .45), ("antagonism", .68, .30),
    ("reverse_bound", .17, .085), ("teach", .85, .62),
    ("caution_memory", .922, .065), ("impact_floor", .148, .050),
    ("wrist_tonic", .315, .035), ("afferent_gain", 2.3, .42),
    ("unload_scale", 2.6, .51), ("pulse_scale", 2.0, .43),
    ("event_readout", .45, .04), ("latch_threshold", .23, .075),
    ("survival_ceiling", .58, .17), ("risk_slack", .018, .015),
    ("risk_spread", .80, .45), ("impulse_charge", .52, .26),
    ("pressure_charge", .60, .30), ("risk_aversion", 2.65, 1.1),
    ("trust", .34, .17), ("epistemic", .83, .34),
    ("replace_margin", .092, .06), ("shadow_cost", .56, .28),
)
DEFAULT = np.array([p[1] for p in LOCI], np.float32)
RADIUS = np.array([p[2] for p in LOCI], np.float32)
ZERO = np.zeros(len(LOCI), dtype=np.int8)


def decode(genes):
    x = np.asarray(genes)
    assert x.dtype == np.int8 and x.shape[-1] == len(LOCI) and np.abs(x.astype(int)).max() <= 96
    return DEFAULT + RADIUS * (x.astype(np.float32) / 96.)


def install(core, genes):
    import torch

    values = decode(genes)
    core.genome.copy_(torch.from_numpy(values))
    core.g = tuple(values)

def judgement(summary, cue, distance, g, hazards, law):
    """One sensory law across all candidates. Member dimension first."""
    kinetic, pressure = hazards(summary, law)
    travel = (1. + .55 * (cue[..., 1] / .7).clamp(0., 1.)) * (
        3.5 * summary[..., 0] + .8 * summary[..., 1])
    # Neither an empty rig nor an extra millimetre of reach can discount an impact.
    charge = (g[..., 25:26] * kinetic / .52 + g[..., 26:27] * pressure / .60)
    upper = charge.mean(0) + g[..., 24:25] * charge.std(0, unbiased=False)
    cost = charge.sum(-1)
    spread = (travel - g[..., 27] * cost).std(0, unbiased=False)
    mu, expense = travel.mean(0), cost.mean(0)
    base = mu - g[..., 29] * spread - g[..., 27] * expense - g[..., 28] * distance
    # Also guard the worst single head against consensus underestimating a spike.
    bound = torch.maximum(upper, .80 * charge.amax(0))
    return torch.stack((base, mu, spread, expense, distance, bound[..., 0], bound[..., 1]), -1)


def safety_filter(table, prior, g):
    """Deny both absolute overload and paired deterioration. Index-free reference."""
    hazard = table[..., 5:7]
    red = g[..., 22:23]
    relative = prior[..., 5:7] + g[..., 23:24]
    admitted = (hazard <= torch.minimum(red, relative)).all(-1)
    # Outside the viability set use only risk. This includes the prior itself.
    worst = hazard.amax(-1)
    penalized = -100. - 12. * worst
    return torch.where(admitted, table[..., 0].clamp(-90., 90.), penalized), admitted
