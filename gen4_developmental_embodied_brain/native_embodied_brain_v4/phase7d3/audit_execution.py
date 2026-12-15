"""Optional second, passive CPU audit of the exact frozen replay, on CPython 3.12+.

Only PY_RETURN notifications are observed. All observations are reduced to
per-rollout measurements outside the policy. No replacement of class functions,
no frame-local reads, no callbacks into a controller, no new or altered layouts.
"""

import json
import sys
import numpy as np

from .audit_results import OUT, compare_replay
from .checkpoint import MODEL
from .collect import RESULTS, FULL, sha
from .evaluation import Transcript, CountedMultiObjArenaEnv7CBis
from .budget import protect_rng
from .run_phase7d3_benchmark import run_benchmark


class ContactWitness:
    def __init__(self):
        cls = CountedMultiObjArenaEnv7CBis
        self.streams = {}
        self.block = ""
        self.forces = []
        self.substeps = {}
        self.conditions = []
        self.shadow = 0
        self.public = {FULL + "/" + key: [] for key in ("a", "b", "c")}
        self.hooks = {
            Transcript.group.__code__: self.new_group,
            cls._contact_forces_all_scene_3d.__code__: self.forces.append,
            cls._check_success.__code__: self.conditions.append,
            cls.rollout_opaque.__code__: self.after_episode,
            cls.shadow_rollout_empty_hand.__code__: self.after_shadow,
            cls.shadow_rollout_empty_hand_policy.__code__: self.after_shadow,
        }

    def new_group(self, value):
        self.block = value.label
        assert self.block not in self.streams
        self.streams[self.block] = []
        self.substeps[self.block] = []

    def after_shadow(self, value):
        self.shadow += 1

    def after_episode(self, out):
        assert len(self.forces) == 360 and len(self.conditions) == 121
        if self.block in self.public:
            # Witness-only copies, not reachable by the acting model, planner or trainer.
            self.public[self.block].append((out.obs_seq.copy(), out.act_seq.copy()))
        loads = np.array(self.forces).reshape(120, 3, 4)

        self.substeps[self.block].append(loads)

        def first(mask):
            return int(mask.argmax()) if mask.any() else -1

        steps = np.asarray(self.conditions[:120])
        measures = dict(
            first_clear=first(steps[:, 2]),
            first_physical_goal=first(steps[:, 0]),
            peak_first_two_N=loads[:2, :, :2].max(1).tolist(),
            early_command=out.act_seq[:2].tolist(),
            first_two_touch_peaks=out.obs_seq[1:3][:, [10, 11, 21]].max(1).tolist(),
        )
        # Thresholds are all reported for ALL records, and linked to the
        # appropriate sensor only after the locked evaluation returns.
        for label, index, bound in (
            ("glass", 1, 18.5),
            ("robot18", 0, 18.5),
            ("robot45", 0, 45.0),
            ("robot85", 0, 85.0),
        ):
            substep = first(loads[:, :, index].ravel() > bound)
            if substep < 0:
                continue
            t = substep // 3
            tr = out.obs_seq[:, :22]
            tactile = tr[:, [10, 11, 21]].max(-1)
            recent = tactile[max(0, t - 4) : t + 1]
            measures[label] = dict(
                frame0=t,
                substep0=substep % 3,
                peak_N=float(loads[:, :, index].max()),
                before=float(tactile[t]),
                last5_max=float(recent.max()),
                first_substep_force_N=float(loads[t, substep % 3, index]),
                after=float(tactile[t + 1]) if t < 119 else None,
                command=out.act_seq[t].tolist(),
            )
        self.streams[self.block].append(measures)
        self.forces.clear()
        self.conditions.clear()

    def observe(self, code, offset, value):
        self.hooks[code](value)

    def run(self, dest, model=MODEL, threads=16):
        m = sys.monitoring
        slot = next(i for i in (3, 4) if m.get_tool(i) is None)
        m.use_tool_id(slot, "7d3-contact-audit")
        m.register_callback(slot, m.events.PY_RETURN, self.observe)
        try:
            for code in self.hooks:
                m.set_local_events(slot, code, m.events.PY_RETURN)
            return protect_rng(run_benchmark, threads, model, dest)
        finally:
            for code in self.hooks:
                m.set_local_events(slot, code, 0)
            m.register_callback(slot, m.events.PY_RETURN, None)
            m.free_tool_id(slot)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="witness")
    parser.add_argument("--load-models", type=type(MODEL), default=MODEL)
    parser.add_argument("--threads", type=int, default=16)
    cfg = parser.parse_args()
    assert cfg.name.isidentifier()
    dest = RESULTS / (cfg.name + "_replay.json")
    receipt = RESULTS / (cfg.name + "_contacts.json")
    if dest.exists() or receipt.exists():
        raise FileExistsError(dest)
    witness = ContactWitness()
    replay = witness.run(dest, cfg.load_models, cfg.threads)
    raw = {
        **replay["raw_transcripts"],
        **replay["mechanism_controls"]["raw_transcripts"],
    }
    assert {k: len(v["real"]) for k, v in raw.items()} == {k: len(v) for k, v in witness.streams.items()}
    readings = RESULTS / (cfg.name + "_substeps.npz")
    with readings.open("xb") as buf:
        np.savez_compressed(buf, **{k: np.stack(series) for k, series in witness.substeps.items()})
    count = sum(map(len, witness.streams.values()))
    evidence = RESULTS / (cfg.name + "_public.npz")
    with evidence.open("xb") as f:
        np.savez_compressed(
            f,
            **{
                k[-1] + tag: np.stack([tup[j] for tup in series])
                for k, series in witness.public.items()
                for j, tag in enumerate(("obs", "act"))
            },
        )
    audit = compare_replay(OUT, dest)
    assert witness.shadow == audit["shadow"]
    with receipt.open("x") as fp:
        json.dump(
            dict(
                comparison=audit,
                public_sha256=sha(evidence),
                substep_sha256=sha(readings),
                real=count,
                shadow=witness.shadow,
                contact_samples=360 * count,
                frame_origin=0,
                streams=witness.streams,
            ),
            fp,
            indent=2,
            allow_nan=False,
        )
    print(receipt, flush=True)


if __name__ == "__main__":
    main()
