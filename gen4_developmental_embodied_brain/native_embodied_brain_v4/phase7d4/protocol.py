"""Commit the selection rule and paired execution map before either device starts."""
import json
import time
from .meta_export import INPUT, META
from .collect import sha

if __name__ == "__main__":
    record = dict(created=time.time(), inputs=sha(INPUT / "inputs.sha256"),
                  genomes=32, allele_type="int8", loci=32, mutation_bounds=[-96,96],
                  seed_map="population, reproduce and stratified in input meta_worker.py",
                  device_shards=dict(local=list(range(7)), cloud=[0,6,7,8,9,10,11]),
                  common=[0,6], generations=32, unique_islands=12,
                  roles="Infant, A, B and C have equal starting weight.",
                  selection="Median center per panel, d=0.12*tanh((net-center)/0.12), round 1e4*(mean(center)+0.8*mean(d)+0.2*min(d)).",
                  consensus="Exact raw genomes and integer net receipts every generation, report floating discrepancies separately.",
                  tournament="One finalist per lineage on 16 common training panels. Reserve four C contexts per cue within the 34 and eight anchors per family. G0 diagnostic only. Tie by lineage index.",
                  frozen_training_seed=9800, training_five_member_fit_contexts=34, extra_physical=0,
                  captures="120 closed-loop steps. Score C on each held member after selection on the other four. Local sensory tubes for A/B. Self-motion proxy at selection.")
    with (META / "PROTOCOL.json").open("x") as stream:
        json.dump(record,stream,indent=2)
