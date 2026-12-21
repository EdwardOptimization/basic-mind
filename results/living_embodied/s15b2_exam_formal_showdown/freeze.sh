#!/bin/bash
set -eu
cd "$(dirname "$0")"
test ! -e frozen.sha256
sha256sum LOCK.md raw/infant_streamdna.npz *.cpp *.hpp native/* build.sh freeze.sh run.py provenance.py ../s15a_cpg_j_allocator/world.hpp ../s15b2_formal_infant_streamdna/{checksums.sha256,results/{training1.npz,selection.npz,selection.csv,selection_per_seed.csv}} ../e5_5_stage1_grand_showdown/{checksums.sha256,inputs.sha256,transfer.sha256,results/{exam.csv,transfer.json}} ../e3_scale500k_multimorph/raw/{quad.xml,crawler.xml,net.bin,crawler.bin,evo_dna_500k.npz} ../e5_1_2a_multislot_and_readout/raw/J18r1.npz ../e2_formal_three_arenas/raw/hex12.{xml,bin} ../../../.venvs/gpu_physics/lib/python3.12/site-packages/mujoco/libmujoco.so.4.2.0 > frozen.sha256
sha256sum -c --quiet frozen.sha256
