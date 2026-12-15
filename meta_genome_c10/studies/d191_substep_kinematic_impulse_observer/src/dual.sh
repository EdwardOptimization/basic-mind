#!/usr/bin/env bash
set -euo pipefail
cd "$1"
task="$2"
if [ -f logs/register.sha256 ];then sha256sum --quiet -c logs/register.sha256;fi
stamp(){ date -u +%FT%TZ > "logs/$1"; }
addon=()
if test -d inputs;then addon=("$PWD/inputs");fi
mkdir local
(stamp cloud.start; "$WG" bash "$PWD/src/deliver.sh" "$PWD/src" "$PWD/request.json" "$PWD/cloud" "${addon[@]}" >logs/colab.log 2>&1;stamp cloud.end)&
p=$!
if [[ "$task" == evolve192.py ]];then
mkdir cpu
(stamp cpu.start; python -Bu src/evolve192.py "$PWD" cpu.json cpu >logs/cpu.log 2>&1;stamp cpu.end)&
q=$!
fi
(stamp local.start; python -Bu "src/$task" "$PWD" local.json local >logs/run.log 2>&1;stamp local.end)&
r=$!
status=0
wait "$p" || status=1
if [[ -n "${q:-}" ]];then wait "$q" || status=1; fi
wait "$r" || status=1
tail -3 logs/colab.log
tail -2 logs/run.log
if test "$status" = 1; then tail -n 25 logs/{run,colab}.log;exit 1;fi
for arch in local cloud/out; do
test "$(grep -c '0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads' "$arch/build_gpu.log")" -eq 6
done
date -u
