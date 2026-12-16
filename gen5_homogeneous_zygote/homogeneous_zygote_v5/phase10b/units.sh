set -euo pipefail
d=$1;j=0
for k in unit history;do
  (g++ -no-pie -std=c++17 -fopenmp -fsanitize=address,undefined -fno-sanitize-recover=all -O1 "$k.cpp" -o "$d/check$k" && "$d/check$k" > "$d/$k.json") & p[$((++j))]=$!
done
wait "${p[1]}";wait "${p[2]}"
