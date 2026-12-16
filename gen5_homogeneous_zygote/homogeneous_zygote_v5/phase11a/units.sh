set -euo pipefail
t=$1
o=$2
for k in 0 1;do
 (g++ -march=native -O3 -std=c++17 -fopenmp -DLEGACY=$k transmission.cpp -o "$t/send$k" && "$t/send$k" > "$o/transmit$k.csv") & p[$k]=$!
done
(g++ -std=c++17 -march=native -O3 -fno-math-errno latency.cpp -o "$t/lat") & p[2]=$!
(g++ -std=c++17 -no-pie -O1 -fsanitize=address,undefined -fno-sanitize-recover=all unit.cpp -o "$t/san" && "$t/san" > "$o/unit.json") & p[3]=$!
for j in 0 1 2 3;do wait "${p[$j]}";done
"$t/lat" > "$o/latency.json"
cat "$o"/{transmit0.csv,transmit1.csv,unit.json,latency.json}
