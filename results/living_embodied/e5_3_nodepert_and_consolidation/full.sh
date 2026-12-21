source "$(dirname "$0")/env.sh"
printf '#define DECAY 4.f\n#define HOLD %d\n' "$1" > decay.hpp
bash build.sh stage
python -u run.py "calF$1" > "calF$1.log"
cat "calF$1.log"
python inspect_cal.py
python qualify.py "calF$1"
