source "$(dirname "$0")/env.sh"
printf '#define DECAY 4.f\n#define HOLD %d\n' "$1" > decay.hpp
bash build.sh stage
python -u run.py "calD$1" > "calD$1.log"
cat "calD$1.log"
python inspect_cal.py
python qualify.py "calD$1"
