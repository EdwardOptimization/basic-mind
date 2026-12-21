source "$(dirname "$0")/env.sh"
printf '#define DECAY 4.f\n#define HOLD %d\n' "$1" > decay.hpp
bash build.sh stage
python -u run.py "calS$1" > "calS$1.log"
cat "calS$1.log"
python inspect_cal.py
python qualify.py "calS$1"
