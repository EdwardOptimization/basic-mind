source "$(dirname "$0")/env.sh"
while test ! -f exit.status; do sleep 5; done
bash end.sh
