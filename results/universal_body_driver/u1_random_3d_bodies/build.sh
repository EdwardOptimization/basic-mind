set -eu
m=$(python3 -B -c 'import mujoco,os;print(os.path.dirname(mujoco.__file__))')
g++ -shared -fPIC -O3 -I"$m/include" contact.cpp "$m"/libmujoco.so.4.0.0 -o contact.so
