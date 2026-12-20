M=$(python3 -B -c 'import mujoco,os;print(os.path.dirname(mujoco.__file__))')
g++ -fopenmp -O3 -shared -fPIC -I"$M/include" phys.cpp "$M/libmujoco.so.4.0.0" -Wl,-rpath,"$M" -o next.so && mv next.so phys.so
