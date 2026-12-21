"""Compile under tmp, run all 1024 lives and compare every deterministic field.
Shadow the four legacy policies using the upstream core in a separate namespace."""

import run, tempfile, subprocess, ctypes, sys
from pathlib import Path
from functools import lru_cache


def replay():
    with tempfile.TemporaryDirectory(dir="tmp") as root:
        d = Path(root).resolve()
        original = Path("../f2_cerebellum_basal_ganglia/core.hpp").resolve()
        engine = (
            Path("engine.hpp")
            .read_text()
            .replace(
                "struct Life {",
                f'''namespace Reference {{
#include "{original}"
}}
struct Life {{
  Reference::Brain ref;
''',
            )
            .replace(
                " : w(mj_copyModel", " : ref(g,a==5?0:a==6?3:a==7?4:1), w(mj_copyModel"
            )
        )
        engine = (
            engine.replace(
                "    World &w = l.w;",
                """    bool legacy=arm==0||arm>=5;
    Reference::Net policy;
    static_assert(sizeof(policy)==sizeof(net));
    memcpy(&policy,&net,sizeof(net));
    if(legacy && branch=='Z')for(auto&bank:l.ref.slot)for(auto&row:bank.cell)for(auto&cell:row)cell.w=0;
    World &w = l.w;""",
            )
            .replace(
                "      bool awake =",
                """      if(legacy){
        F ref[N],bak[N];
        l.ref.action(policy,x,z+t*N*J,pure,ref,bak);
        assert(!memcmp(u,ref,sizeof u) && !memcmp(base,bak,sizeof base) && l.ref.gate==b.gate);
      }
      bool awake =""",
            )
            .replace(
                "        dt += now() - st;",
                """        dt += now() - st;
        if(legacy)l.ref.update(F(v));""",
            )
        )
        assert "ref(g," in engine and "l.ref.update" in engine
        (d / "engine.hpp").write_text(engine)
        (d / "stage.cpp").write_bytes(Path("stage.cpp").read_bytes())
        so = d / "replay.so"
        m = Path(sys.prefix) / "lib/python3.12/site-packages/mujoco"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-march=native",
                "-ffp-contract=off",
                "-fno-tree-vectorize",
                "-fopenmp",
                "-fPIC",
                "-shared",
                "-I.",
                "-I" + str(m / "include"),
                str(d / "stage.cpp"),
                "-Wl,-rpath," + str(m),
                str(m / "libmujoco.so.4.2.0"),
                "-o",
                str(so),
            ],
            check=True,
        )

        @lru_cache(None)
        def library(n):
            lib = ctypes.CDLL(str(so))
            paths = (
                ["quad.xml", "net.bin"] if n == 8 else ["crawler.xml", "crawler.bin"]
            )
            assert (
                getattr(lib, "init" + str(n))(
                    *[(run.folder + x).encode() for x in paths]
                )
                == 0
            )
            lib.batch = getattr(lib, "batch" + str(n))
            lib.batch.argtypes = (
                [ctypes.c_char_p] + [ctypes.c_int] * 4 + [ctypes.c_void_p] * 5
            )
            return lib

        old = run.lib
        run.lib = library
        try:
            for dev in (True, False):
                stage = "dev" if dev else "exam"
                actual = [[], []]
                for t in range(2 if dev else 4):
                    print("replay", stage, run.tests[t], flush=True)
                    for a, r in zip(actual, run.evaluate(t, dev)):
                        a.extend(r)
                for i, suffix in enumerate(["", "_timing"]):
                    expected = (
                        Path("results/" + stage + suffix + ".csv")
                        .read_text()
                        .splitlines()[1:]
                    )

                    def stable(line):
                        return [
                            v
                            for j, v in enumerate(line.split(","))
                            if not i or j not in (5, 7)
                        ]

                    assert len(expected) == len(actual[i])
                    for a, b in zip(actual[i], expected):
                        assert stable(a) == stable(b), (a, b)
        finally:
            run.lib = old


if __name__ == "__main__":
    replay()
