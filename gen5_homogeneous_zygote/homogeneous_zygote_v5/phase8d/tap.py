"""Verify the monitored call by reconstructing it from sealed 8C, literally."""
from pin import SRC
def expected():
    src=(SRC.parent/"phase8c/kernel.hpp").read_text()
    raw=src[src.index("HD Motor tick("):].rstrip()
    assert raw.count("sum[j]+=a[k]+m*g[78]/128;")==1
    return ('#pragma once\n#include "../phase8c/kernel.hpp"\nnamespace tide {\n'
            'struct Terminals{int volts[M_UNITS][M];int count;};\n'+
            raw.replace("tick(Pool&","observed(Terminals& tap,Pool&")
            .replace("sum[j]+=a[k]+m*g[78]/128;","sum[j]+=a[k]+m*g[78]/128;\n                tap.volts[tap.count][j]=a[k]+m*g[78]/128;")
            .replace("            }\n        }\n    }\n    Motor u{};","            }\n            ++tap.count;\n        }\n    }\n    Motor u{};")+'\n')
def check():
    data=expected()
    assert data.count("++tap.count;")==1
    assert (SRC/'tap.hpp').read_bytes()==data.encode()
