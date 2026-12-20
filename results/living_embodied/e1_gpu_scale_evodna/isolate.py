import sys, os
from pathlib import Path


def guard():
    root = Path.cwd()
    parent = root.parent
    allowed = {
        (parent / "l1e_lowdim_synergy_stream/quad_env.py").resolve(),
        (parent / "l1b_living_quadruped/raw/warm.pt").resolve(),
    }

    def hook(event, args):
        if event == "import" and args[0] in ("synergy_stream", "common"):
            raise PermissionError(args[0])
        if event != "open" or not isinstance(args[0], (str, bytes)):
            return
        p = Path(os.path.abspath(os.fsdecode(args[0])))
        if p.name in (
            "healthy_basis.npz",
            "synergy_stream.py",
            "common.py",
        ) and p.is_relative_to(parent):
            raise PermissionError(str(p))
        if (
            p.is_relative_to(root.parents[2])
            and not p.is_relative_to(root)
            and p not in allowed
        ):
            if p.name.startswith("quad_env.") and p.suffix == ".pyc":
                raise FileNotFoundError(str(p))
            raise PermissionError(str(p))

    sys.addaudithook(hook)
