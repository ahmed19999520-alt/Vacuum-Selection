import argparse
import json
from .config import RunConfig
from .pipeline import run, quick_config
from .lattice import enumerate_lattice, shell_count


def main(argv=None):
    p = argparse.ArgumentParser(prog="vacuum_selection")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", default="output")
    r.add_argument("--extras", action="store_true")
    r.add_argument("--quick", action="store_true")
    r.add_argument("--no-figure", action="store_true")
    r.add_argument("--seed", type=int, default=None)
    sub.add_parser("enumerate")
    args = p.parse_args(argv)
    if args.cmd == "enumerate":
        cfg = RunConfig()
        lat = enumerate_lattice(cfg.topology)
        print(json.dumps({"lattice_points": int(lat.shape[0]),
                          "shell": shell_count(lat, cfg.topology)}))
        return 0
    cfg = quick_config() if args.quick else RunConfig()
    if args.seed is not None:
        from dataclasses import replace
        cfg = replace(cfg, seed=args.seed)
    res = run(cfg, args.out, extras=args.extras, figure=not args.no_figure)
    print(json.dumps({k: res[k] for k in ("topology", "census", "surrogate", "search")}, indent=1)[:3000])
    return 0
