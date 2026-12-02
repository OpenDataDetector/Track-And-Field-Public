"""Run the components declared by benchmark_paper_latency.sh."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from paper_latency import ROOT, summary

WORKER = Path(__file__).resolve().with_name("paper_latency.py")


def read_components(declarations, parser):
    components = {}
    for line in declarations:
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) < 2:
            parser.error(f"Expected a component kind and ID: {line.strip()}")
        kind, row, *params = fields
        if row in components or not (
            (kind == "network" and len(params) in (2, 3)) or (kind == "algorithm" and not params)
        ):
            parser.error(f"Invalid component declaration: {line.strip()}")
        components[row] = (kind, params)
    return components


def main(argv, declarations):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("graphs", "raw", "work", "out"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--only", metavar="ID")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    components = read_components(declarations, parser)
    if args.only is not None:
        if args.only not in components:
            parser.error(f"Unknown component: {args.only}")
        components = {args.only: components[args.only]}
    if args.list:
        print(*components, sep="\n")
        return 0
    if not all((args.graphs, args.raw, args.work, args.out)):
        parser.error("Provide --graphs, --raw, --work and --out")

    work, out = args.work.resolve(), args.out.resolve()
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True)
    paths = [
        str(ROOT / p)
        for p in (
            "packages/ml_tracking/src",
            "packages/tracking_core/src",
            "baselines/acorn",
        )
    ]
    if os.environ.get("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(paths),
        TORCHINDUCTOR_CACHE_DIR=str(work / "inductor"),
        TRITON_CACHE_DIR=str(work / "triton"),
        TORCHINDUCTOR_COMPILE_THREADS="2",
        OMP_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="4",
    )

    def interpreter(variable):
        return [
            "uv",
            "run",
            "--no-project",
            "--python",
            env.get(variable) or ROOT / ".venv/bin/python",
            "python",
            WORKER,
        ]

    network = interpreter("PAPER_NETWORK_PYTHON")
    runner = env.get("PAPER_ACORN_RUNNER")
    acorn = [runner, WORKER] if runner else interpreter("PAPER_ACORN_PYTHON")
    subprocess.run([*network, "manifest", args.graphs, args.raw, out], env=env, check=True)
    common = [out, work, str(int(args.smoke))]
    failed = False
    with (out / "rows.tsv").open("w", buffering=1) as rows:
        for row, (kind, params) in components.items():
            print(f"Running {row}", flush=True)
            log = out / f"{row}.log"
            with log.open("w") as stream:
                try:
                    if kind == "algorithm":
                        prep = "maps" if row == "modulemap" else "scores"
                        subprocess.run(
                            [*network, prep, *common], env=env, stdout=stream, stderr=subprocess.STDOUT, check=True
                        )
                    runtime = network if kind == "network" else acorn
                    subprocess.run(
                        [*runtime, kind, *common, row, *params],
                        env=env,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
                except (OSError, subprocess.CalledProcessError) as error:
                    print(error, file=stream)
                    print(f"Failed: {row} (see {log})", file=sys.stderr)
                    rows.write(f"{row}\t{kind}\tfailed\n")
                    failed = True
                else:
                    rows.write(f"{row}\t{kind}\tok\n")
    summary(out)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:], sys.stdin))
