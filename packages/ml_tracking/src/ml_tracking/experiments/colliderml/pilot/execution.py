"""Explicit local GPU execution records, alongside the existing Slurm runner."""

import argparse
import json
import os
import signal
import socket
import subprocess
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path


def execution_id():
    # Slurm identity takes precedence so Slurm jobs keep their provenance.
    if os.environ.get("SLURM_JOB_ID"):
        return os.environ["SLURM_JOB_ID"]
    path = os.environ.get("PILOT_LOCAL_RECORD")
    if not path:
        raise ValueError("Run inside a Slurm job or through mltr-local (recorded local execution).")
    record = json.loads(Path(path).read_text())
    if record.get("execution") != "local" or record.get("state") != "running":
        raise ValueError("Local execution record must be running.")
    return record["id"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--minutes", type=float, required=True)
    parser.add_argument("--phase", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if args.minutes <= 0 or not command:
        parser.error("A positive time limit and command are required.")
    args.out.mkdir(parents=True, exist_ok=False)
    record_path = args.out.resolve() / "allocation.json"
    started = time.monotonic()
    record = {
        "id": f"local-{uuid.uuid4().hex[:12]}",
        "execution": "local",
        "state": "running",
        "phase": args.phase,
        "gpus": 1,
        "minutes_limit": args.minutes,
        "command": command,
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "started_at": datetime.now(UTC).isoformat(),
    }
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    env = {**os.environ, "PILOT_LOCAL_RECORD": str(record_path)}
    child = None
    try:
        with (args.out / "output.log").open("w") as log:
            child = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            record["child_pid"] = child.pid
            record_path.write_text(json.dumps(record, indent=2) + "\n")
            returncode = child.wait(timeout=args.minutes * 60)
        record.update(state="complete" if returncode == 0 else "failed", returncode=returncode)
    except BaseException as error:
        record.update(state="failed", error=repr(error))
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        raise
    finally:
        record.update(finished_at=datetime.now(UTC).isoformat(), gpu_hours=(time.monotonic() - started) / 3600)
        record_path.write_text(json.dumps(record, indent=2) + "\n")
    if returncode:
        raise SystemExit(returncode)


if __name__ == "__main__":
    main()
