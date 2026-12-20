"""Rebuild scripts offline and compare the payload hashes to the run records."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import tempfile

from bundle import JOBS, ROOT, bundle


def check(results, jobs):
    with tempfile.TemporaryDirectory() as folder:
        for job in jobs:
            files, commands = JOBS[job]
            src = Path(folder) / (job + ".py")
            bundle(job, src)
            compile(src.read_text(), job, "exec")
            record = json.loads((results / (job + "_record.json")).read_text())
            expected = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in files}
            if record["source_sha256"] != expected:
                raise ValueError(f"{job} payload file mismatch")
            if record["commands"] != [shlex.split(cmd) for cmd in commands]:
                raise ValueError(f"{job} command mismatch")
            if record["completed"] != len(commands) or not record["seconds"] > 0:
                raise ValueError(f"{job} incomplete")
            print("Payload and command match", job, record["gpu"],
                  round(record["seconds"], 1), "seconds")


def check_world(results):
    record = json.loads((results / "world_record.json").read_text())
    command = "world.py --out results/world --device cuda --seeds 0 1 2 3 4 5 6 --epochs 70"
    payload = (ROOT / "world.py").read_bytes()
    if record["source_sha256"] != {"world.py": hashlib.sha256(payload).hexdigest()}:
        raise ValueError("Glyph source mismatch")
    if record["commands"] != [command.split()] or record["completed"] != 1:
        raise ValueError("Glyph command mismatch")
    print("Glyph classifier source and training command match the earlier job record")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--only", choices=JOBS)
    parser.add_argument("--with-world", action="store_true", help="Include the archived glyph training record")
    args = parser.parse_args()
    if args.with_world:
        check_world(args.results)
    check(args.results, [args.only] if args.only else JOBS)
