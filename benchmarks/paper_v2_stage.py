"""Stage the exact committed solver, current paper drivers and reference JSONs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


def git(*args):
    return subprocess.check_output(["git", *args])


def stage(commit, dest):
    revision = git("rev-parse", "--verify", commit + "^{commit}").decode().strip()
    if revision != commit:
        raise ValueError("Pass the full solver hash")
    dest.mkdir(parents=True, exist_ok=False)
    sources = git("ls-tree", "-r", "--name-only", revision, "_kwantgpu", "kwantgpu.py")
    hashes = {}
    for name in sources.decode().splitlines():
        data = git("show", f"{revision}:{name}")
        path = dest/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        if path.suffix == ".py":
            hashes[name] = hashlib.sha256(data).hexdigest()
    (dest/".archive-commit").write_text(revision+"\n")
    (dest/".solver-sha256.json").write_text(json.dumps(dict(commit=revision, files=hashes), indent=2))
    drivers = [Path("benchmark_quadtree.py"), Path("standard_models.py"),
               *Path("benchmarks").glob("*.py"),
               *Path("benchmarks").glob("paper_v2*.sh")]
    for file in drivers:
        (dest/file).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, dest/file)
    for folder in ("paper-h100-final", "quadtree-h100"):
        for f in (Path("results")/folder).rglob("*.json"):
            (dest/f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dest/f)
    print(f"Staged {revision} with {len(hashes)} solver modules in {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("commit")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    stage(args.commit, args.destination)
