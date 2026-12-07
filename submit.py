"""Upload a run's submission.zip to the competition and wait for its scores.

Same flow as the starter notebook's "Submit" section. Run on the login node
(needs internet), after `hf auth login` once or with HF_TOKEN set:

    uv run python submit.py outputs/sh40_siren_h512x3 --name sh40-siren-v1
    uv run python submit.py outputs/sh40_siren_h512x3/submission.zip --name sh40-siren-v1 -m "L=40"

Every submission is appended to submissions.csv together with the git commit,
so runs can be reproduced later.
"""

import argparse
import csv
import datetime
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import onnx
import requests
from huggingface_hub import get_token

COMPETITION = "https://taylor-geospatial-neural-earth-fields-competition.hf.space"
LOG = Path("submissions.csv")


def check_zip(path):
    """Same checks as the notebook: model.onnx (+ optional .data) at the ZIP root."""
    with zipfile.ZipFile(path) as archive:
        names = sorted(archive.namelist())
        if names not in (["model.onnx"], ["model.onnx", "model.onnx.data"]):
            sys.exit(f"{path}: unexpected ZIP contents {names}")
        graph = onnx.load_from_string(archive.read("model.onnx")).graph
    if [i.name for i in graph.input] != ["coords"] or [o.name for o in graph.output] != ["logits"]:
        sys.exit(f"{path}: ONNX needs input 'coords' and output 'logits'")


def git_commit():
    def run(*cmd):
        return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()

    commit = run("git", "rev-parse", "--short", "HEAD") or "unknown"
    dirty = bool(run("git", "status", "--porcelain", "--untracked-files=no"))
    return commit + ("-dirty" if dirty else "")


def name_of(row):
    try:
        return json.loads(row["submission_comment"])["name"]
    except (TypeError, ValueError, KeyError):
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path, help="run directory or submission.zip")
    p.add_argument("--name", required=True, help="leaderboard name, must be new within the team")
    p.add_argument("-m", "--description", default="", help="optional, only your team sees it")
    p.add_argument("--no-wait", action="store_true", help="don't wait for the scores")
    p.add_argument("--timeout-min", type=int, default=30)
    args = p.parse_args()

    zip_path = args.path / "submission.zip" if args.path.is_dir() else args.path
    if not zip_path.exists():
        sys.exit(f"{zip_path} not found")
    check_zip(zip_path)
    commit = git_commit()
    if commit.endswith("-dirty"):
        print(f"warning: uncommitted changes in tracked files ({commit})", file=sys.stderr)

    token = get_token()
    if token is None:
        sys.exit("No Hugging Face token: run `uv run hf auth login` or set HF_TOKEN")
    headers = {"Authorization": f"Bearer {token}"}

    print("waking up the competition Space ...", flush=True)
    for _ in range(30):  # a sleeping Space takes a minute or two
        try:
            if requests.get(f"{COMPETITION}/competition_info", timeout=30).ok:
                break
        except requests.RequestException:
            pass
        time.sleep(10)

    print(f"uploading {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB) as '{args.name}'", flush=True)
    with open(zip_path, "rb") as file:
        response = requests.post(
            f"{COMPETITION}/new_submission",
            headers=headers,
            files={"submission_file": ("submission.zip", file, "application/zip")},
            data={
                "hub_model": "unused",
                "submission_name": args.name,
                "submission_comment": args.description,
            },
            timeout=1800,
        )
    if response.status_code == 403:
        sys.exit(response.json()["error"])
    response.raise_for_status()
    message = response.json()["response"]
    if not message.startswith("Success"):
        sys.exit(message)
    print(message, flush=True)

    record = {
        "time": datetime.datetime.now().isoformat(timespec="seconds"),
        "name": args.name,
        "path": str(zip_path),
        "commit": commit,
        "description": args.description,
        "status": "SUBMITTED",
        "efficiency": "",
        "P_size_mb": "",
        "E_errors": "",
        "interpolator": "",
    }

    if not args.no_wait:
        name = " ".join(args.name.split())  # the Space normalises spaces the same way
        deadline = time.monotonic() + args.timeout_min * 60
        while True:
            r = requests.post(f"{COMPETITION}/my_submissions", headers=headers, timeout=60)
            r.raise_for_status()
            rows = r.json()["response"]["submissions"] or []
            row = next((x for x in rows if name_of(x) == name), None)
            status = row["status"] if row else "PENDING"
            if status in ("SUCCESS", "FAILED") or time.monotonic() > deadline:
                break
            print(f"  {status} ...", flush=True)
            time.sleep(20)
        record["status"] = status
        print(f"{name}: {status}")
        if status == "SUCCESS":
            score = json.loads(row["public_score"])
            record.update(
                efficiency=score["efficiency"],
                P_size_mb=score["size_mb"],
                E_errors=score["errors"],
                interpolator=score["interpolator"],
            )
            print(
                f"Overfitter S = {score['efficiency']:,.1f} "
                f"(P = {score['size_mb']:.3f} MB, E = {score['errors']:,}); "
                f"Interpolator accuracy = {score['interpolator']:.2%}"
            )

    new = not LOG.exists()
    with LOG.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(record))
        if new:
            writer.writeheader()
        writer.writerow(record)
    print(f"logged to {LOG}")


if __name__ == "__main__":
    main()
