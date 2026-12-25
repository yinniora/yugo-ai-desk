#!/usr/bin/env python3
"""
Scheduled daily refresh & static-site publisher for YuGoAI Reading Desk.
Runs fetch_sources.py -> curate_qoder.py -> build.py -> verify.py -> verify-ui.cjs,
verifies the built site/index.html build fingerprint, commits site/ changes, and pushes to origin.
"""
import argparse
import datetime as dt
import fcntl
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".state"


def run_cmd(*args, timeout=180):
    res = subprocess.run(args, cwd=ROOT, check=True, capture_output=True, text=True, timeout=timeout)
    return res.stdout.rstrip("\n")


def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def verify_build_artifact(root=ROOT):
    ver_path = Path(root) / "site" / "version.json"
    html_path = Path(root) / "site" / "index.html"
    new_ver = json.loads(ver_path.read_text(encoding="utf-8"))
    html_text = html_path.read_text(encoding="utf-8")
    expected_meta = f'<meta name="build" content="{new_ver.get("contentSha", "")}">'
    if not new_ver.get("contentSha") or expected_meta not in html_text:
        raise RuntimeError("Built site/index.html build meta does not match site/version.json contentSha")
    return new_ver


def main():
    ap = argparse.ArgumentParser(description="Refresh, verify, and optionally push YuGoAI Reading Desk.")
    ap.add_argument("--no-push", action="store_true", help="Build and verify locally without git commit/push")
    ap.add_argument("--branch", default="main", help="Target git branch for publishing (default: main)")
    args = ap.parse_args()

    STATE.mkdir(exist_ok=True)
    with (STATE / "publish.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return

        state_path = STATE / "publish.json"
        state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}

        if not args.no_push and run_cmd("git", "branch", "--show-current") != args.branch:
            raise RuntimeError(f"Must publish from {args.branch} branch")

        run_cmd(sys.executable, str(ROOT / "fetch_sources.py"), timeout=180)
        run_cmd(sys.executable, str(ROOT / "curate_qoder.py"), timeout=310)
        run_cmd(sys.executable, str(ROOT / "build.py"), timeout=60)
        run_cmd(sys.executable, str(ROOT / "verify.py"), timeout=90)
        run_cmd("node", str(ROOT / "verify-ui.cjs"), timeout=60)

        new_ver = verify_build_artifact(ROOT)
        last_ok_sha = (state.get("last_success") or {}).get("contentSha", "")
        if last_ok_sha and new_ver.get("contentSha") == last_ok_sha:
            print(f"[publish] Content unchanged since last_success ({last_ok_sha}), skipping push.", flush=True)
            return

        if args.no_push:
            print(f"[publish] Local build verified ({new_ver['contentSha']}); --no-push set.", flush=True)
            return

        dirty = run_cmd("git", "status", "--porcelain", "--untracked-files=all")
        allowed = {"site/index.html", "site/version.json"}
        unexpected = [ln[3:] for ln in dirty.splitlines() if ln.strip() and ln[3:] not in allowed]
        if unexpected:
            raise RuntimeError(f"Working tree has unrelated edits: {unexpected}")

        if dirty.strip():
            run_cmd("git", "add", "site/index.html", "site/version.json")
            run_cmd(
                "git", "commit", "--only",
                "-m", f"chore(daily): update reading desk ({new_ver['generatedAtBJT']})",
                "--", "site/index.html", "site/version.json",
            )
        commit = run_cmd("git", "rev-parse", "HEAD")
        run_cmd("git", "push", "origin", f"HEAD:{args.branch}")

        receipt = {
            "commit": commit,
            **new_ver,
            "published_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "status": "SUCCESS",
        }
        state["last_success"] = receipt
        save_json(state_path, state)
        print(json.dumps(receipt, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
