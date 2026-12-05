"""Archive lightweight experiment metrics/plots from outputs/ to results/ and optionally push to GitHub."""

from __future__ import annotations

import argparse
import base64
import getpass
import os
import shutil
import subprocess
from pathlib import Path


SKIP_EXTENSIONS = {".pt", ".pth", ".bin", ".npy", ".npz"}
MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB safety cap for GitHub


def _resolve_colab_or_env_token() -> str | None:
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        return token.strip().strip('"').strip("'")
    try:
        from google.colab import userdata  # type: ignore

        secret = userdata.get("GITHUB_TOKEN")
        if secret:
            return secret.strip().strip('"').strip("'")
    except Exception:
        pass
    return None


def copy_lightweight_results(outputs_dir: Path, results_dir: Path) -> list[Path]:
    """Copy logs, summaries, CSVs, and PNG plots while skipping checkpoints/binaries."""
    if not outputs_dir.exists():
        raise FileNotFoundError(f"Outputs directory not found: {outputs_dir}")

    results_dir.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    for src in outputs_dir.rglob("*"):
        if not src.is_file():
            continue
        if src.suffix.lower() in SKIP_EXTENSIONS:
            continue
        if src.stat().st_size > MAX_FILE_BYTES:
            print(f"Skipping large file (>10 MB): {src}")
            continue
        rel = src.relative_to(outputs_dir)
        dst = results_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied.append(dst)
    return copied


def _run_git(args: list[str], capture: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        check=True,
        text=True,
        capture_output=capture,
    )


def _has_unpushed_commits(branch: str) -> bool:
    res = subprocess.run(
        ["git", "rev-list", "--count", f"origin/{branch}..HEAD"],
        text=True,
        capture_output=True,
    )
    if res.returncode != 0:
        return True
    return int(res.stdout.strip() or "0") > 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Archive experiment logs/plots to results/ and push to GitHub")
    parser.add_argument("--outputs_dir", type=str, default="outputs")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--message", type=str, default="Sync experiment metrics and spectral plots")
    parser.add_argument("--git_name", type=str, default="Vijay-1010110")
    parser.add_argument("--git_email", type=str, default="Vijay-1010110@users.noreply.github.com")
    parser.add_argument("--repo", type=str, default="github.com/Vijay-1010110/SomethingIsPrime.git")
    parser.add_argument("--branch", type=str, default="main")
    parser.add_argument("--push", action="store_true", help="Commit results/ and push to GitHub")
    args = parser.parse_args()

    copied = copy_lightweight_results(Path(args.outputs_dir), Path(args.results_dir))
    print(f"Archived {len(copied)} lightweight result files into {args.results_dir}/ (checkpoints skipped).")

    if not args.push:
        return

    _run_git(["config", "user.name", args.git_name])
    _run_git(["config", "user.email", args.git_email])
    _run_git(["add", args.results_dir])

    status = _run_git(["status", "--porcelain", args.results_dir], capture=True).stdout.strip()
    if status:
        _run_git(["commit", "-m", args.message])
    elif not _has_unpushed_commits(args.branch):
        print("No new result changes or unpushed commits.")
        return
    else:
        print("Found existing unpushed local commit(s); pushing to GitHub...")

    token = _resolve_colab_or_env_token()
    if not token:
        token = getpass.getpass("GitHub PAT (read/write Contents on SomethingIsPrime): ").strip().strip('"').strip("'")
    if not token:
        raise RuntimeError("No GitHub token provided; commit saved locally but not pushed.")

    b64_auth = base64.b64encode(f"x-access-token:{token}".encode("utf-8")).decode("ascii")
    remote_url = f"https://{args.repo}"
    try:
        subprocess.run(
            [
                "git",
                "-c",
                f"http.https://github.com/.extraHeader=Authorization: Basic {b64_auth}",
                "push",
                remote_url,
                f"HEAD:{args.branch}",
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        print(f"Pushed {args.results_dir}/ cleanly to {args.repo} ({args.branch}).")
    except subprocess.CalledProcessError as exc:
        safe_err = (exc.stderr or "").replace(token, "***").replace(b64_auth, "***")
        raise RuntimeError(f"git push failed:\n{safe_err}") from None


if __name__ == "__main__":
    main()
