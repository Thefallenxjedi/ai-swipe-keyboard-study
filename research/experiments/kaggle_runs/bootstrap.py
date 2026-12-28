"""Clone / locate the study repo on Kaggle (or local smoke)."""
from __future__ import annotations

import os
import shutil
import subprocess


REPO_URL = "https://github.com/Thefallenxjedi/ai-swipe-keyboard-study.git"
REPO_BRANCH = "main"


def ensure_repo(work_dir: str, local_repo: str = "", log=print) -> str:
    """Return path to a checkout that contains research/."""
    if local_repo:
        repo_dir = local_repo
        log("Using local repo:", repo_dir)
    else:
        repo_dir = os.path.join(work_dir, "repo")
        if os.path.isdir(os.path.join(repo_dir, ".git")):
            shutil.rmtree(repo_dir)
        log("Cloning", REPO_URL, "branch", REPO_BRANCH)
        subprocess.run(
            ["git", "clone", "--depth", "1", "--branch", REPO_BRANCH, REPO_URL, repo_dir],
            check=True,
        )
        commit = subprocess.run(
            ["git", "-C", repo_dir, "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        log("Repo commit:", commit)
    research = os.path.join(repo_dir, "research")
    if not os.path.isdir(research):
        raise FileNotFoundError(f"No research/ folder in {repo_dir}")
    return repo_dir
