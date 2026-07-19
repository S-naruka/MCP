"""Small GitPython adapter for repository and commit comparisons."""

from __future__ import annotations

import os

# Let GitPython import on machines without Git. Calls that actually need Git
# still fail normally, while ``is_git_repo`` can safely report False.
os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

from git import InvalidGitRepositoryError, NoSuchPathError, Repo


def is_git_repo(repo_path: str) -> bool:
    """Return whether ``repo_path`` is inside a usable Git worktree."""
    try:
        return not Repo(repo_path, search_parent_directories=True).bare
    except (InvalidGitRepositoryError, NoSuchPathError, OSError):
        return False


def get_current_commit(repo_path: str) -> str:
    """Return the current HEAD commit hash."""
    return Repo(repo_path, search_parent_directories=True).head.commit.hexsha


def get_changed_files(repo_path: str, from_commit: str, to_commit: str) -> list[str]:
    """Return paths changed between two commits, including renamed-file paths."""
    repo = Repo(repo_path, search_parent_directories=True)
    output = repo.git.diff("--name-only", "--diff-filter=ACDMRTUXB", from_commit, to_commit)
    return [path for path in output.splitlines() if path]
