#!/usr/bin/env python3
"""通过 GitHub REST Git Data API 推送本地完整提交历史。

适用场景：github.com 的 Git smart HTTP 端点被代理拦截，但 api.github.com 可访问。
用法：GH_TOKEN=<token> python scripts/push_via_api.py [owner/repo] [branch]
token 只从环境变量读取，不写入任何文件或 git config。
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request

REPO = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("GITHUB_REPO", "uuu841/-")
BRANCH = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("GITHUB_BRANCH", "main")
TOKEN = os.environ.get("GH_TOKEN", "")
API = "https://api.github.com"


def api(method: str, path: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        API + path,
        data=data,
        method=method,
        headers={
            "Authorization": f"Bearer {TOKEN}",
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json",
            "User-Agent": "shixun-api-push",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:600]
        raise RuntimeError(f"{method} {path} -> HTTP {exc.code}: {body}") from exc


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True, encoding="utf-8")


def main() -> None:
    if not TOKEN:
        raise SystemExit("请通过环境变量 GH_TOKEN 提供 GitHub token")
    commits = [c.strip() for c in git("log", "--reverse", "--format=%H").splitlines() if c.strip()]
    blob_cache: dict[str, str] = {}
    parent_sha: str | None = None
    for idx, sha in enumerate(commits, 1):
        meta = git("log", "-1", "--format=%s%n%an%n%ae%n%aI", sha).splitlines()
        message, name, email, date = meta[0], meta[1], meta[2], meta[3]
        entries_raw = git("ls-tree", "-r", "-z", sha)
        entries = []
        for item in entries_raw.split("\0"):
            if not item:
                continue
            header, path = item.split("\t", 1)
            mode, _otype, blob_sha = header.split()
            if blob_sha not in blob_cache:
                content = subprocess.check_output(["git", "cat-file", "blob", blob_sha])
                created = api(
                    "POST",
                    f"/repos/{REPO}/git/blobs",
                    {"content": base64.b64encode(content).decode("ascii"), "encoding": "base64"},
                )
                blob_cache[blob_sha] = created["sha"]
            entries.append({"path": path, "mode": mode, "type": "blob", "sha": blob_cache[blob_sha]})
        tree = api("POST", f"/repos/{REPO}/git/trees", {"tree": entries})
        payload = {
            "message": message,
            "tree": tree["sha"],
            "author": {"name": name, "email": email, "date": date},
            "committer": {"name": name, "email": email, "date": date},
        }
        if parent_sha:
            payload["parents"] = [parent_sha]
        commit = api("POST", f"/repos/{REPO}/git/commits", payload)
        parent_sha = commit["sha"]
        print(f"[{idx}/{len(commits)}] {sha[:7]} -> {parent_sha[:7]}  {message}  ({len(entries)} files)", flush=True)

    try:
        api("PATCH", f"/repos/{REPO}/git/refs/heads/{BRANCH}", {"sha": parent_sha, "force": True})
    except RuntimeError:
        api("POST", f"/repos/{REPO}/git/refs", {"ref": f"refs/heads/{BRANCH}", "sha": parent_sha})
    print(f"PUSH OK: https://github.com/{REPO}  branch={BRANCH}  head={parent_sha[:7]}")


if __name__ == "__main__":
    main()
