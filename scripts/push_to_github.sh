#!/usr/bin/env bash
# 网络恢复后一键推送到 GitHub 并创建 PR（需已配置 git remote 与凭据）
# 用法：./scripts/push_to_github.sh <仓库URL> [分支名]
set -euo pipefail
cd "$(dirname "$0")/.."
REPO_URL="${1:?请提供 GitHub 仓库地址，例如 https://github.com/<user>/<repo>.git}"
BRANCH="${2:-main}"
if ! git remote get-url origin >/dev/null 2>&1; then
  git remote add origin "$REPO_URL"
else
  git remote set-url origin "$REPO_URL"
fi
git branch -M "$BRANCH"
git push -u origin "$BRANCH"
echo "推送完成。若需创建 PR，可在 GitHub 页面操作或使用 gh pr create。"
