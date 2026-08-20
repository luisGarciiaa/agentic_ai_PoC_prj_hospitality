#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

PATTERN='-----BEGIN (RSA|DSA|EC|OPENSSH|PGP|PRIVATE) PRIVATE KEY-----|AKIA[0-9A-Z]{16}|ASIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,}|AIza[0-9A-Za-z_-]{35}|xox[baprs]-[A-Za-z0-9-]{10,}'
MATCH_FILE="$(mktemp)"
trap 'rm -f "${MATCH_FILE}"' EXIT

found=0
while IFS= read -r -d '' file; do
  if grep -I -nE -- "${PATTERN}" "${file}" >>"${MATCH_FILE}"; then
    found=1
  fi
done < <(git ls-files -z -- ':!*.env.example' ':!SECURITY.md')

if [[ "${found}" -eq 1 ]]; then
  echo "Potential secret patterns found:"
  cat "${MATCH_FILE}"
  echo "Secret scan failed."
  exit 1
fi

echo "Secret scan passed."
