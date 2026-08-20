# Security Playbook

## If a secret is exposed

1. **Assume compromise immediately** and stop using the leaked value.
2. **Rotate/revoke the credential now** in the provider system (API key, token, DB password, cloud key, etc.).
3. **Remove the secret from the repository state**:
   - delete it from tracked files,
   - replace with placeholders in `*.example` files.
4. **Audit usage** (provider logs, GitHub audit/security alerts) for suspicious activity.
5. **Document impact and timeline** in the incident notes/issue.

## Immediate rotation checklist

- Rotate `AI_AGENTIC_API_KEY` and any other API tokens.
- Rotate database credentials used outside local ephemeral environments.
- Rotate any service account key material if exposed.
- Update local runtime environment variables and GitHub Actions secrets with the new values.

## Git history cleanup for already-exposed values

Removing a secret from the latest commit is not enough if it exists in history. Rewrite history and force-push if needed:

- Preferred: `git filter-repo`
- Alternative: BFG Repo-Cleaner

Typical `git filter-repo` flow:

1. Create a backup clone.
2. Run a replacement or path-removal rewrite (for example remove tracked `.env` files).
3. Force-push rewritten branches/tags.
4. Ask collaborators to re-clone or hard-reset.
5. Rotate credentials anyway (history rewrites do not invalidate leaked values).

## Safe secret storage

- Keep real secrets in **environment variables** (local shell, container runtime, secret manager).
- For CI/CD, use **GitHub Actions Secrets** (repository/organization secrets), not plaintext files in git.
- Commit only templates such as:
  - `bookings-db/.env.example`
  - `prj-docker-compose/.env.example`

## Local guardrail

Run the repository scanner before commit or before opening a PR:

```bash
./scripts/scan_secrets.sh
```

It checks for common high-risk patterns (private key headers and known token formats) and exits non-zero when matches are found.
