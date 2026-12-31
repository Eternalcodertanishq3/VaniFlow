# Security Policy

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues or Discussions.

Instead, use GitHub's private **Security Advisories** feature on this repository (`Security → Advisories → Report a vulnerability`), or contact the maintainer privately through GitHub.

Include:
- A clear description of the issue and affected component/file
- Minimal reproduction steps (using dummy data — never real secrets or private media)
- Potential impact and suggested fix (if known)

## Scope & Security Notes

- Always run VaaniFlow with a strong `VAANIFLOW_API_KEY` in non-development environments.
- Keep `STRICT_PRIVACY_MODE=true` when you need to guarantee zero silent fallback to unauthenticated consumer endpoints.
- Never commit `.env` files, API keys, tokens, or private media.
- Dependency advisories in `requirements-core.lock` are continuously gated via `pip-audit`, `bandit`, `gitleaks`, and `trivy` in CI. See `README.md` for any known upstream advisories in optional neural dependencies.

## Supported Versions

| Version | Supported |
|---|---|
| `2.0.x` | ✅ Active |
| `< 2.0` | ❌ Upgrade to `2.0.x` |
