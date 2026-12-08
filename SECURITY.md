# Security policy

## Reporting a vulnerability
Open a private security advisory on GitHub (Security tab → Report a vulnerability). Please do not file public issues for vulnerabilities.

## Red-team findings and fixes
A red-team pass ([`tests/test_red_team.py`](tests/test_red_team.py)) found and fixed:

| Finding | Fix |
|---------|-----|
| `model_name` allowed path traversal and loading a pickle from any directory (arbitrary code execution, demonstrated) | Strict name regex, directory confinement, SHA-256 checksum verified before `joblib.load`; unsigned models refused unless `LEADSCORE_ALLOW_UNSIGNED_MODELS` is set |
| `delete_model` could `rmtree` outside `models/` | Same name validation and confinement |
| API accepted invalid categories, negatives, NaN/inf and booleans as numbers | Typed Pydantic validation (422), `allow_inf_nan=False`, strict types |
| Validation errors echoed attacker input | Custom handler returns field + message only |
| Validation `HTTPException`s were wrapped in 500s | Re-raised unchanged |
| Shared thread pool broke after app restart | Pool created per lifespan |
| Unbounded batch size | 1–1000 leads |

## Hardening in place
Optional API key (constant-time compare), explicit CORS origins, non-root container with read-only filesystem and dropped capabilities, bandit + pip-audit in CI, secrets only via environment variables.

## Known limits
Model files remain pickle-based; only load models you trained yourself. The API has no rate limiting; put it behind a gateway when exposed publicly.
