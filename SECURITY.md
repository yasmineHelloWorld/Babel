# Security policy

## Reporting a vulnerability

Please do not disclose exploitable issues in a public issue. Use GitHub's private vulnerability reporting for this repository when enabled, or contact the maintainers through the private channel associated with the repository. Include affected versions, impact, reproduction steps, and a suggested mitigation when known. Do not include real user data or secrets.

## Supported security controls

- WebSocket frames are schema validated, byte bounded, rate limited, and limited by active session count.
- Configure `BABEL_ALLOWED_ORIGINS` to an explicit list of trusted origins in deployed environments. An enabled allowlist rejects absent and nonmatching origins.
- HTTP responses receive security headers and a request correlation ID. Logs redact common secret fields and values.
- The service exposes only the experiment controls needed by the UI. Do not expose it directly to the public internet without TLS termination, an origin allowlist, network-level rate/connection controls, and an operational owner.
- Run `python -m pip_audit` and Bandit as part of CI. Update vulnerable dependencies through reviewed changes.

## Secrets and data

No credentials belong in Git, logs, metric labels, experiment configs, or generated run artifacts. Use deployment-platform secrets for any future external service credentials. Run logs may contain experiment metrics and should follow the deployment's retention and access policy.
