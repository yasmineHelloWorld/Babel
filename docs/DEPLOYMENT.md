# Deployment

## Supported local deployment

The backend container runs as a non-root user, writes JSONL experiment logs to `/app/runs`, serves the frontend bundle, and exposes port 8000. Docker Compose persists run logs. The optional monitoring profile adds Prometheus and Grafana.

```powershell
Copy-Item .env.example .env
docker compose up --build
```

For monitoring, set a unique `GRAFANA_ADMIN_PASSWORD` in `.env`, then run `docker compose -f docker-compose.yml -f docker-compose.monitoring.yml --profile monitoring up --build`. Do not expose Grafana or Prometheus publicly without authentication and network controls.

## Environment configuration

Use the `BABEL_*` variables in `.env.example` for environment-specific runtime settings. Production should set `BABEL_ENV=production`, explicit HTTPS frontend origins in `BABEL_ALLOWED_ORIGINS`, a persistent writable `BABEL_LOG_DIR`, and an OTLP endpoint only when a collector is operated. Inject secrets through the hosting platform; keep them out of checked-in files. Terminate TLS at a trusted proxy and preserve the external host and scheme. Restrict inbound access to the app and monitoring endpoints.

## CI artifacts and deployment gate

Every push and pull request runs tests, lint/security checks, a Python package build, and a Docker image build. Version tags publish the container to GitHub Container Registry. Protect the default branch and configure GitHub Environments with required reviewers before production deployment.

**No production hosting target or deployment credentials are defined in this repository.** Therefore CI publishes a versioned image but does not pretend to deploy it. Before adding an automated deploy job, select the hosting platform, define staging and production environments, configure health-check/rollback commands, and add credentials as protected environment secrets. A release can be rolled back by redeploying the previous immutable image tag; local Compose deployments can restore the previous image and retain the named run-log volume.

## Recovery and retention

The application has no database. The main persistent state is `runs/*.jsonl` plus the research framework's run directories and downloaded datasets. Back up run artifacts and datasets according to their reproducibility value and available storage. A clean service restart is safe; model weights in the interactive backend are in memory and restart from the configured seed. Research experiment checkpoints are separate files and should be backed up before replacing them.
