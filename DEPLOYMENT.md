# OSINT Engine — free deployment

This deployment profile deliberately runs a **single lightweight FastAPI web service** on Render, the React dashboard on Vercel, and PostgreSQL on Supabase. It does not install the optional transformer/model dependencies.

## 1. Supabase PostgreSQL

1. Create a Supabase project.
2. Open **Project Settings → Database → Connection string**.
3. Prefer the **Session pooler** connection string for a long-lived asyncpg pool. Use the URI form and copy the full connection string into Render as `DATABASE_URL`.
4. Set `DATABASE_SSL=true`.
5. In the Supabase SQL Editor, run `infra/init.sql` once. Confirm the `vector` extension is available for the project.
6. Never put the database password in Git or in a frontend environment variable.

The backend also calls idempotent schema creation at startup. If the Supabase database role cannot create extensions, enable `vector` from the Supabase dashboard first and then deploy.

## 2. Render API

1. Import this repository at <https://dashboard.render.com/blueprints>.
2. Render detects `render.yaml` and creates the `osint-engine-api` free web service.
3. Set the prompted environment variables:
   - `DATABASE_URL`: Supabase Session Pooler URI.
   - `OPENROUTER_API_KEY`: hosted inference key.
   - `HF_API_TOKEN`: optional hosted embedding token; leave empty if not configured.
   - `CORS_ALLOWED_ORIGINS`: exact Vercel origin, e.g. `https://your-project.vercel.app` (no trailing slash). Add a custom domain as a comma-separated second origin if needed.
4. Deploy and wait for `GET /health` to return `{"status":"ok","ready":true,"db":true,...}`.

The free Render web service may sleep when idle. The first request after inactivity can be slow. This is a platform limitation, not an inference optimization issue.

### Free-tier scope

This blueprint intentionally does **not** create Redis or a Celery worker. The synchronous compatibility endpoint `POST /verify` is the supported free-tier path. The queued `POST /v1/verify`, job polling, and WebSocket workflow require a reachable Redis instance and a running Celery worker; do not advertise those routes as available in this deployment profile.

## 3. Vercel frontend

1. Import `Omiiii04/OSINT-Engine` at <https://vercel.com/new>.
2. Set **Root Directory** to `frontend`.
3. Framework preset: **Create React App**.
4. Build command: `npm run build`.
5. Output directory: `build`.
6. Add `REACT_APP_API_URL` with the Render service URL, for example `https://osint-engine-api.onrender.com`.
7. Deploy. Copy the final Vercel origin into Render's `CORS_ALLOWED_ORIGINS` and redeploy the API.

Confirm the frontend reads `REACT_APP_API_URL` in its API client before deploying. Do not add provider API keys to Vercel; browser code must only receive the public API base URL.

## 4. Hosted inference and secrets

- Keep `PRELOAD_LOCAL_MODELS=false` and `LM_STUDIO_ENABLED=false`.
- Do not install `requirements-ml.txt` in the Render API service.
- Store provider keys only in Render environment variables.
- A provider key can be valid while a provider request still fails due to quota, model availability, permissions, request format, or rate limits. Check provider-specific backend logs and response status.
- The deterministic fallback must remain available when hosted inference is unavailable. Do not silently turn a failed provider response into a supporting stance.

## 5. Health and smoke tests

- `GET /health/live`: process liveness only.
- `GET /health`: database-aware readiness. Redis is optional for synchronous verification.
- Submit a test claim through `POST /verify`.
- Check that the response includes evidence URLs, source metadata, verdict trace, and processing time.
- Check browser developer tools for CORS errors if the frontend cannot call the API.

## 6. Verdict confidence semantics

The current deterministic confidence output is an **evidence-strength heuristic**, not a calibrated probability that a claim is true. Do not describe a score such as 0.82 as an 82% probability until it has been calibrated against a labelled, held-out claim dataset (e.g. reliability curves, Brier score, and expected calibration error).

The next evaluation milestone is to build a versioned dataset with independently annotated claims and measure retrieval quality, macro-F1, abstention, and latency before changing verdict thresholds.
