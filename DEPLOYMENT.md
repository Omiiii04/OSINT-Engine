# OSINT Engine — free deployment with external Redis

This profile runs the React dashboard on Vercel, a lightweight FastAPI API on Render, PostgreSQL on Supabase, and Redis on Redis Cloud. It avoids the optional heavyweight transformer/model dependencies.

## 1. Supabase PostgreSQL

1. Create a Supabase project.
2. Open **Project Settings → Database → Connection string**.
3. Prefer the **Session pooler** connection string for a long-lived asyncpg pool. Use the URI form and copy the full connection string into Render as `DATABASE_URL`.
4. Set `DATABASE_SSL=true`.
5. In the Supabase SQL Editor, run `infra/init.sql` once. Confirm the `vector` extension is available for the project.
6. Never put the database password in Git or in a frontend environment variable.

The backend also calls idempotent schema creation at startup. If the Supabase database role cannot create extensions, enable `vector` from the Supabase dashboard first and then deploy.

## 2. Redis Cloud

Redis is used by the backend for result caching, job state, Celery's broker/result backend, and WebSocket stage events.

1. In Redis Cloud, open your database and select **Connect** to get the exact endpoint, port, username, and password.
2. Use the generated connection URI as Render's `REDIS_URL`. Use `rediss://` only when TLS is enabled for that Redis database; otherwise use `redis://`. Do not assume the port is 6379.
3. URL-encode special characters in the username/password when building the URI manually.
4. Keep the URI private. Do not commit it to Git, paste it into frontend/Vercel variables, or share it in chat.
5. Verify the database's connection limit and access/network settings. A Redis `PING` from the app should succeed.

The backend's Redis client accepts both `redis://` and `rediss://` URLs. Redis Cloud free-tier TLS availability depends on the subscription; follow the connection mode shown for your database.

## 3. Render API

1. Import this repository at <https://dashboard.render.com/blueprints>.
2. Render detects `render.yaml` and creates the `osint-engine-api` free web service.
3. Set the prompted environment variables:
   - `DATABASE_URL`: Supabase Session Pooler URI.
   - `REDIS_URL`: Redis Cloud connection URI.
   - `OPENROUTER_API_KEY`: hosted inference key.
   - `HF_API_TOKEN`: optional hosted embedding token; leave empty if not configured.
   - `CORS_ALLOWED_ORIGINS`: exact Vercel origin, e.g. `https://your-project.vercel.app` (no trailing slash). Add a custom domain as a comma-separated second origin if needed.
4. Deploy and confirm `GET /health` reports both `"db":true` and `"redis":true`.

The free Render web service may sleep when idle. The first request after inactivity can be slow. Redis does not prevent the Render API service from spinning down.

### Free-tier and Celery scope

The free blueprint includes the API service and connects it to Redis Cloud. That enables Redis-backed caching and lets the app test Redis connectivity.

**Redis alone does not execute Celery tasks.** The queued `POST /v1/verify`, job polling, and WebSocket progress workflow need a continuously running Celery worker. Render does not provide a free compute plan for background workers; its lowest paid compute tier is currently $7/month.

To enable the queued workflow on Render, create a separate **Background Worker** from the same repository:
- Build command: `pip install -r requirements.txt`
- Start command: `cd backend && celery -A tasks:celery_app worker --loglevel=info --concurrency=1`
- Select the lowest paid worker compute plan.
- Configure the worker with the same `REDIS_URL`, `DATABASE_URL`, `DATABASE_SSL`, `OPENROUTER_API_KEY`, `OPENROUTER_MODEL`, `HF_API_TOKEN`, and relevant inference/source settings as the API service. Render services do not automatically share environment variables.

Until that worker is deployed and verified, treat `POST /verify` as the supported verification route. Do not expose the queued workflow as operational merely because Redis is reachable: without a consumer, tasks can remain queued.

## 4. Vercel frontend

1. Import `Omiiii04/OSINT-Engine` at <https://vercel.com/new>.
2. Set **Root Directory** to `frontend`.
3. Framework preset: **Create React App**.
4. Build command: `npm run build`.
5. Output directory: `build`.
6. Add `REACT_APP_API_URL` with the Render service URL, for example `https://osint-engine-api.onrender.com`.
7. Deploy. Copy the final Vercel origin into Render's `CORS_ALLOWED_ORIGINS` and redeploy the API.

Confirm the frontend reads `REACT_APP_API_URL` in its API client before deploying. Do not add database, Redis, or provider API keys to Vercel; browser code must only receive the public API base URL.

## 5. Hosted inference and source secrets

- Keep `PRELOAD_LOCAL_MODELS=false` and `LM_STUDIO_ENABLED=false`.
- Do not install `requirements-ml.txt` in the Render API service or worker.
- Store provider keys only in backend service environment variables.
- A provider key can be valid while a provider request still fails due to quota, model availability, permissions, request format, or rate limits. Check provider-specific backend logs and response status.
- The deterministic fallback must remain available when hosted inference is unavailable. Do not silently turn a failed provider response into a supporting stance.

## 6. Health and smoke tests

- `GET /health/live`: process liveness only.
- `GET /health`: database-aware readiness and Redis connectivity status.
- Submit a test claim through `POST /verify`.
- Check that the response includes evidence URLs, source metadata, verdict trace, and processing time.
- Check browser developer tools for CORS errors if the frontend cannot call the API.
- If Celery is enabled, submit one `POST /v1/verify` job and confirm the worker logs show it being consumed, the status reaches a terminal state, and WebSocket/polling receives the result.

## 7. Verdict confidence semantics

The current deterministic confidence output is an **evidence-strength heuristic**, not a calibrated probability that a claim is true. Do not describe a score such as 0.82 as an 82% probability until it has been calibrated against a labelled, held-out claim dataset (e.g. reliability curves, Brier score, and expected calibration error).

The next evaluation milestone is to build a versioned dataset with independently annotated claims and measure retrieval quality, macro-F1, abstention, and latency before changing verdict thresholds.
