# Private Dashboard Deployment (Cloudflare Pages + Cloudflare Access)

The `docs/site/` telemetry dashboard is a zero-build static bundle (`index.html`, `styles.css`, `app.js`, `data/dashboard.json`).

## 1. Refresh Dashboard Data Locally

After new experiments or evaluations land, regenerate `docs/site/data/dashboard.json`:

```bash
# Public/repo-only data
PYTHONPATH=. python scripts/export_site_data.py

# Or overlay private local cluster results (never committed to git if kept outside repo)
PYTHONPATH=. python scripts/export_site_data.py \
  --results-dir /data/dyh/loopdit/principles \
  --output docs/site/data/dashboard.json
```

## 2. Deploy to Cloudflare Pages

### Option A: Direct CLI Deploy (Recommended for Private Overlays)
```bash
npx wrangler pages deploy docs/site --project-name loopdit-lab
```

### Option B: Git Integration
1. In Cloudflare Dashboard → **Workers & Pages** → **Create** → **Pages** → connect `LoopDiT-Lab`.
2. Set **Build command**: *(leave empty)*, **Build output directory**: `docs/site`.

## 3. Lock Down with Cloudflare Zero Trust Access (Free)

1. Open **Cloudflare Zero Trust** → **Access** → **Applications** → **Add an application** → **Self-hosted**.
2. Set **Application domain** to your Pages URL (e.g., `loopdit-lab.pages.dev` or a custom subdomain).
3. Add an **Allow** policy restricting access to your email(s) (One-time PIN or GitHub OAuth).
4. Unauthenticated visitors cannot load the HTML or `data/dashboard.json`.
