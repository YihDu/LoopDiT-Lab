# Private Dashboard Preview & Deployment

The `docs/site/` telemetry dashboard is a zero-build static bundle (`index.html`, `styles.css`, `app.js`, `data/dashboard.json`).

## 1. Refresh Dashboard Data

```bash
# Repo-only data
PYTHONPATH=. python scripts/export_site_data.py

# Or overlay local cluster results without committing them to git
PYTHONPATH=. python scripts/export_site_data.py \
  --results-dir /data/dyh/loopdit/principles \
  --output docs/site/data/dashboard.json
```

## 2. Option A: Instant Password-Protected Preview (`trycloudflare.com`, No Login Required)

No Cloudflare account login is needed. `scripts/serve_site.py` protects both HTML and `data/dashboard.json` with HTTP Basic Auth and optionally opens a `trycloudflare.com` HTTPS tunnel:

```bash
# Local only
python scripts/serve_site.py --port 8080

# Instant public HTTPS URL + single password (uses cloudflared Quick Tunnel)
python scripts/serve_site.py --port 8080 --password "your-passphrase" --tunnel
```

## 3. Option B: Persistent Cloudflare Pages + Access

1. Deploy `docs/site/` via CLI (`npx wrangler pages deploy docs/site --project-name loopdit-lab`) or Git integration (Build command: empty, Output directory: `docs/site`).
2. Optionally lock the `.pages.dev` domain under **Cloudflare Zero Trust → Access** (set Session Duration to 1 month or WARP/IP Bypass).
