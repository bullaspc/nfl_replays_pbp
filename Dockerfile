# Cloud Run image: Streamlit on $PORT (8080).
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
# Cloudflare Web Analytics: put the beacon in Streamlit's own page (st.html and
# components run in sandboxed iframes, where it can't see the page).
COPY analytics.html /tmp/analytics.html
RUN python -c "import pathlib, streamlit; p = pathlib.Path(streamlit.__file__).parent / 'static' / 'index.html'; h = p.read_text(); s = pathlib.Path('/tmp/analytics.html').read_text(); assert '</head>' in h; 'cloudflareinsights' in h or p.write_text(h.replace('</head>', s + '</head>', 1))"
COPY . .
EXPOSE 8080
CMD ["sh", "-c", "exec streamlit run nfl_replay_app.py --server.port=${PORT:-8080} --server.address=0.0.0.0 --server.headless=true --browser.gatherUsageStats=false"]
