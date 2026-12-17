FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 STREAMLIT_BROWSER_GATHER_USAGE_STATS=false XDG_CACHE_HOME=/tmp/.cache MPLCONFIGDIR=/tmp/matplotlib TMPDIR=/tmp
WORKDIR /app
RUN useradd --create-home --uid 10001 appuser
COPY requirements.txt .
RUN python -m pip install --upgrade pip && pip install -r requirements.txt
COPY --chown=appuser:appuser . .
RUN mkdir -p /home/appuser/.streamlit && chown -R appuser:appuser /home/appuser/.streamlit
USER appuser
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3)"
CMD ["streamlit", "run", "app_fixed.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--server.maxUploadSize=20"]
