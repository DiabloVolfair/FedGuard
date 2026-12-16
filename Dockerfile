# FedGuard image, shared by every container: the FL server, the 5 banks and the API.
# Each service runs a different command (see docker-compose.yml), and each one is given
# only the data it is allowed to see through its volume mounts.

# ---- stage 1: build the React dashboard --------------------------------------------
FROM node:20-alpine AS dashboard
WORKDIR /dashboard
COPY dashboard/package.json dashboard/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY dashboard/ ./
RUN npm run build

# ---- stage 2: Python runtime -------------------------------------------------------
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    FLWR_TELEMETRY_ENABLED=0 \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp/matplotlib
WORKDIR /app

# CPU build of PyTorch keeps the image small (containers do not use the GPU)
RUN pip install "torch>=2.2,<2.7" --index-url https://download.pytorch.org/whl/cpu
# runtime packages only: no notebooks, Kaggle CLI or Ray simulation extras
COPY requirements.txt .
RUN grep -vE '^(jupyter|kaggle)' requirements.txt | sed 's/flwr\[simulation\]/flwr/' > /tmp/req.txt \
 && pip install -r /tmp/req.txt

COPY fedguard/ fedguard/
COPY api/ api/
COPY experiments/*.py experiments/
COPY scripts/ scripts/
COPY --from=dashboard /dashboard/dist dashboard/dist
# files copied from your folder keep their permissions; make them readable for the
# non-root user the containers run as (docker-compose.yml: user FG_UID)
RUN mkdir -p data experiments/results && chmod -R a+rX /app && chmod -R a+rwX experiments

EXPOSE 8000 8080
CMD ["python", "-m", "api.main"]
