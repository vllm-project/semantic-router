ARG IMAGE_REGISTRY=docker.io/
ARG VLLM_SR_SOURCE_REVISION=unavailable
# The CLI's built-in catalog: its latest version is composed from recipes/, and the released snapshots are copied.
FROM --platform=$BUILDPLATFORM ${IMAGE_REGISTRY}library/python:3.11-slim-bookworm AS model-assets
RUN pip install --no-cache-dir PyYAML==6.0.3 jsonschema==4.26.0
WORKDIR /src
COPY config/catalog/ config/catalog/
COPY config/recipes/built-in/ config/recipes/built-in/
COPY recipes/ recipes/
COPY tools/catalog/ tools/catalog/
COPY tools/release/stage_model_catalog_package.py tools/release/
COPY src/vllm-sr/pyproject.toml src/vllm-sr/
COPY src/vllm-sr/cli/__init__.py src/vllm-sr/cli/model_bundle.py src/vllm-sr/cli/
COPY src/vllm-sr/cli/model_assets/__init__.py src/vllm-sr/cli/model_assets/
RUN python3 tools/release/stage_model_catalog_package.py

# Stage 0: Build DSL compiler WASM assets, once on the build machine: the
# output does not depend on the target platform.
FROM --platform=$BUILDPLATFORM ${IMAGE_REGISTRY}library/golang:1.25-alpine AS wasm-builder
WORKDIR /app/src/semantic-router

RUN apk add --no-cache git
# Pipe falls back to direct on any proxy error; comma only on 404 and 410
ENV GOPROXY="https://proxy.golang.org|direct"

COPY src/semantic-router/go.mod src/semantic-router/go.sum ./
COPY src/semantic-router/ ./
COPY dashboard/wasm/ /app/dashboard/wasm/

RUN go mod download
RUN CGO_ENABLED=0 GOOS=js GOARCH=wasm go build \
      -buildvcs=false \
      -ldflags="-s -w" \
      -o /build/signal-compiler.wasm \
      /app/dashboard/wasm/main_wasm.go && \
    if [ -f "$(go env GOROOT)/lib/wasm/wasm_exec.js" ]; then \
      cp "$(go env GOROOT)/lib/wasm/wasm_exec.js" /build/wasm_exec.js; \
    else \
      cp "$(go env GOROOT)/misc/wasm/wasm_exec.js" /build/wasm_exec.js; \
    fi

# Stage 1: Build frontend with Node.js
FROM --platform=$BUILDPLATFORM ${IMAGE_REGISTRY}library/node:20-alpine AS frontend-builder
WORKDIR /workspace/dashboard/frontend
COPY dashboard/frontend/package.json dashboard/frontend/package-lock.json dashboard/frontend/tsconfig.json dashboard/frontend/tsconfig.node.json dashboard/frontend/vite.config.ts ./
COPY dashboard/frontend/src ./src
COPY src/semantic-router/pkg/configschema/router-config-v0.5.schema.json /workspace/src/semantic-router/pkg/configschema/router-config-v0.5.schema.json
COPY dashboard/frontend/public ./public
COPY dashboard/frontend/index.html ./
COPY website/static/model-catalog/catalog.json /workspace/website/static/model-catalog/catalog.json
COPY --from=wasm-builder /build/signal-compiler.wasm /build/wasm_exec.js ./public/
# Use official npm registry to avoid mirror timeouts
RUN npm config set registry https://registry.npmjs.org/ && \
    npm ci --include=dev  # Use npm ci for deterministic, lockfile-based installs in CI
RUN npm run build

# Stage 2: Build backend with Go on the build machine. cgo links only
# go-sqlite3's bundled SQLite and glibc, so a build for the other
# architecture needs the target's C cross compiler and nothing else.
FROM --platform=$BUILDPLATFORM ${IMAGE_REGISTRY}library/golang:1.25-bookworm AS backend-builder
WORKDIR /app

# Use Go proxy for reliable downloads
# Pipe falls back to direct on any proxy error; comma only on 404 and 410
ENV GOPROXY="https://proxy.golang.org|direct"

# Use BuildKit-provided target platform arguments
ARG TARGETARCH
ARG TARGETOS
ARG DASHBOARD_VERSION

RUN set -eux; \
    apt_get_install_with_retry() { \
      for attempt in 1 2 3 4 5; do \
        if apt-get update && apt-get install -y --no-install-recommends "$@"; then \
          rm -rf /var/lib/apt/lists/*; \
          return 0; \
        fi; \
        echo "apt-get install failed (attempt ${attempt}/5), retrying..." >&2; \
        rm -rf /var/lib/apt/lists/*; \
        sleep $((attempt * 2)); \
      done; \
      return 1; \
    }; \
    packages="build-essential"; \
    case "$TARGETARCH/$(dpkg --print-architecture)" in \
      arm64/arm64|amd64/amd64) ;; \
      arm64/*) packages="$packages gcc-aarch64-linux-gnu libc6-dev-arm64-cross" ;; \
      amd64/*) packages="$packages gcc-x86-64-linux-gnu libc6-dev-amd64-cross" ;; \
    esac; \
    apt_get_install_with_retry $packages

# Copy src/semantic-router first (required by dashboard/backend/go.mod replace directive)
# Only copy the packages we actually need for dashboard backend builds - NOT pkg/cli which has extra deps
COPY src/semantic-router/go.mod src/semantic-router/go.sum /app/src/semantic-router/
COPY src/vllm-sr/pyproject.toml /app/src/vllm-sr/pyproject.toml
COPY src/semantic-router/pkg/admission/ /app/src/semantic-router/pkg/admission/
COPY src/semantic-router/pkg/apiregistry/ /app/src/semantic-router/pkg/apiregistry/
COPY src/semantic-router/pkg/catalog/ /app/src/semantic-router/pkg/catalog/
COPY src/semantic-router/pkg/clientauth/ /app/src/semantic-router/pkg/clientauth/
COPY src/semantic-router/pkg/config/ /app/src/semantic-router/pkg/config/
COPY src/semantic-router/pkg/configschema/ /app/src/semantic-router/pkg/configschema/
COPY src/semantic-router/pkg/consts/ /app/src/semantic-router/pkg/consts/
COPY src/semantic-router/pkg/dsl/ /app/src/semantic-router/pkg/dsl/
COPY src/semantic-router/pkg/extension/ /app/src/semantic-router/pkg/extension/
COPY src/semantic-router/pkg/fallback/ /app/src/semantic-router/pkg/fallback/
COPY src/semantic-router/pkg/headers/ /app/src/semantic-router/pkg/headers/
COPY src/semantic-router/pkg/inflight/ /app/src/semantic-router/pkg/inflight/
COPY src/semantic-router/pkg/k8s/configwriter/ /app/src/semantic-router/pkg/k8s/configwriter/
COPY src/semantic-router/pkg/llmprotocol/ /app/src/semantic-router/pkg/llmprotocol/
COPY src/semantic-router/pkg/modelinventory/ /app/src/semantic-router/pkg/modelinventory/
COPY src/semantic-router/pkg/modelruntime/connector/ /app/src/semantic-router/pkg/modelruntime/connector/
COPY src/semantic-router/pkg/modelservice/ /app/src/semantic-router/pkg/modelservice/
COPY src/semantic-router/pkg/observability/ /app/src/semantic-router/pkg/observability/
COPY src/semantic-router/pkg/openapischema/ /app/src/semantic-router/pkg/openapischema/
COPY src/semantic-router/pkg/presets/ /app/src/semantic-router/pkg/presets/
COPY src/semantic-router/pkg/principal/ /app/src/semantic-router/pkg/principal/
COPY src/semantic-router/pkg/publicmodels/ /app/src/semantic-router/pkg/publicmodels/
COPY src/semantic-router/pkg/routerreplay/redaction/ /app/src/semantic-router/pkg/routerreplay/redaction/
COPY src/semantic-router/pkg/routing/ /app/src/semantic-router/pkg/routing/
COPY src/semantic-router/pkg/spendbudget/ /app/src/semantic-router/pkg/spendbudget/
COPY src/semantic-router/pkg/startupstatus/ /app/src/semantic-router/pkg/startupstatus/
COPY src/semantic-router/pkg/trainingcontract/ /app/src/semantic-router/pkg/trainingcontract/
COPY src/semantic-router/pkg/systemone/ /app/src/semantic-router/pkg/systemone/
COPY src/semantic-router/pkg/systemonecodec/ /app/src/semantic-router/pkg/systemonecodec/
COPY src/semantic-router/pkg/systemoneprotocol/ /app/src/semantic-router/pkg/systemoneprotocol/
COPY src/semantic-router/pkg/tokencount/tokenizerspec/ /app/src/semantic-router/pkg/tokencount/tokenizerspec/
COPY src/semantic-router/pkg/upstream/ /app/src/semantic-router/pkg/upstream/
COPY src/semantic-router/pkg/utils/contentcoding/ /app/src/semantic-router/pkg/utils/contentcoding/
COPY src/semantic-router/pkg/utils/decisionmedia/ /app/src/semantic-router/pkg/utils/decisionmedia/
COPY src/semantic-router/pkg/configsnapshot/historylock/ /app/src/semantic-router/pkg/configsnapshot/historylock/
COPY src/semantic-router/pkg/websearch/ /app/src/semantic-router/pkg/websearch/
COPY src/semantic-router/pkg/wirejson/ /app/src/semantic-router/pkg/wirejson/

# Copy go.mod and go.sum first for better caching
COPY dashboard/backend/go.mod dashboard/backend/go.sum /app/dashboard/backend/
WORKDIR /app/dashboard/backend
RUN go mod download

# Copy source code and build
COPY dashboard/backend/ /app/dashboard/backend/
RUN PROJECT_VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' /app/src/vllm-sr/pyproject.toml | head -n1)" && \
    RESOLVED_DASHBOARD_VERSION="${DASHBOARD_VERSION:-${PROJECT_VERSION}-dev.container}" && \
    case "$TARGETARCH/$(dpkg --print-architecture)" in \
      arm64/arm64|amd64/amd64) ;; \
      arm64/*) export CC=aarch64-linux-gnu-gcc ;; \
      amd64/*) export CC=x86_64-linux-gnu-gcc ;; \
    esac && \
    CGO_ENABLED=1 GOOS=${TARGETOS} GOARCH=${TARGETARCH} go build \
      -ldflags="-w -s -X github.com/vllm-project/semantic-router/dashboard/backend/handlers.dashboardStatusVersion=${RESOLVED_DASHBOARD_VERSION}" \
      -o /app/dashboard-backend main.go

# The routing recipes and the catalog resources their composer reads, staged
# as the CLI's wheel carries them, for the recipe setup's describe and compose.
FROM --platform=$BUILDPLATFORM ${IMAGE_REGISTRY}library/python:3.11-slim-bookworm AS recipe-assets
WORKDIR /repo
COPY tools/release/stage_recipe_assets.py tools/release/
COPY recipes/ recipes/
COPY config/catalog/resources/ config/catalog/resources/
RUN python3 tools/release/stage_recipe_assets.py

# Stage 3: Final runtime image
FROM ${IMAGE_REGISTRY}library/python:3.11-slim-bookworm
ARG VLLM_SR_SOURCE_REVISION
ENV PYTHONPATH=/app
ENV VIRTUAL_ENV=/opt/vllm-sr-dashboard-venv
ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"
ENV VLLM_SR_SOURCE_REVISION=${VLLM_SR_SOURCE_REVISION}
ENV DEBIAN_FRONTEND=noninteractive
RUN set -eux; \
    apt_get_install_with_retry() { \
      for attempt in 1 2 3 4 5; do \
        if apt-get update && apt-get install -y --no-install-recommends "$@"; then \
          rm -rf /var/lib/apt/lists/*; \
          return 0; \
        fi; \
        echo "apt-get install failed (attempt ${attempt}/5), retrying..." >&2; \
        rm -rf /var/lib/apt/lists/*; \
        sleep $((attempt * 2)); \
      done; \
      return 1; \
    }; \
    apt_get_install_with_retry ca-certificates curl git gosu libseccomp2 wget
WORKDIR /app
COPY --from=backend-builder /app/dashboard-backend /app/dashboard-backend
COPY --from=backend-builder /app/dashboard-backend /usr/local/bin/dashboard-backend
COPY --from=frontend-builder /workspace/dashboard/frontend/dist /app/frontend
COPY src/vllm-sr/requirements.txt /app/requirements.txt
# Public version metadata is imported by the nonroot Python catalog exporter.
# Do not inherit restrictive permissions from a caller's build context.
COPY --chmod=0444 src/vllm-sr/pyproject.toml /app/pyproject.toml
COPY src/vllm-sr/cli/ /app/cli/
COPY src/semantic-router/pkg/configschema/router-config-v0.5.schema.json /app/cli/config_schema/router-config-v0.5.schema.json
COPY --from=model-assets /src/src/vllm-sr/cli/model_assets/ /app/cli/model_assets/
COPY --from=recipe-assets /repo/src/vllm-sr/cli/recipe_assets/ /app/cli/recipe_assets/
COPY config/fragments/algorithm/selection/latency-aware.yaml /app/cli/proposal_assets/fragments/algorithm/selection/latency-aware.yaml
COPY src/vllm-sr/start-dashboard.sh /app/start-dashboard.sh
COPY src/vllm-sr/cli/templates/tools_db.json /app/config/tools_db.json
COPY config/knowledge_bases/ /app/config/knowledge_bases/
# Copy entrypoint script
COPY dashboard/backend/entrypoint.sh /app/entrypoint.sh
COPY dashboard/backend/entrypoint_permissions.py /app/entrypoint_permissions.py
RUN python3 -m venv "${VIRTUAL_ENV}" && \
    "${VIRTUAL_ENV}/bin/pip" install --no-cache-dir --upgrade pip && \
    "${VIRTUAL_ENV}/bin/pip" install --no-cache-dir -r /app/requirements.txt "psycopg[binary]>=3.2,<4" && \
    chmod +x /app/entrypoint.sh /app/entrypoint_permissions.py /app/start-dashboard.sh
RUN groupadd --gid 65532 nonroot && \
    useradd --uid 65532 --gid 65532 --create-home --shell /usr/sbin/nologin nonroot && \
    install -d -o nonroot -g root -m 0770 /app/data && \
    find /app/frontend -type d -exec chmod 0755 {} + && \
    find /app/frontend -type f -exec chmod 0644 {} + && \
    chown -R root:root /app/cli && \
    find /app/cli -type d -exec chmod 0555 {} + && \
    find /app/cli -type f -exec chmod 0444 {} + && \
    chown -R root:root /app/config && \
    find /app/config -type d -exec chmod 0755 {} + && \
    find /app/config -type f -exec chmod 0644 {} + && \
    chown root:root \
      /app/entrypoint.sh \
      /app/entrypoint_permissions.py \
      /app/start-dashboard.sh \
      /app/dashboard-backend \
      /usr/local/bin/dashboard-backend && \
    chmod 0755 \
      /app/entrypoint.sh \
      /app/entrypoint_permissions.py \
      /app/start-dashboard.sh \
      /app/dashboard-backend \
      /usr/local/bin/dashboard-backend
# Exercise the same interpreter, user and isolated working directory as the
# catalog and built-in recipe HTTP handlers. A root-only smoke test misses
# unreadable package data.
RUN cd /tmp && gosu nonroot python3 -m cli.model_catalog_export >/dev/null
RUN cd /tmp && gosu nonroot python3 -m cli.builtin_recipes_json list >/dev/null
# Without its catalog the composer describes models without their facts, so
# check for a context window.
RUN cd /tmp && echo '{"selection": {"recipe": "software-engineering"}}' | \
    gosu nonroot python3 -m cli.recipe_setup_json describe | \
    python3 -c 'import json, sys; groups = json.load(sys.stdin)["groups"]; sys.exit(0 if any(p.get("facts", {}).get("context_window_size") for g in groups for p in g["positions"]) else "the recipe setup found no model catalog")'
# This directory contains only bundled public ToolsDB and knowledge-base
# assets at build time. Keep them readable under a restrictive build context
# umask without changing mounted runtime configuration or user state.
RUN gosu nonroot find /app/config -type f -exec head -c 0 {} + >/dev/null
EXPOSE 8700
# Note: We run as root initially so entrypoint can fix ownership/permissions, then switch to nonroot
ENTRYPOINT ["/app/entrypoint.sh"]
# The listen port comes from DASHBOARD_PORT (default 8700), so a deployment can
# move it without replacing this command; -port still overrides it.
CMD ["/app/dashboard-backend", "-static=/app/frontend", "-config=/app/config/config.yaml"]
