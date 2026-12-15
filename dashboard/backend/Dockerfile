# Production-ready Dockerfile for Node.js Express API Gateway
# Can be built from repository root or dashboard/backend:
#   docker build -f dashboard/backend/Dockerfile -t nlp-noise-backend .

FROM node:22-alpine

ENV NODE_ENV=production \
    HOST=0.0.0.0 \
    PORT=4000

WORKDIR /app

COPY dashboard/backend/package*.json ./
RUN npm ci --omit=dev && npm cache clean --force

COPY dashboard/backend/src ./src

RUN addgroup -S appgroup && adduser -S appuser -G appgroup && \
    chown -R appuser:appgroup /app

USER appuser

EXPOSE 4000

HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD wget -qO- http://127.0.0.1:${PORT:-4000}/api/v1/health || exit 1

CMD ["node", "src/server.js"]
