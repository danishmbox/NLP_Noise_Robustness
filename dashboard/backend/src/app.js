const fs = require("fs");
const path = require("path");
const express = require("express");
const cors = require("cors");
const helmet = require("helmet");
const swaggerUi = require("swagger-ui-express");

const { loadConfig } = require("./config/env");
const { openApiSpec } = require("./config/openapi");
const { createLogger } = require("./utils/logger");
const { requestIdMiddleware } = require("./middleware/requestId");
const { createPublicAuthMiddleware } = require("./middleware/auth");
const { createRateLimiters } = require("./middleware/rateLimit");
const { createErrorHandler } = require("./middleware/errorHandler");
const { ModelServerClient } = require("./services/modelServerClient");
const { createV1Router } = require("./routes/v1");

function createApp(options = {}) {
  const config = options.config || loadConfig(options.configOverrides || {});
  const logger =
    options.logger ||
    createLogger({
      level: config.LOG_LEVEL,
      secrets: [config.MODEL_SERVER_API_KEY, config.PUBLIC_API_KEY],
    });
  const modelServerClient = options.modelServerClient || new ModelServerClient(config, logger, options.httpClient);

  const app = express();
  app.disable("x-powered-by");
  app.set("trust proxy", config.TRUST_PROXY);

  app.use(requestIdMiddleware);
  const defaultCsp = helmet.contentSecurityPolicy.getDefaultDirectives();
  delete defaultCsp["upgrade-insecure-requests"];
  app.use(
    helmet({
      crossOriginResourcePolicy: { policy: "cross-origin" },
      contentSecurityPolicy: {
        directives: {
          ...defaultCsp,
          "img-src": ["'self'", "data:", "blob:"],
          "connect-src": ["'self'", "https:", "http://localhost:*", "http://127.0.0.1:*"],
        },
      },
    })
  );

  app.use(
    cors({
      origin(origin, callback) {
        // Allow server-to-server / curl / test requests with no Origin header
        if (!origin) return callback(null, true);
        if (config.corsOrigins.includes(origin)) {
          return callback(null, true);
        }
        const err = new Error(`Origin '${origin}' is not permitted by CORS policy.`);
        err.statusCode = 403;
        err.code = "CORS_FORBIDDEN";
        return callback(err);
      },
      methods: ["GET", "POST", "OPTIONS"],
      allowedHeaders: ["Content-Type", "X-API-Key", "X-Request-ID"],
      credentials: false,
    })
  );

  app.use(express.json({ limit: config.MAX_REQUEST_SIZE }));

  // Request metadata logging (never logs complete user sentences)
  app.use((req, res, next) => {
    const start = Date.now();
    res.on("finish", () => {
      logger.info("Gateway HTTP request", {
        request_id: req.requestId,
        method: req.method,
        path: req.originalUrl,
        status_code: res.statusCode,
        duration_ms: Date.now() - start,
      });
    });
    next();
  });

  // Public Swagger/OpenAPI docs
  app.get("/api-docs.json", (req, res) => res.json(openApiSpec));
  app.use("/api-docs", swaggerUi.serve, swaggerUi.setup(openApiSpec));

  const { generalLimiter, inferenceLimiter } = createRateLimiters(config);
  const publicAuth = createPublicAuthMiddleware(config);

  app.use("/api/v1", generalLimiter, publicAuth, createV1Router({ client: modelServerClient, config, inferenceLimiter }));

  // Optionally serve production React SPA build from same origin (for Cloudflare Tunnel / single-origin deployment)
  const indexHtmlPath = path.join(config.frontendDistDir, "index.html");
  if (config.serveFrontend && fs.existsSync(indexHtmlPath)) {
    app.use(
      express.static(config.frontendDistDir, {
        dotfiles: "deny",
        index: false,
        maxAge: "1h",
      })
    );
    app.get("*", (req, res, next) => {
      if (req.path.startsWith("/api/") || req.path.startsWith("/api-docs")) {
        return next();
      }
      if (req.path.split("/").some((seg) => seg.startsWith("."))) {
        return next();
      }
      if (path.extname(req.path)) {
        return next();
      }
      return res.sendFile(indexHtmlPath);
    });
  }

  app.use((req, res) => {
    res.status(404).json({
      request_id: req.requestId,
      error: {
        code: "NOT_FOUND",
        message: `Route '${req.method} ${req.originalUrl}' not found.`,
      },
    });
  });

  app.use(createErrorHandler(config, logger));

  return { app, config, logger, modelServerClient };
}

module.exports = { createApp };
