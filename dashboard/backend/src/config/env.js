const path = require("path");
const dotenv = require("dotenv");
const { z } = require("zod");

dotenv.config({ path: path.resolve(__dirname, "../../.env") });

const envSchema = z.object({
  NODE_ENV: z.enum(["development", "test", "production"]).default("development"),
  PORT: z.coerce.number().int().min(1).max(65535).default(4000),
  HOST: z.string().default("0.0.0.0"),
  LOG_LEVEL: z.enum(["debug", "info", "warn", "error"]).default("info"),

  MODEL_SERVER_URL: z.string().url().default("http://localhost:8000"),
  MODEL_SERVER_API_KEY: z.string().optional().default(""),
  PUBLIC_API_KEY: z.string().optional().default(""),

  CORS_ALLOWED_ORIGINS: z.string().default("http://localhost:5173"),

  REQUEST_TIMEOUT_MS: z.coerce.number().int().min(1000).max(600000).default(180000),
  HEALTH_TIMEOUT_MS: z.coerce.number().int().min(500).max(60000).default(10000),
  MAX_REQUEST_SIZE: z.string().default("1mb"),
  MAX_UPLOAD_SIZE_MB: z.coerce.number().min(0.1).max(20).default(2),

  RATE_LIMIT_WINDOW_MS: z.coerce.number().int().min(1000).default(60000),
  RATE_LIMIT_MAX_REQUESTS: z.coerce.number().int().min(1).default(30),
  INFERENCE_RATE_LIMIT_MAX_REQUESTS: z.coerce.number().int().min(1).default(15),

  SERVE_FRONTEND: z.enum(["true", "false"]).optional().default("false"),
  FRONTEND_DIST_DIR: z.string().optional().default(""),
  TRUST_PROXY: z.coerce.number().int().min(0).max(5).default(1),
});

function loadConfig(overrides = {}) {
  const merged = { ...process.env, ...overrides };
  const parsed = envSchema.safeParse(merged);
  if (!parsed.success) {
    const details = parsed.error.issues.map((i) => `${i.path.join(".")}: ${i.message}`).join("; ");
    throw new Error(`Invalid backend environment configuration: ${details}`);
  }

  const cfg = parsed.data;
  if (cfg.NODE_ENV === "production" && !cfg.MODEL_SERVER_API_KEY.trim()) {
    throw new Error(
      "MODEL_SERVER_API_KEY is required when NODE_ENV=production to authenticate gateway-to-model-server traffic."
    );
  }

  return {
    ...cfg,
    isProduction: cfg.NODE_ENV === "production",
    corsOrigins: cfg.CORS_ALLOWED_ORIGINS.split(",")
      .map((s) => s.trim())
      .filter(Boolean),
    maxUploadBytes: Math.floor(cfg.MAX_UPLOAD_SIZE_MB * 1024 * 1024),
    serveFrontend: cfg.SERVE_FRONTEND === "true",
    frontendDistDir: cfg.FRONTEND_DIST_DIR.trim()
      ? path.resolve(cfg.FRONTEND_DIST_DIR.trim())
      : path.resolve(__dirname, "../../../frontend/dist"),
  };
}

module.exports = { loadConfig };
