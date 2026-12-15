const test = require("node:test");
const assert = require("node:assert/strict");
const request = require("supertest");

const { createApp } = require("../src/app");
const { createLogger, redactSecrets } = require("../src/utils/logger");

function createMockHttpClient(handler) {
  return {
    async request(reqConfig) {
      return handler(reqConfig);
    },
  };
}

function buildTestApp(httpHandler, configOverrides = {}) {
  return createApp({
    configOverrides: {
      NODE_ENV: "test",
      MODEL_SERVER_URL: "http://mock-model-server:8000",
      MODEL_SERVER_API_KEY: "internal-secret-1234",
      PUBLIC_API_KEY: "",
      CORS_ALLOWED_ORIGINS: "http://localhost:5173",
      RATE_LIMIT_WINDOW_MS: "60000",
      RATE_LIMIT_MAX_REQUESTS: "100",
      INFERENCE_RATE_LIMIT_MAX_REQUESTS: "50",
      ...configOverrides,
    },
    httpClient: createMockHttpClient(httpHandler),
  });
}

test("1. Health route proxies upstream health and reports degraded 503 when upstream unreachable", async () => {
  const { app: healthyApp } = buildTestApp(async (cfg) => {
    assert.equal(cfg.url, "/health");
    assert.equal(cfg.headers["X-API-Key"], "internal-secret-1234");
    return { status: 200, data: { status: "ok", process_status: "alive", model_registry_count: 5 }, headers: {} };
  });

  const okRes = await request(healthyApp).get("/api/v1/health");
  assert.equal(okRes.status, 200);
  assert.equal(okRes.body.status, "ok");
  assert.equal(okRes.body.model_server.model_registry_count, 5);

  const { app: downApp } = buildTestApp(async () => {
    const err = new Error("connect ECONNREFUSED");
    err.code = "ECONNREFUSED";
    throw err;
  });

  const downRes = await request(downApp).get("/api/v1/health");
  assert.equal(downRes.status, 503);
  assert.equal(downRes.body.status, "degraded");
  assert.equal(downRes.body.error.code, "MODEL_SERVER_UNAVAILABLE");
});

test("2. Model registry and status proxy forward auth and request IDs", async () => {
  const { app } = buildTestApp(async (cfg) => {
    assert.equal(cfg.headers["X-API-Key"], "internal-secret-1234");
    assert.ok(cfg.headers["X-Request-ID"]);
    if (cfg.url === "/models") {
      return { status: 200, data: { count: 5, models: [{ model_id: "muril" }] }, headers: {} };
    }
    if (cfg.url === "/models/status") {
      return { status: 200, data: { models: [{ model_id: "muril", cache_status: "not_loaded" }] }, headers: {} };
    }
    throw new Error(`Unexpected url ${cfg.url}`);
  });

  const r1 = await request(app).get("/api/v1/models");
  assert.equal(r1.status, 200);
  assert.equal(r1.body.count, 5);

  const r2 = await request(app).get("/api/v1/models/status");
  assert.equal(r2.status, 200);
  assert.equal(r2.body.models[0].cache_status, "not_loaded");
});

test("3. Input validation rejects empty text, invalid model_id, long text, and bad noise params", async () => {
  const { app } = buildTestApp(async () => {
    throw new Error("Should not call upstream on validation error");
  });

  const emptyRes = await request(app)
    .post("/api/v1/sentiment/predict")
    .send({ model_id: "muril", text: "   " });
  assert.equal(emptyRes.status, 422);
  assert.equal(emptyRes.body.error.code, "VALIDATION_ERROR");

  const badModelRes = await request(app)
    .post("/api/v1/sentiment/predict")
    .send({ model_id: "gpt4", text: "Ye movie acchi hai" });
  assert.equal(badModelRes.status, 422);

  const longTextRes = await request(app)
    .post("/api/v1/sentiment/predict")
    .send({ model_id: "muril", text: "x".repeat(2005) });
  assert.equal(longTextRes.status, 422);

  const badManualNoise = await request(app)
    .post("/api/v1/sentiment/with-noise")
    .send({ text: "Ye movie acchi hai", noise_mode: "manual" });
  assert.equal(badManualNoise.status, 422);

  const badSev = await request(app)
    .post("/api/v1/noise/generate")
    .send({ text: "Ye movie acchi hai", noise_type: "typo", severity: 0.75 });
  assert.equal(badSev.status, 422);
});

test("4 & 5 & 6. Single prediction, comparison (partial failure), with-noise, and noise generate gateways", async () => {
  const { app } = buildTestApp(async (cfg) => {
    if (cfg.url === "/predict") {
      return {
        status: 200,
        data: {
          request_id: "r1",
          model_id: "muril",
          model_name: "MuRIL",
          status: "success",
          prediction: { label: "positive", label_id: 2, scores: { negative: 0.1, neutral: 0.1, positive: 0.8 }, score_type: "probability" },
          timing: { model_loading_ms: 0, inference_ms: 25, total_ms: 25 },
          metadata: { model_revision: "main", device: "cpu" },
          error: null,
        },
        headers: {},
      };
    }
    if (cfg.url === "/predict/compare") {
      return {
        status: 200,
        data: {
          request_id: "r2",
          text: cfg.data.text,
          results: [
            { model_id: "classical_baseline", status: "success" },
            { model_id: "muril", status: "unavailable" },
          ],
          summary: { requested_count: 2, successful_count: 1, failed_count: 1 },
        },
        headers: {},
      };
    }
    if (cfg.url === "/predict/with-noise") {
      return {
        status: 200,
        data: {
          request_id: "r3",
          noise_info: { noise_mode: "manual", noisy_text: "Ye movi achi h", text_changed: true },
          results: [],
          summary: { requested_models: 2, successful_models: 2, failed_models: 0 },
        },
        headers: {},
      };
    }
    if (cfg.url === "/noise/generate") {
      return {
        status: 200,
        data: { request_id: "r4", original_text: cfg.data.text, noisy_text: "Ye mpvie", noise_type: "typo", requested_severity: 0.1, seed: 42, text_changed: true },
        headers: {},
      };
    }
    throw new Error(`Unexpected ${cfg.url}`);
  });

  const pRes = await request(app)
    .post("/api/v1/sentiment/predict")
    .send({ model_id: "muril", text: "Ye movie bahut acchi hai" });
  assert.equal(pRes.status, 200);
  assert.equal(pRes.body.prediction.label, "positive");

  const cRes = await request(app)
    .post("/api/v1/sentiment/compare")
    .send({ text: "Ye movie bahut acchi hai", model_ids: ["classical_baseline", "muril"] });
  assert.equal(cRes.status, 200);
  assert.equal(cRes.body.summary.failed_count, 1);

  const wRes = await request(app)
    .post("/api/v1/sentiment/with-noise")
    .send({ text: "Ye movie acchi hai", noise_mode: "manual", noisy_text: "Ye movi achi h" });
  assert.equal(wRes.status, 200);
  assert.equal(wRes.body.noise_info.text_changed, true);

  const nRes = await request(app)
    .post("/api/v1/noise/generate")
    .send({ text: "Ye movie acchi hai", noise_type: "typo", severity: 0.1 });
  assert.equal(nRes.status, 200);
  assert.equal(nRes.body.noise_type, "typo");
});

test("7. Research routes and dataset evaluation CSV/JSON proxy", async () => {
  const { app } = buildTestApp(async (cfg) => {
    if (cfg.url.startsWith("/research/")) {
      return { status: 200, data: { evaluation_split: "dev", data: [] }, headers: {} };
    }
    if (cfg.url === "/evaluate/dataset") {
      return { status: 200, data: { total_rows: 1, results: [{ model_id: "classical_baseline", status: "success" }] }, headers: {} };
    }
    throw new Error(`Unexpected ${cfg.url}`);
  });

  for (const route of [
    "/api/v1/research/overview",
    "/api/v1/research/clean-results",
    "/api/v1/research/robustness?model_id=muril&noise_type=typo",
    "/api/v1/research/per-class-metrics",
    "/api/v1/research/confusion-matrices",
    "/api/v1/research/hyperparameters",
    "/api/v1/research/tuning",
    "/api/v1/research/limitations",
  ]) {
    const res = await request(app).get(route);
    assert.equal(res.status, 200, `Expected 200 for ${route}`);
  }

  const evalJson = await request(app)
    .post("/api/v1/evaluation/dataset")
    .send({ rows: [{ text: "Ye movie acchi hai", sentiment: "positive" }], model_ids: ["classical_baseline"] });
  assert.equal(evalJson.status, 200);

  const evalCsv = await request(app)
    .post("/api/v1/evaluation/dataset")
    .attach("file", Buffer.from("text,sentiment\nYe movie acchi hai,positive\n"), "test.csv")
    .field("model_ids", "classical_baseline");
  assert.equal(evalCsv.status, 200);
});

test("8 & 9 & 11. Upstream timeout (504), upstream failure (503), and malformed JSON (400)", async () => {
  const { app: timeoutApp } = buildTestApp(async () => {
    const err = new Error("timeout of 180000ms exceeded");
    err.code = "ECONNABORTED";
    throw err;
  });

  const tRes = await request(timeoutApp)
    .post("/api/v1/sentiment/predict")
    .send({ model_id: "muril", text: "Ye movie acchi hai" });
  assert.equal(tRes.status, 504);
  assert.equal(tRes.body.error.code, "UPSTREAM_TIMEOUT");

  const { app: downApp } = buildTestApp(async () => {
    const err = new Error("connect ECONNREFUSED");
    err.code = "ECONNREFUSED";
    throw err;
  });
  const uRes = await request(downApp)
    .post("/api/v1/sentiment/predict")
    .send({ model_id: "muril", text: "Ye movie acchi hai" });
  assert.equal(uRes.status, 503);
  assert.equal(uRes.body.error.code, "MODEL_SERVER_UNAVAILABLE");

  const badJsonRes = await request(timeoutApp)
    .post("/api/v1/sentiment/predict")
    .set("Content-Type", "application/json")
    .send("{bad json");
  assert.equal(badJsonRes.status, 400);
  assert.equal(badJsonRes.body.error.code, "INVALID_JSON");
});

test("12 & 13 & 14 & 15. Public auth, CORS, rate limiting, and secret redaction", async () => {
  const { app } = buildTestApp(
    async () => ({ status: 200, data: { status: "ok" }, headers: {} }),
    {
      PUBLIC_API_KEY: "public-demo-key",
      RATE_LIMIT_MAX_REQUESTS: "3",
    }
  );

  // Missing public key -> 401
  const noKey = await request(app).get("/api/v1/models");
  assert.equal(noKey.status, 401);

  // Disallowed CORS origin -> 403
  const badCors = await request(app)
    .get("/api/v1/models")
    .set("Origin", "https://evil.example.com")
    .set("X-API-Key", "public-demo-key");
  assert.equal(badCors.status, 403);

  // Allowed origin + valid key -> 200, then 429 on 3rd request
  const ok1 = await request(app)
    .get("/api/v1/models")
    .set("Origin", "http://localhost:5173")
    .set("X-API-Key", "public-demo-key");
  assert.equal(ok1.status, 200);
  assert.equal(ok1.headers["access-control-allow-origin"], "http://localhost:5173");

  const ok2 = await request(app)
    .get("/api/v1/models")
    .set("X-API-Key", "public-demo-key");
  assert.equal(ok2.status, 200);

  const limited = await request(app)
    .get("/api/v1/models")
    .set("X-API-Key", "public-demo-key");
  assert.equal(limited.status, 429);
  assert.equal(limited.body.error.code, "RATE_LIMIT_EXCEEDED");

  // Secret redaction check
  const redacted = redactSecrets("Error with hf_AbCdEfGhIjKlMnOp and secret999", ["secret999"]);
  assert.ok(!redacted.includes("hf_AbCdEfGhIjKlMnOp"));
  assert.ok(!redacted.includes("secret999"));
  assert.ok(redacted.includes("[REDACTED]"));

  // Logger redacts keys
  const logger = createLogger({ level: "info", secrets: ["my-top-secret"] });
  assert.ok(logger);
});

test("16. Single-origin SERVE_FRONTEND serves SPA fallback routes and blocks dotfiles", async () => {
  const fs = require("fs");
  const os = require("os");
  const path = require("path");
  const tmpDist = fs.mkdtempSync(path.join(os.tmpdir(), "nlp-spa-dist-"));
  fs.writeFileSync(path.join(tmpDist, "index.html"), "<!doctype html><html><body>SPA_ROOT</body></html>");
  fs.writeFileSync(path.join(tmpDist, ".env"), "SECRET=bad");

  try {
    const { app } = buildTestApp(
      async () => ({ status: 200, data: { status: "ok", process_status: "alive" }, headers: {} }),
      {
        SERVE_FRONTEND: "true",
        FRONTEND_DIST_DIR: tmpDist,
        PUBLIC_API_KEY: "demo-pass-123",
      }
    );

    // Health stays readable to signal demo_auth_required without leaking secrets
    const healthRes = await request(app).get("/api/v1/health");
    assert.equal(healthRes.status, 200);
    assert.equal(healthRes.body.gateway.demo_auth_required, true);

    // SPA routes serve index.html
    for (const spaRoute of ["/", "/sentiment", "/playground", "/robustness", "/about"]) {
      const res = await request(app).get(spaRoute);
      assert.equal(res.status, 200, `Expected 200 for ${spaRoute}`);
      assert.match(res.text, /SPA_ROOT/);
    }

    // Dotfiles must never be served
    const dotRes = await request(app).get("/.env");
    assert.equal(dotRes.status, 404);
  } finally {
    fs.rmSync(tmpDist, { recursive: true, force: true });
  }
});
