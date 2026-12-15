const axios = require("axios");
const FormData = require("form-data");
const { redactSecrets } = require("../utils/logger");

class UpstreamServiceError extends Error {
  constructor({ statusCode, code, message, retryable = false, upstreamPayload = null }) {
    super(message);
    this.name = "UpstreamServiceError";
    this.isUpstreamError = true;
    this.statusCode = statusCode;
    this.code = code;
    this.retryable = retryable;
    this.upstreamPayload = upstreamPayload;
  }
}

class ModelServerClient {
  constructor(config, logger, httpClient = null) {
    this.config = config;
    this.logger = logger;
    this.http =
      httpClient ||
      axios.create({
        baseURL: config.MODEL_SERVER_URL.replace(/\/+$/, ""),
        timeout: config.REQUEST_TIMEOUT_MS,
        headers: {
          Accept: "application/json",
        },
      });
  }

  _authHeaders(requestId, extraHeaders = {}) {
    const headers = { ...extraHeaders };
    if (requestId) {
      headers["X-Request-ID"] = requestId;
    }
    if (this.config.MODEL_SERVER_API_KEY && this.config.MODEL_SERVER_API_KEY.trim()) {
      headers["X-API-Key"] = this.config.MODEL_SERVER_API_KEY.trim();
    }
    return headers;
  }

  _normalizeAxiosError(error, operationName) {
    const secrets = [this.config.MODEL_SERVER_API_KEY, this.config.PUBLIC_API_KEY];

    if (error.code === "ECONNABORTED" || error.code === "ETIMEDOUT" || /timeout/i.test(error.message || "")) {
      return new UpstreamServiceError({
        statusCode: 504,
        code: "UPSTREAM_TIMEOUT",
        message: `Model inference server timed out during ${operationName}. Lazy model loading or CPU inference may exceed the configured timeout (${this.config.REQUEST_TIMEOUT_MS}ms).`,
        retryable: true,
      });
    }

    if (!error.response) {
      return new UpstreamServiceError({
        statusCode: 503,
        code: "MODEL_SERVER_UNAVAILABLE",
        message: `Model inference server is unreachable during ${operationName}. Ensure the FastAPI service is running.`,
        retryable: true,
      });
    }

    const status = error.response.status;
    const data = error.response.data;

    // If FastAPI returned a structured StandardPredictionResponse on /predict failure (503/504/500)
    if (data && typeof data === "object" && data.model_id && data.status && data.prediction) {
      return { isPassthroughResponse: true, statusCode: status, payload: data };
    }

    let detailMessage = `Upstream model server returned HTTP ${status}.`;
    if (data && typeof data === "object") {
      if (typeof data.detail === "string") detailMessage = data.detail;
      else if (data.error && typeof data.error.message === "string") detailMessage = data.error.message;
    }

    return new UpstreamServiceError({
      statusCode: status === 401 || status === 403 ? 502 : status,
      code: status === 401 || status === 403 ? "UPSTREAM_AUTH_FAILED" : "UPSTREAM_HTTP_ERROR",
      message: redactSecrets(detailMessage, secrets),
      retryable: status >= 500,
      upstreamPayload: status >= 400 && status < 500 ? data : null,
    });
  }

  async _request(method, url, { data = undefined, params = undefined, requestId = null, timeout = undefined, headers = {}, responseType = "json", allowIdempotentRetry = false } = {}) {
    const reqConfig = {
      method,
      url,
      data,
      params,
      timeout: timeout || this.config.REQUEST_TIMEOUT_MS,
      headers: this._authHeaders(requestId, headers),
      responseType,
    };

    const maxAttempts = allowIdempotentRetry && method.toUpperCase() === "GET" ? 2 : 1;
    let lastErr = null;

    for (let attempt = 1; attempt <= maxAttempts; attempt++) {
      try {
        const res = await this.http.request(reqConfig);
        return { statusCode: res.status, data: res.data, headers: res.headers };
      } catch (err) {
        lastErr = err;
        const isNetworkTransient = !err.response && err.code !== "ECONNABORTED";
        if (attempt < maxAttempts && isNetworkTransient) {
          this.logger.warn("Retrying idempotent GET to model server", { request_id: requestId, url, attempt });
          continue;
        }
        break;
      }
    }

    const normalized = this._normalizeAxiosError(lastErr, `${method.toUpperCase()} ${url}`);
    if (normalized.isPassthroughResponse) {
      return { statusCode: normalized.statusCode, data: normalized.payload, headers: {} };
    }
    throw normalized;
  }

  async getHealth(requestId) {
    return this._request("GET", "/health", {
      requestId,
      timeout: this.config.HEALTH_TIMEOUT_MS,
      allowIdempotentRetry: true,
    });
  }

  async listModels(requestId) {
    return this._request("GET", "/models", { requestId, allowIdempotentRetry: true });
  }

  async getModelsStatus(requestId) {
    return this._request("GET", "/models/status", { requestId, allowIdempotentRetry: true });
  }

  async predict(payload, requestId) {
    return this._request("POST", "/predict", { data: payload, requestId });
  }

  async compare(payload, requestId) {
    return this._request("POST", "/predict/compare", { data: payload, requestId });
  }

  async predictWithNoise(payload, requestId) {
    return this._request("POST", "/predict/with-noise", { data: payload, requestId });
  }

  async generateNoise(payload, requestId) {
    return this._request("POST", "/noise/generate", { data: payload, requestId });
  }

  async getResearchOverview(requestId) {
    return this._request("GET", "/research/overview", { requestId, allowIdempotentRetry: true });
  }

  async getCleanResults(requestId) {
    return this._request("GET", "/research/clean-results", { requestId, allowIdempotentRetry: true });
  }

  async getRobustnessResults(query, requestId) {
    return this._request("GET", "/research/robustness", { params: query, requestId, allowIdempotentRetry: true });
  }

  async getPerClassMetrics(requestId) {
    return this._request("GET", "/research/per-class-metrics", { requestId, allowIdempotentRetry: true });
  }

  async getConfusionMatrices(requestId) {
    return this._request("GET", "/research/confusion-matrices", { requestId, allowIdempotentRetry: true });
  }

  async getConfusionMatrixImage(modelId, requestId) {
    return this._request("GET", `/research/confusion-matrices/${encodeURIComponent(modelId)}/image`, {
      requestId,
      responseType: "arraybuffer",
      allowIdempotentRetry: true,
    });
  }

  async getHyperparameters(requestId) {
    return this._request("GET", "/research/hyperparameters", { requestId, allowIdempotentRetry: true });
  }

  async getTuningResults(requestId) {
    return this._request("GET", "/research/tuning", { requestId, allowIdempotentRetry: true });
  }

  async getLimitations(requestId) {
    return this._request("GET", "/research/limitations", { requestId, allowIdempotentRetry: true });
  }

  async evaluateDatasetJson(payload, requestId) {
    return this._request("POST", "/evaluate/dataset", { data: payload, requestId });
  }

  async evaluateDatasetCsv({ buffer, originalname, model_ids, noise_mode, severity, seed }, requestId) {
    const form = new FormData();
    form.append("file", buffer, { filename: originalname || "dataset.csv", contentType: "text/csv" });
    if (model_ids) form.append("model_ids", Array.isArray(model_ids) ? model_ids.join(",") : String(model_ids));
    if (noise_mode) form.append("noise_mode", String(noise_mode));
    if (severity !== undefined && severity !== null) form.append("severity", String(severity));
    if (seed !== undefined && seed !== null) form.append("seed", String(seed));

    return this._request("POST", "/evaluate/dataset", {
      data: form,
      requestId,
      headers: form.getHeaders(),
    });
  }
}

module.exports = { ModelServerClient, UpstreamServiceError };
