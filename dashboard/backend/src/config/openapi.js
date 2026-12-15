const openApiSpec = {
  openapi: "3.0.3",
  info: {
    title: "NLP_Noise_Robustness Express API Gateway",
    version: "1.0.0",
    description:
      "Frontend-facing API gateway for evaluating the robustness of Hindi-English code-mixed sentiment models to linguistic noise.",
  },
  servers: [
    { url: "http://localhost:4000", description: "Local development gateway" },
  ],
  tags: [
    { name: "Health & Models" },
    { name: "Sentiment Analysis" },
    { name: "Noise Generation" },
    { name: "Research Dashboard" },
    { name: "Dataset Evaluation" },
  ],
  components: {
    securitySchemes: {
      ApiKeyAuth: {
        type: "apiKey",
        in: "header",
        name: "X-API-Key",
        description: "Optional gateway public API key (required only if PUBLIC_API_KEY is configured).",
      },
    },
    schemas: {
      ErrorResponse: {
        type: "object",
        properties: {
          request_id: { type: "string" },
          error: {
            type: "object",
            properties: {
              code: { type: "string" },
              message: { type: "string" },
              retryable: { type: "boolean" },
            },
          },
        },
      },
      PredictRequest: {
        type: "object",
        required: ["model_id", "text"],
        properties: {
          model_id: {
            type: "string",
            enum: ["classical_baseline", "classical_tuned", "muril", "xlm_roberta", "mbert"],
            example: "muril",
          },
          text: { type: "string", minLength: 1, maxLength: 2000, example: "Ye movie bahut acchi hai" },
        },
      },
      CompareRequest: {
        type: "object",
        required: ["text"],
        properties: {
          text: { type: "string", minLength: 1, maxLength: 2000, example: "Ye movie bahut acchi hai" },
          model_ids: {
            type: "array",
            items: {
              type: "string",
              enum: ["classical_baseline", "classical_tuned", "muril", "xlm_roberta", "mbert"],
            },
            example: ["classical_baseline", "classical_tuned", "muril", "xlm_roberta", "mbert"],
          },
        },
      },
      WithNoiseRequest: {
        type: "object",
        required: ["text", "noise_mode"],
        properties: {
          text: { type: "string", example: "Ye movie bahut acchi hai" },
          noise_mode: { type: "string", enum: ["clean", "manual", "typo", "transliteration"], example: "manual" },
          noisy_text: { type: "string", nullable: true, example: "Ye movi bohot achi h" },
          severity: { type: "number", enum: [0.05, 0.1, 0.15, 0.2], nullable: true, example: 0.1 },
          seed: { type: "integer", default: 42, example: 42 },
          model_ids: {
            type: "array",
            items: { type: "string" },
            example: ["classical_baseline", "classical_tuned", "muril", "xlm_roberta", "mbert"],
          },
          expected_sentiment: { type: "string", enum: ["negative", "neutral", "positive"], nullable: true },
        },
      },
      NoiseGenerateRequest: {
        type: "object",
        required: ["text", "noise_type"],
        properties: {
          text: { type: "string", example: "Ye movie bahut acchi hai" },
          noise_type: { type: "string", enum: ["typo", "transliteration"], example: "typo" },
          severity: { type: "number", enum: [0.05, 0.1, 0.15, 0.2], default: 0.1 },
          seed: { type: "integer", default: 42 },
        },
      },
    },
  },
  paths: {
    "/api/v1/health": {
      get: {
        tags: ["Health & Models"],
        summary: "Gateway and model-server health status",
        responses: {
          200: { description: "Gateway and model server reachable" },
          503: { description: "Upstream model server unreachable" },
        },
      },
    },
    "/api/v1/models": {
      get: {
        tags: ["Health & Models"],
        summary: "List all 5 configured research models",
        responses: { 200: { description: "Model registry entries" } },
      },
    },
    "/api/v1/models/status": {
      get: {
        tags: ["Health & Models"],
        summary: "Model cache and availability status",
        responses: { 200: { description: "Current model status" } },
      },
    },
    "/api/v1/sentiment/predict": {
      post: {
        tags: ["Sentiment Analysis"],
        summary: "Run sentiment prediction on a single model",
        requestBody: {
          required: true,
          content: { "application/json": { schema: { $ref: "#/components/schemas/PredictRequest" } } },
        },
        responses: {
          200: { description: "Prediction succeeded" },
          422: { description: "Validation failed" },
          503: { description: "Model unavailable or not configured" },
          504: { description: "Upstream inference timeout" },
        },
      },
    },
    "/api/v1/sentiment/compare": {
      post: {
        tags: ["Sentiment Analysis"],
        summary: "Compare predictions across selected models",
        requestBody: {
          required: true,
          content: { "application/json": { schema: { $ref: "#/components/schemas/CompareRequest" } } },
        },
        responses: {
          200: { description: "Per-model comparison results (supports partial failures)" },
          422: { description: "Validation failed" },
        },
      },
    },
    "/api/v1/sentiment/with-noise": {
      post: {
        tags: ["Sentiment Analysis"],
        summary: "Compare clean vs noisy text across selected models",
        requestBody: {
          required: true,
          content: { "application/json": { schema: { $ref: "#/components/schemas/WithNoiseRequest" } } },
        },
        responses: {
          200: { description: "Clean vs noisy comparison response" },
          422: { description: "Validation failed" },
        },
      },
    },
    "/api/v1/noise/generate": {
      post: {
        tags: ["Noise Generation"],
        summary: "Generate controlled typo or transliteration noise",
        requestBody: {
          required: true,
          content: { "application/json": { schema: { $ref: "#/components/schemas/NoiseGenerateRequest" } } },
        },
        responses: {
          200: { description: "Noisy text generated" },
          422: { description: "Validation failed" },
          503: { description: "Noise engine unavailable" },
        },
      },
    },
    "/api/v1/research/overview": {
      get: { tags: ["Research Dashboard"], summary: "Research overview & dataset statistics", responses: { 200: { description: "Overview payload" } } },
    },
    "/api/v1/research/clean-results": {
      get: { tags: ["Research Dashboard"], summary: "Clean dev-set validation metrics", responses: { 200: { description: "Clean validation metrics" } } },
    },
    "/api/v1/research/robustness": {
      get: {
        tags: ["Research Dashboard"],
        summary: "Noise robustness benchmark and degradation metrics",
        parameters: [
          { name: "model_id", in: "query", schema: { type: "string" } },
          { name: "noise_type", in: "query", schema: { type: "string", enum: ["clean", "typo", "transliteration"] } },
        ],
        responses: { 200: { description: "Robustness records and chart series" } },
      },
    },
    "/api/v1/research/per-class-metrics": {
      get: { tags: ["Research Dashboard"], summary: "Per-class precision/recall/F1 metrics", responses: { 200: { description: "Per-class metrics" } } },
    },
    "/api/v1/research/confusion-matrices": {
      get: { tags: ["Research Dashboard"], summary: "Structured confusion matrices", responses: { 200: { description: "Confusion matrices" } } },
    },
    "/api/v1/research/confusion-matrices/{modelId}/image": {
      get: {
        tags: ["Research Dashboard"],
        summary: "Verified confusion matrix PNG image",
        parameters: [{ name: "modelId", in: "path", required: true, schema: { type: "string" } }],
        responses: { 200: { description: "PNG image" }, 404: { description: "Image not found" } },
      },
    },
    "/api/v1/research/hyperparameters": {
      get: { tags: ["Research Dashboard"], summary: "Model configs, truncation stats, and epoch history", responses: { 200: { description: "Hyperparameters payload" } } },
    },
    "/api/v1/research/tuning": {
      get: { tags: ["Research Dashboard"], summary: "Hyperparameter tuning tables and provenance", responses: { 200: { description: "Tuning payload" } } },
    },
    "/api/v1/research/limitations": {
      get: { tags: ["Research Dashboard"], summary: "Explicit research limitations", responses: { 200: { description: "Limitations list" } } },
    },
    "/api/v1/evaluation/dataset": {
      post: {
        tags: ["Dataset Evaluation"],
        summary: "Evaluate uploaded labelled CSV or JSON dataset",
        responses: { 200: { description: "Evaluation metrics" }, 413: { description: "File too large" }, 422: { description: "Invalid dataset" } },
      },
    },
  },
};

module.exports = { openApiSpec };
