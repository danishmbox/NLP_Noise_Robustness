const { asyncHandler } = require("../utils/asyncHandler");
const { ALLOWED_MODEL_IDS } = require("../validators/schemas");

function createResearchController(client) {
  return {
    overview: asyncHandler(async (req, res) => {
      const result = await client.getResearchOverview(req.requestId);
      return res.status(result.statusCode).json({ request_id: req.requestId, ...result.data });
    }),

    cleanResults: asyncHandler(async (req, res) => {
      const result = await client.getCleanResults(req.requestId);
      return res.status(result.statusCode).json({ request_id: req.requestId, ...result.data });
    }),

    robustness: asyncHandler(async (req, res) => {
      const result = await client.getRobustnessResults(req.validatedQuery, req.requestId);
      return res.status(result.statusCode).json({ request_id: req.requestId, ...result.data });
    }),

    perClassMetrics: asyncHandler(async (req, res) => {
      const result = await client.getPerClassMetrics(req.requestId);
      return res.status(result.statusCode).json({ request_id: req.requestId, ...result.data });
    }),

    confusionMatrices: asyncHandler(async (req, res) => {
      const result = await client.getConfusionMatrices(req.requestId);
      return res.status(result.statusCode).json({ request_id: req.requestId, ...result.data });
    }),

    confusionMatrixImage: asyncHandler(async (req, res) => {
      const { modelId } = req.params;
      if (!ALLOWED_MODEL_IDS.includes(modelId)) {
        return res.status(422).json({
          request_id: req.requestId,
          error: {
            code: "INVALID_MODEL_ID",
            message: `Invalid modelId '${modelId}'. Allowed: ${ALLOWED_MODEL_IDS.join(", ")}`,
          },
        });
      }
      const result = await client.getConfusionMatrixImage(modelId, req.requestId);
      res.setHeader("Content-Type", "image/png");
      return res.status(result.statusCode).send(Buffer.from(result.data));
    }),

    hyperparameters: asyncHandler(async (req, res) => {
      const result = await client.getHyperparameters(req.requestId);
      return res.status(result.statusCode).json({ request_id: req.requestId, ...result.data });
    }),

    tuning: asyncHandler(async (req, res) => {
      const result = await client.getTuningResults(req.requestId);
      return res.status(result.statusCode).json({ request_id: req.requestId, ...result.data });
    }),

    limitations: asyncHandler(async (req, res) => {
      const result = await client.getLimitations(req.requestId);
      return res.status(result.statusCode).json({ request_id: req.requestId, ...result.data });
    }),
  };
}

module.exports = { createResearchController };
