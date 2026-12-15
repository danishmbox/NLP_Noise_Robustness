const { asyncHandler } = require("../utils/asyncHandler");
const { datasetEvaluationJsonSchema } = require("../validators/schemas");

function createEvaluationController(client) {
  return {
    evaluateDataset: asyncHandler(async (req, res, next) => {
      if (req.file) {
        const result = await client.evaluateDatasetCsv(
          {
            buffer: req.file.buffer,
            originalname: req.file.originalname,
            model_ids: req.body?.model_ids,
            noise_mode: req.body?.noise_mode,
            severity: req.body?.severity,
            seed: req.body?.seed,
          },
          req.requestId
        );
        return res.status(result.statusCode).json(result.data);
      }

      const parsed = datasetEvaluationJsonSchema.safeParse(req.body);
      if (!parsed.success) {
        return next(parsed.error);
      }
      const result = await client.evaluateDatasetJson(parsed.data, req.requestId);
      return res.status(result.statusCode).json(result.data);
    }),
  };
}

module.exports = { createEvaluationController };
