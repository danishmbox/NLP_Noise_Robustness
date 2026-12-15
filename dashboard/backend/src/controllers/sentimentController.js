const { asyncHandler } = require("../utils/asyncHandler");

function createSentimentController(client) {
  return {
    predict: asyncHandler(async (req, res) => {
      const result = await client.predict(req.validatedBody, req.requestId);
      return res.status(result.statusCode).json(result.data);
    }),

    compare: asyncHandler(async (req, res) => {
      const result = await client.compare(req.validatedBody, req.requestId);
      return res.status(result.statusCode).json(result.data);
    }),

    withNoise: asyncHandler(async (req, res) => {
      const result = await client.predictWithNoise(req.validatedBody, req.requestId);
      return res.status(result.statusCode).json(result.data);
    }),
  };
}

module.exports = { createSentimentController };
