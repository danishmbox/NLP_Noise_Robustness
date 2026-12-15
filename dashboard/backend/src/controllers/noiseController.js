const { asyncHandler } = require("../utils/asyncHandler");

function createNoiseController(client) {
  return {
    generateNoise: asyncHandler(async (req, res) => {
      const result = await client.generateNoise(req.validatedBody, req.requestId);
      return res.status(result.statusCode).json(result.data);
    }),
  };
}

module.exports = { createNoiseController };
