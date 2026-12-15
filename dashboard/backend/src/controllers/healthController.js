const { asyncHandler } = require("../utils/asyncHandler");

function createHealthController(client, config) {
  return {
    getHealth: asyncHandler(async (req, res) => {
      try {
        const upstream = await client.getHealth(req.requestId);
        return res.status(200).json({
          request_id: req.requestId,
          status: "ok",
          gateway: {
            status: "alive",
            environment: config.NODE_ENV,
            version: "1.0.0",
            demo_auth_required: Boolean((config.PUBLIC_API_KEY || "").trim()),
          },
          model_server: upstream.data,
        });
      } catch (err) {
        return res.status(err.statusCode || 503).json({
          request_id: req.requestId,
          status: "degraded",
          gateway: {
            status: "alive",
            environment: config.NODE_ENV,
            version: "1.0.0",
            demo_auth_required: Boolean((config.PUBLIC_API_KEY || "").trim()),
          },
          model_server: null,
          error: {
            code: err.code || "MODEL_SERVER_UNAVAILABLE",
            message: err.message,
            retryable: Boolean(err.retryable),
          },
        });
      }
    }),

    listModels: asyncHandler(async (req, res) => {
      const result = await client.listModels(req.requestId);
      return res.status(result.statusCode).json({
        request_id: req.requestId,
        ...result.data,
      });
    }),

    getModelsStatus: asyncHandler(async (req, res) => {
      const result = await client.getModelsStatus(req.requestId);
      return res.status(result.statusCode).json({
        request_id: req.requestId,
        ...result.data,
      });
    }),
  };
}

module.exports = { createHealthController };
