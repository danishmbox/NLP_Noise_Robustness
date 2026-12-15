const multer = require("multer");
const { ZodError } = require("zod");

function createErrorHandler(config, logger) {
  return function errorHandler(err, req, res, next) {
    if (res.headersSent) {
      return next(err);
    }

    // Invalid JSON body from express.json()
    if (err instanceof SyntaxError && err.status === 400 && "body" in err) {
      return res.status(400).json({
        request_id: req.requestId,
        error: {
          code: "INVALID_JSON",
          message: "Malformed JSON request payload.",
        },
      });
    }

    // Multer file upload limit/type errors
    if (err instanceof multer.MulterError) {
      const status = err.code === "LIMIT_FILE_SIZE" ? 413 : 400;
      return res.status(status).json({
        request_id: req.requestId,
        error: {
          code: err.code || "UPLOAD_ERROR",
          message: err.message,
        },
      });
    }

    // Zod validation errors
    if (err instanceof ZodError) {
      return res.status(422).json({
        request_id: req.requestId,
        error: {
          code: "VALIDATION_ERROR",
          message: "Request validation failed.",
          details: err.issues.map((i) => ({
            field: i.path.join("."),
            message: i.message,
          })),
        },
      });
    }

    // Upstream errors mapped by modelServerClient
    if (err.isUpstreamError) {
      return res.status(err.statusCode || 502).json({
        request_id: req.requestId,
        error: {
          code: err.code || "UPSTREAM_ERROR",
          message: err.message,
          retryable: Boolean(err.retryable),
          upstream_payload: err.upstreamPayload || undefined,
        },
      });
    }

    const status = err.statusCode || err.status || 500;
    logger.error("Unhandled gateway error", {
      request_id: req.requestId,
      status,
      error: err.message,
    });

    return res.status(status).json({
      request_id: req.requestId,
      error: {
        code: err.code || "INTERNAL_SERVER_ERROR",
        message: config.isProduction && status >= 500 ? "Internal gateway error." : err.message || "Internal error",
      },
    });
  };
}

module.exports = { createErrorHandler };
