const rateLimit = require("express-rate-limit");

function createRateLimiters(config) {
  const generalLimiter = rateLimit({
    windowMs: config.RATE_LIMIT_WINDOW_MS,
    max: config.RATE_LIMIT_MAX_REQUESTS,
    standardHeaders: true,
    legacyHeaders: false,
    handler: (req, res) => {
      res.status(429).json({
        request_id: req.requestId,
        error: {
          code: "RATE_LIMIT_EXCEEDED",
          message: "Too many requests. Please wait before retrying.",
          retryable: true,
        },
      });
    },
  });

  const inferenceLimiter = rateLimit({
    windowMs: config.RATE_LIMIT_WINDOW_MS,
    max: config.INFERENCE_RATE_LIMIT_MAX_REQUESTS,
    standardHeaders: true,
    legacyHeaders: false,
    handler: (req, res) => {
      res.status(429).json({
        request_id: req.requestId,
        error: {
          code: "INFERENCE_RATE_LIMIT_EXCEEDED",
          message: "Inference rate limit exceeded. Please wait before submitting more predictions.",
          retryable: true,
        },
      });
    },
  });

  return { generalLimiter, inferenceLimiter };
}

module.exports = { createRateLimiters };
