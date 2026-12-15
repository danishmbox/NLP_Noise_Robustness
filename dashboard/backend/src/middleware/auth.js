const crypto = require("crypto");

function createPublicAuthMiddleware(config) {
  return function publicAuthMiddleware(req, res, next) {
    // Health endpoint remains accessible to report gateway/readiness status (never returns secrets)
    if (req.method === "GET" && req.path === "/health") {
      return next();
    }

    const requiredKey = (config.PUBLIC_API_KEY || "").trim();
    if (!requiredKey) {
      return next();
    }

    const provided = String(req.headers["x-api-key"] || "").trim();
    const expectedBuf = Buffer.from(requiredKey, "utf8");
    const providedBuf = Buffer.from(provided, "utf8");

    if (expectedBuf.length !== providedBuf.length || !crypto.timingSafeEqual(expectedBuf, providedBuf)) {
      return res.status(401).json({
        request_id: req.requestId,
        error: {
          code: "UNAUTHORIZED",
          message: "Invalid or missing API key.",
        },
      });
    }
    return next();
  };
}

module.exports = { createPublicAuthMiddleware };
