const express = require("express");
const { validateBody } = require("../../middleware/validate");
const { predictSchema, compareSchema, withNoiseSchema } = require("../../validators/schemas");

function createSentimentRoutes(controller, inferenceLimiter) {
  const router = express.Router();
  router.post("/predict", inferenceLimiter, validateBody(predictSchema), controller.predict);
  router.post("/compare", inferenceLimiter, validateBody(compareSchema), controller.compare);
  router.post("/with-noise", inferenceLimiter, validateBody(withNoiseSchema), controller.withNoise);
  return router;
}

module.exports = { createSentimentRoutes };
