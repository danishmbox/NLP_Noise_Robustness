const express = require("express");
const { validateBody } = require("../../middleware/validate");
const { noiseGenerateSchema } = require("../../validators/schemas");

function createNoiseRoutes(controller) {
  const router = express.Router();
  router.post("/generate", validateBody(noiseGenerateSchema), controller.generateNoise);
  return router;
}

module.exports = { createNoiseRoutes };
