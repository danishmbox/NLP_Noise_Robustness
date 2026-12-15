const express = require("express");
const { validateQuery } = require("../../middleware/validate");
const { robustnessQuerySchema } = require("../../validators/schemas");

function createResearchRoutes(controller) {
  const router = express.Router();
  router.get("/overview", controller.overview);
  router.get("/clean-results", controller.cleanResults);
  router.get("/robustness", validateQuery(robustnessQuerySchema), controller.robustness);
  router.get("/per-class-metrics", controller.perClassMetrics);
  router.get("/confusion-matrices", controller.confusionMatrices);
  router.get("/confusion-matrices/:modelId/image", controller.confusionMatrixImage);
  router.get("/hyperparameters", controller.hyperparameters);
  router.get("/tuning", controller.tuning);
  router.get("/limitations", controller.limitations);
  return router;
}

module.exports = { createResearchRoutes };
