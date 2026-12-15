const express = require("express");

function createHealthRoutes(controller) {
  const router = express.Router();
  router.get("/health", controller.getHealth);
  router.get("/models", controller.listModels);
  router.get("/models/status", controller.getModelsStatus);
  return router;
}

module.exports = { createHealthRoutes };
