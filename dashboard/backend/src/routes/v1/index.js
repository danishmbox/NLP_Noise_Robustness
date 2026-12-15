const express = require("express");
const { createHealthController } = require("../../controllers/healthController");
const { createSentimentController } = require("../../controllers/sentimentController");
const { createNoiseController } = require("../../controllers/noiseController");
const { createResearchController } = require("../../controllers/researchController");
const { createEvaluationController } = require("../../controllers/evaluationController");

const { createHealthRoutes } = require("./healthRoutes");
const { createSentimentRoutes } = require("./sentimentRoutes");
const { createNoiseRoutes } = require("./noiseRoutes");
const { createResearchRoutes } = require("./researchRoutes");
const { createEvaluationRoutes } = require("./evaluationRoutes");

function createV1Router({ client, config, inferenceLimiter }) {
  const router = express.Router();

  const healthController = createHealthController(client, config);
  const sentimentController = createSentimentController(client);
  const noiseController = createNoiseController(client);
  const researchController = createResearchController(client);
  const evaluationController = createEvaluationController(client);

  router.use("/", createHealthRoutes(healthController));
  router.use("/sentiment", createSentimentRoutes(sentimentController, inferenceLimiter));
  router.use("/noise", createNoiseRoutes(noiseController));
  router.use("/research", createResearchRoutes(researchController));
  router.use("/evaluation", createEvaluationRoutes(evaluationController, config, inferenceLimiter));

  return router;
}

module.exports = { createV1Router };
