const { createApp } = require("./app");

const { app, config, logger } = createApp();

const server = app.listen(config.PORT, config.HOST, () => {
  logger.info("Express API Gateway listening", {
    host: config.HOST,
    port: config.PORT,
    environment: config.NODE_ENV,
    model_server_url: config.MODEL_SERVER_URL,
  });
});

server.requestTimeout = config.REQUEST_TIMEOUT_MS + 5000;

function shutdown(signal) {
  logger.info("Received shutdown signal", { signal });
  server.close(() => {
    process.exit(0);
  });
}

process.on("SIGINT", () => shutdown("SIGINT"));
process.on("SIGTERM", () => shutdown("SIGTERM"));
