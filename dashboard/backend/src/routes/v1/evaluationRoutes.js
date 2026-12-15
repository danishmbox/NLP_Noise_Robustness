const express = require("express");
const multer = require("multer");

function createEvaluationRoutes(controller, config, inferenceLimiter) {
  const router = express.Router();

  const upload = multer({
    storage: multer.memoryStorage(),
    limits: {
      fileSize: config.maxUploadBytes,
      files: 1,
    },
    fileFilter: (req, file, cb) => {
      const name = (file.originalname || "").toLowerCase();
      const mime = (file.mimetype || "").toLowerCase();
      if (name.endsWith(".csv") || mime.includes("csv") || mime === "text/plain") {
        return cb(null, true);
      }
      const err = new multer.MulterError("LIMIT_UNEXPECTED_FILE", "file");
      err.message = "Only .csv files are accepted for dataset evaluation.";
      return cb(err);
    },
  });

  function optionalCsvUpload(req, res, next) {
    const ct = (req.headers["content-type"] || "").toLowerCase();
    if (ct.includes("multipart/form-data")) {
      return upload.single("file")(req, res, next);
    }
    return next();
  }

  router.post("/dataset", inferenceLimiter, optionalCsvUpload, controller.evaluateDataset);
  return router;
}

module.exports = { createEvaluationRoutes };
