const SECRET_PATTERNS = [
  /hf_[A-Za-z0-9]{10,}/g,
  /(x-api-key|authorization|hf_token|api_key)\s*[:=]\s*[^\s,;"]+/gi,
];

function redactSecrets(input, knownSecrets = []) {
  if (input === null || input === undefined) return input;
  let str = typeof input === "string" ? input : JSON.stringify(input);
  for (const secret of knownSecrets) {
    if (secret && typeof secret === "string" && secret.length >= 4) {
      str = str.split(secret).join("[REDACTED]");
    }
  }
  for (const regex of SECRET_PATTERNS) {
    str = str.replace(regex, "[REDACTED]");
  }
  return str;
}

function createLogger({ level = "info", secrets = [] } = {}) {
  const levels = { debug: 10, info: 20, warn: 30, error: 40 };
  const threshold = levels[level] || 20;

  function emit(logLevel, message, meta = {}) {
    if ((levels[logLevel] || 20) < threshold) return;
    const sanitizedMeta = {};
    for (const [k, v] of Object.entries(meta)) {
      if (["x-api-key", "authorization", "hf_token", "apiKey", "token"].includes(k.toLowerCase())) {
        sanitizedMeta[k] = "[REDACTED]";
      } else if (typeof v === "string") {
        sanitizedMeta[k] = redactSecrets(v, secrets);
      } else {
        sanitizedMeta[k] = v;
      }
    }
    const line = JSON.stringify({
      timestamp: new Date().toISOString(),
      level: logLevel.toUpperCase(),
      message: redactSecrets(message, secrets),
      ...sanitizedMeta,
    });
    if (logLevel === "error") {
      console.error(line);
    } else {
      console.log(line);
    }
  }

  return {
    debug: (msg, meta) => emit("debug", msg, meta),
    info: (msg, meta) => emit("info", msg, meta),
    warn: (msg, meta) => emit("warn", msg, meta),
    error: (msg, meta) => emit("error", msg, meta),
  };
}

module.exports = { redactSecrets, createLogger };
