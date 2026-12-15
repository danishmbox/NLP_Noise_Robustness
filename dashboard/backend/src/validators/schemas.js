const { z } = require("zod");

const ALLOWED_MODEL_IDS = [
  "classical_baseline",
  "classical_tuned",
  "muril",
  "xlm_roberta",
  "mbert",
];

const ALLOWED_SEVERITIES = [0.05, 0.1, 0.15, 0.2];
const ALLOWED_SENTIMENTS = ["negative", "neutral", "positive"];

const modelIdSchema = z.enum(ALLOWED_MODEL_IDS);

const nonEmptyTextSchema = z
  .string({ required_error: "text is required" })
  .transform((s) => s.trim())
  .refine((s) => s.length > 0, "text must not be empty or whitespace-only.")
  .refine((s) => s.length <= 2000, "text exceeds maximum allowed length of 2000 characters.");

const optionalModelIdsSchema = z
  .array(modelIdSchema)
  .min(1)
  .max(5)
  .optional()
  .transform((arr) => {
    if (!arr) return [...ALLOWED_MODEL_IDS];
    return [...new Set(arr)];
  });

const predictSchema = z.object({
  model_id: modelIdSchema,
  text: nonEmptyTextSchema,
});

const compareSchema = z.object({
  text: nonEmptyTextSchema,
  model_ids: optionalModelIdsSchema,
});

const withNoiseSchema = z
  .object({
    text: nonEmptyTextSchema,
    noise_mode: z.enum(["clean", "manual", "typo", "transliteration"]),
    noisy_text: z
      .string()
      .transform((s) => s.trim())
      .refine((s) => s.length <= 2000, "noisy_text exceeds maximum allowed length of 2000 characters.")
      .optional()
      .nullable(),
    severity: z.coerce.number().optional().nullable(),
    seed: z.coerce.number().int().min(0).max(2147483647).default(42),
    model_ids: optionalModelIdsSchema,
    expected_sentiment: z
      .string()
      .transform((s) => s.trim().toLowerCase())
      .refine((s) => ALLOWED_SENTIMENTS.includes(s), `expected_sentiment must be one of: ${ALLOWED_SENTIMENTS.join(", ")}`)
      .optional()
      .nullable(),
  })
  .superRefine((data, ctx) => {
    if (data.noise_mode === "manual") {
      if (!data.noisy_text || data.noisy_text.length === 0) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ["noisy_text"],
          message: "noisy_text is required when noise_mode is 'manual'.",
        });
      }
    } else if (data.noise_mode === "typo" || data.noise_mode === "transliteration") {
      const sev = data.severity === undefined || data.severity === null ? 0.1 : Number(data.severity.toFixed(4));
      if (!ALLOWED_SEVERITIES.includes(sev)) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ["severity"],
          message: `severity must be one of: ${ALLOWED_SEVERITIES.join(", ")}`,
        });
      }
    }
  });

const noiseGenerateSchema = z.object({
  text: nonEmptyTextSchema,
  noise_type: z.enum(["typo", "transliteration"]),
  severity: z.coerce
    .number()
    .default(0.1)
    .refine((v) => ALLOWED_SEVERITIES.includes(Number(v.toFixed(4))), {
      message: `severity must be one of: ${ALLOWED_SEVERITIES.join(", ")}`,
    }),
  seed: z.coerce.number().int().min(0).max(2147483647).default(42),
});

const robustnessQuerySchema = z.object({
  model_id: modelIdSchema.optional(),
  noise_type: z.enum(["clean", "typo", "transliteration"]).optional(),
});

const datasetRowSchema = z.object({
  text: nonEmptyTextSchema,
  sentiment: z
    .string()
    .transform((s) => s.trim().toLowerCase())
    .refine((s) => ALLOWED_SENTIMENTS.includes(s), `sentiment must be one of: ${ALLOWED_SENTIMENTS.join(", ")}`),
  noisy_text: z
    .string()
    .transform((s) => s.trim())
    .optional()
    .nullable(),
});

const datasetEvaluationJsonSchema = z.object({
  rows: z.array(datasetRowSchema).min(1).max(100),
  model_ids: optionalModelIdsSchema,
  noise_mode: z.enum(["clean", "manual_paired", "typo", "transliteration"]).default("clean"),
  severity: z.coerce.number().optional().default(0.1),
  seed: z.coerce.number().int().min(0).max(2147483647).default(42),
});

module.exports = {
  ALLOWED_MODEL_IDS,
  ALLOWED_SEVERITIES,
  ALLOWED_SENTIMENTS,
  predictSchema,
  compareSchema,
  withNoiseSchema,
  noiseGenerateSchema,
  robustnessQuerySchema,
  datasetEvaluationJsonSchema,
};
