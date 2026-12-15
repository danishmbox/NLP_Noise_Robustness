# Express API Gateway

Lightweight Node.js + Express gateway for the **NLP_Noise_Robustness** dashboard.

## Responsibilities

- Exposes versioned public endpoints under `/api/v1/*` and Swagger UI at `/api-docs`.
- Validates request payloads with `zod` before forwarding to the Python FastAPI model server.
- Hides internal authentication keys (`MODEL_SERVER_API_KEY`, `HF_TOKEN`) from future browser clients.
- Enforces Helmet security headers, strict CORS origin allowlisting, payload size limits, rate limiting, and upstream timeout handling (`180000ms` default for lazy model loading).

## Local Setup

```powershell
cd dashboard/backend
npm install
copy .env.example .env
npm run dev
```

## Run Tests

```powershell
npm test
```
