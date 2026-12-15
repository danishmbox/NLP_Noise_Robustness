import axios, { AxiosError } from "axios";

export const API_BASE_URL: string =
  (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/+$/, "") ||
  "http://localhost:4000/api/v1";

export const DEFAULT_TIMEOUT_MS = Number(import.meta.env.VITE_DEFAULT_TIMEOUT_MS) || 15000;
export const INFERENCE_TIMEOUT_MS = Number(import.meta.env.VITE_INFERENCE_TIMEOUT_MS) || 190000;

export class ApiClientError extends Error {
  statusCode: number | null;
  code: string;
  retryable: boolean;
  requestId?: string;
  isCanceled: boolean;

  constructor(options: {
    message: string;
    statusCode: number | null;
    code: string;
    retryable?: boolean;
    requestId?: string;
    isCanceled?: boolean;
  }) {
    super(options.message);
    this.name = "ApiClientError";
    this.statusCode = options.statusCode;
    this.code = options.code;
    this.retryable = Boolean(options.retryable);
    this.requestId = options.requestId;
    this.isCanceled = Boolean(options.isCanceled);
  }
}

export const DEMO_ACCESS_STORAGE_KEY = "nlp_demo_access_key";
export const DEMO_AUTH_EVENT = "nlp-demo-auth-required";

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: DEFAULT_TIMEOUT_MS,
  headers: {
    Accept: "application/json",
  },
});

apiClient.interceptors.request.use((config) => {
  try {
    const key = sessionStorage.getItem(DEMO_ACCESS_STORAGE_KEY);
    if (key && key.trim()) {
      config.headers.set("X-API-Key", key.trim());
    }
  } catch {
    // Ignore storage access errors in non-browser test contexts
  }
  return config;
});

apiClient.interceptors.response.use(
  (response) => response,
  (error) => {
    if (error instanceof AxiosError && error.response?.status === 401) {
      try {
        window.dispatchEvent(new CustomEvent(DEMO_AUTH_EVENT));
      } catch {
        // Ignore in non-DOM contexts
      }
    }
    return Promise.reject(error);
  }
);

interface GatewayErrorShape {
  request_id?: string;
  error?: {
    code?: string;
    message?: string;
    retryable?: boolean;
  };
  detail?: string;
}

export function normalizeApiError(error: unknown): ApiClientError {
  if (axios.isCancel(error)) {
    return new ApiClientError({
      message: "Request was cancelled by the user.",
      statusCode: null,
      code: "REQUEST_CANCELLED",
      isCanceled: true,
    });
  }

  if (error instanceof AxiosError) {
    if (error.code === "ECONNABORTED" || /timeout/i.test(error.message)) {
      return new ApiClientError({
        message:
          "Request timed out waiting for the backend or model inference server. Sequential 5-model CPU comparisons can take up to 30–180 seconds.",
        statusCode: 504,
        code: "CLIENT_TIMEOUT",
        retryable: true,
      });
    }

    if (!error.response) {
      return new ApiClientError({
        message: "Cannot reach the Express API Gateway. Verify the backend service is running.",
        statusCode: null,
        code: "NETWORK_UNREACHABLE",
        retryable: true,
      });
    }

    const status = error.response.status;
    const data = error.response.data as GatewayErrorShape | undefined;
    const code = data?.error?.code || `HTTP_${status}`;
    const message =
      data?.error?.message ||
      (typeof data?.detail === "string" ? data.detail : null) ||
      `Backend returned HTTP ${status}.`;

    return new ApiClientError({
      message,
      statusCode: status,
      code,
      retryable: Boolean(data?.error?.retryable) || status >= 500,
      requestId: data?.request_id,
    });
  }

  return new ApiClientError({
    message: error instanceof Error ? error.message : "An unexpected error occurred.",
    statusCode: null,
    code: "UNKNOWN_ERROR",
  });
}
