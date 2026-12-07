import axios, { AxiosError } from "axios";

export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "http://localhost:8000/api/v1";

export interface ApiErrorPayload {
  code: string;
  message: string;
  details?: string | null;
}

export class ApiClientError extends Error {
  public readonly status?: number;
  public readonly code: string;
  public readonly details?: string | null;

  constructor(
    message: string,
    options?: { status?: number; code?: string; details?: string | null }
  ) {
    super(message);
    this.name = "ApiClientError";
    this.status = options?.status;
    this.code = options?.code ?? "API_ERROR";
    this.details = options?.details ?? null;
  }
}

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 30000,
  headers: {
    "Content-Type": "application/json",
    Accept: "application/json",
  },
});

apiClient.interceptors.response.use(
  (response) => response,
  (error: AxiosError<{ error?: ApiErrorPayload; detail?: string }>) => {
    if (error.response) {
      const apiError = error.response.data?.error;
      const fallbackMessage =
        apiError?.message ||
        error.response.data?.detail ||
        `Request failed with status ${error.response.status}`;

      return Promise.reject(
        new ApiClientError(fallbackMessage, {
          status: error.response.status,
          code: apiError?.code ?? `HTTP_${error.response.status}`,
          details: apiError?.details,
        })
      );
    }

    if (error.request) {
      return Promise.reject(
        new ApiClientError(
          "Unable to reach the FastAPI backend server. Verify the server is running and CORS is configured.",
          { code: "BACKEND_UNREACHABLE" }
        )
      );
    }

    return Promise.reject(
      new ApiClientError(error.message || "Unexpected request configuration error", {
        code: "REQUEST_SETUP_ERROR",
      })
    );
  }
);

