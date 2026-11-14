import type {
  TrademarkAnalysisRequest,
  TrademarkAnalysisResponse,
  TrademarkFormValues,
  TrademarkResult,
  TrademarkSummary,
} from '@/types';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? '';
const API_TIMEOUT_MS = 30000;
const ANALYZE_PATH = '/api/analyze/trademark';

export interface AnalysisOptions {
  signal?: AbortSignal;
}

export class ApiError extends Error {
  readonly status?: number;
  constructor(message: string, status?: number) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

function withTimeout(ms: number): AbortSignal {
  const controller = new AbortController();
  const id = setTimeout(() => controller.abort(), ms);
  controller.signal.addEventListener('abort', () => clearTimeout(id));
  return controller.signal;
}

function mergeSignals(
  external: AbortSignal | undefined,
  internal: AbortSignal,
): AbortSignal {
  if (!external) return internal;
  const controller = new AbortController();
  const abort = () => controller.abort();
  external.addEventListener('abort', abort);
  internal.addEventListener('abort', abort);
  return controller.signal;
}

async function parseError(res: Response): Promise<ApiError> {
  let detail = `${res.status} ${res.statusText}`;
  try {
    const body = await res.json();
    const msg =
      (body && (body.detail ?? body.message ?? body.error)) ??
      (typeof body === 'string' ? body : '');
    if (msg) detail = typeof msg === 'string' ? msg : JSON.stringify(msg);
  } catch {
    /* non-JSON error body */
  }
  return new ApiError(detail, res.status);
}

export function isBackendConfigured(): boolean {
  return Boolean(API_BASE_URL);
}

export function getBackendBaseUrl(): string {
  return API_BASE_URL;
}

/** Maps the form values to the backend's expected request shape. */
export function toRequest(values: TrademarkFormValues): TrademarkAnalysisRequest {
  return {
    trademark_name: values.name.trim(),
    description: values.goodsServices.trim(),
    nice_class: String(values.niceClass),
  };
}

function isResult(v: unknown): v is TrademarkResult {
  return (
    typeof v === 'object' &&
    v !== null &&
    typeof (v as Record<string, unknown>).trademark_name === 'string' &&
    typeof (v as Record<string, unknown>).combined_score === 'number' &&
    typeof (v as Record<string, unknown>).risk_label === 'string'
  );
}

function coerceResponse(data: unknown): TrademarkAnalysisResponse {
  if (
    typeof data !== 'object' ||
    data === null ||
    !Array.isArray((data as Record<string, unknown>).results)
  ) {
    throw new ApiError('The backend returned an unexpected response shape.');
  }
  const raw = data as Record<string, unknown>;
  const results = (raw.results as unknown[]).filter(isResult);
  return {
    source: typeof raw.source === 'string' ? raw.source : 'unknown',
    count: typeof raw.count === 'number' ? raw.count : results.length,
    query:
      typeof raw.query === 'object' && raw.query !== null
        ? (raw.query as TrademarkAnalysisResponse['query'])
        : {},
    results,
    ai_explanation:
      typeof raw.ai_explanation === 'string' ? raw.ai_explanation : null,
    alternatives: Array.isArray(raw.alternatives)
      ? (raw.alternatives as TrademarkAnalysisResponse['alternatives'])
      : [],
    warnings: Array.isArray(raw.warnings)
      ? raw.warnings.filter((item): item is string => typeof item === 'string')
      : [],
    notice: typeof raw.notice === 'string' ? raw.notice : '',
  };
}

/**
 * Calls the FastAPI backend POST /api/analyze/trademark endpoint.
 * Throws ApiError when the backend is not configured or unreachable.
 */
export async function analyzeTrademark(
  values: TrademarkFormValues,
  options?: AnalysisOptions,
): Promise<TrademarkAnalysisResponse> {
  if (!API_BASE_URL) {
    throw new ApiError(
      'Backend is not configured. Set VITE_API_BASE_URL to connect the FastAPI trademark pipeline.',
    );
  }

  const url = `${API_BASE_URL.replace(/\/$/, '')}${ANALYZE_PATH}`;
  const timeout = withTimeout(API_TIMEOUT_MS);
  const signal = mergeSignals(options?.signal, timeout);

  let res: Response;
  try {
    res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(toRequest(values)),
      signal,
    });
  } catch (err) {
    if ((err as Error).name === 'AbortError') {
      throw new ApiError('The request to the analysis backend timed out.');
    }
    throw new ApiError(
      'Could not reach the analysis backend. Verify the FastAPI service is running and VITE_API_BASE_URL is correct.',
    );
  }

  if (!res.ok) throw await parseError(res);

  let data: unknown;
  try {
    data = await res.json();
  } catch {
    throw new ApiError('The backend returned an invalid JSON response.');
  }

  return coerceResponse(data);
}

/** Compute UI summary statistics from the real backend results only. */
export function summarizeResults(results: TrademarkResult[]): TrademarkSummary {
  if (results.length === 0) {
    return {
      count: 0,
      maxCombined: 0,
      averageCombined: 0,
      highRiskCount: 0,
      mediumRiskCount: 0,
      lowRiskCount: 0,
      averageConfidence: 0,
      maxConfidence: 0,
    };
  }
  const combined = results.map((r) => r.combined_score);
  const conf = results.map((r) => r.ml_confidence);
  const sum = (xs: number[]) => xs.reduce((a, b) => a + b, 0);
  return {
    count: results.length,
    maxCombined: Math.max(...combined),
    averageCombined: sum(combined) / combined.length,
    highRiskCount: results.filter((r) => r.risk_label === 'High').length,
    mediumRiskCount: results.filter((r) => r.risk_label === 'Medium').length,
    lowRiskCount: results.filter((r) => r.risk_label === 'Low').length,
    averageConfidence: sum(conf) / conf.length,
    maxConfidence: Math.max(...conf),
  };
}
