import type {
  AdminOverviewResponse,
  AnalysisMissingModelResponse,
  AnalysisSuccessResponse,
  EvaluationResponse,
  HealthResponse,
  ModelInfoResponse,
} from '../types/api';

async function parseJsonSafe<T>(res: Response): Promise<T> {
  const text = await res.text();
  try {
    return JSON.parse(text) as T;
  } catch {
    throw new Error(`Unexpected response format (HTTP ${res.status}).`);
  }
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch('/api/health');
  if (!res.ok) throw new Error(`Health check failed (HTTP ${res.status})`);
  return parseJsonSafe<HealthResponse>(res);
}

export async function fetchModelInfo(): Promise<ModelInfoResponse> {
  const res = await fetch('/api/model-info');
  if (!res.ok) throw new Error(`Model info failed (HTTP ${res.status})`);
  return parseJsonSafe<ModelInfoResponse>(res);
}

export async function fetchEvaluation(): Promise<EvaluationResponse> {
  const res = await fetch('/api/evaluation');
  if (!res.ok) throw new Error(`Evaluation fetch failed (HTTP ${res.status})`);
  return parseJsonSafe<EvaluationResponse>(res);
}

export type AnalyzeResult =
  | { kind: 'success'; data: AnalysisSuccessResponse }
  | { kind: 'missing_model'; data: AnalysisMissingModelResponse }
  | { kind: 'error'; status: number; code: string; message: string };

export async function submitImageForAnalysis(
  file: File,
  overlayAlpha: number
): Promise<AnalyzeResult> {
  const form = new FormData();
  form.append('image', file);
  form.append('overlay_alpha', String(overlayAlpha));

  const res = await fetch('/api/analyze', {
    method: 'POST',
    body: form,
  });

  if (res.ok) {
    const data = await parseJsonSafe<AnalysisSuccessResponse>(res);
    return { kind: 'success', data };
  }

  const body = await parseJsonSafe<AnalysisMissingModelResponse>(res);
  if (res.status === 503 && body.error?.code === 'MODEL_ARTIFACT_MISSING') {
    return { kind: 'missing_model', data: body };
  }

  return {
    kind: 'error',
    status: res.status,
    code: body.error?.code ?? 'REQUEST_FAILED',
    message: body.error?.message ?? `Analysis request failed (HTTP ${res.status}).`,
  };
}

export async function fetchAdminAuthStatus(): Promise<{
  mode: 'env_configured' | 'claimed' | 'unclaimed';
  claimedAt: string | null;
}> {
  const res = await fetch('/api/admin/auth-status');
  if (!res.ok) throw new Error('Could not check administrator authentication status.');
  return parseJsonSafe(res);
}

export async function bootstrapAdminPassword(
  password: string
): Promise<{ token: string; expires_at: string }> {
  const res = await fetch('/api/admin/bootstrap', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ password }),
  });
  const data = await parseJsonSafe<{
    token?: string;
    expires_at?: string;
    error?: { message: string };
  }>(res);
  if (!res.ok || !data.token || !data.expires_at) {
    throw new Error(data.error?.message ?? 'Unable to initialize administrator password.');
  }
  return { token: data.token, expires_at: data.expires_at };
}

export async function loginAdmin(
  password: string
): Promise<{ token: string; expires_at: string }> {
  const res = await fetch('/api/admin/login', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ password }),
  });
  const data = await parseJsonSafe<{
    token?: string;
    expires_at?: string;
    error?: { message: string };
  }>(res);
  if (!res.ok || !data.token || !data.expires_at) {
    throw new Error(data.error?.message ?? 'Administrator sign-in failed.');
  }
  return { token: data.token, expires_at: data.expires_at };
}

export async function logoutAdmin(token: string): Promise<void> {
  await fetch('/api/admin/logout', {
    method: 'POST',
    headers: { Authorization: `Bearer ${token}` },
  });
}

export async function fetchAdminOverview(token: string): Promise<AdminOverviewResponse> {
  const res = await fetch('/api/admin/overview', {
    headers: { Authorization: `Bearer ${token}` },
  });
  if (res.status === 401) {
    throw new Error('UNAUTHORIZED');
  }
  if (!res.ok) {
    throw new Error(`Failed to load admin overview (HTTP ${res.status}).`);
  }
  return parseJsonSafe<AdminOverviewResponse>(res);
}

export async function updateAdminConfig(
  token: string,
  payload: {
    max_upload_mb?: number;
    duplicate_window_seconds?: number;
    python_api_url?: string;
  }
): Promise<AdminOverviewResponse['config']> {
  const res = await fetch('/api/admin/config', {
    method: 'PATCH',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${token}`,
    },
    body: JSON.stringify(payload),
  });
  const data = await parseJsonSafe<{
    config?: AdminOverviewResponse['config'];
    error?: { message: string };
  }>(res);
  if (!res.ok || !data.config) {
    throw new Error(data.error?.message ?? 'Failed to update configuration.');
  }
  return data.config;
}

export async function uploadArtifactJson(
  token: string,
  kind: 'dataset_audit' | 'training_history' | 'calibration' | 'evaluation_metrics',
  jsonPayload: unknown
): Promise<{ saved: boolean; filename: string }> {
  const res = await fetch(`/api/admin/artifacts/${kind}`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${token}`,
    },
    body: JSON.stringify(jsonPayload),
  });
  const data = await parseJsonSafe<{
    saved?: boolean;
    filename?: string;
    error?: { message: string };
  }>(res);
  if (!res.ok || !data.saved || !data.filename) {
    throw new Error(data.error?.message ?? 'Artifact validation failed.');
  }
  return { saved: data.saved, filename: data.filename };
}

export async function deleteArtifactJson(
  token: string,
  kind: 'dataset_audit' | 'training_history' | 'calibration' | 'evaluation_metrics'
): Promise<void> {
  const res = await fetch(`/api/admin/artifacts/${kind}`, {
    method: 'DELETE',
    headers: { Authorization: `Bearer ${token}` },
  });
  if (!res.ok) {
    throw new Error('Failed to remove artifact.');
  }
}
