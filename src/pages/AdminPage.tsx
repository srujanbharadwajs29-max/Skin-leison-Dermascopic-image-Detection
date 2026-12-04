import { useEffect, useState, type FormEvent } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  KeyRound,
  Loader2,
  LogOut,
  RefreshCw,
  ShieldCheck,
  Trash2,
  Upload,
} from 'lucide-react';
import {
  bootstrapAdminPassword,
  deleteArtifactJson,
  fetchAdminAuthStatus,
  fetchAdminOverview,
  loginAdmin,
  logoutAdmin,
  updateAdminConfig,
  uploadArtifactJson,
} from '../lib/api';
import type { AdminOverviewResponse } from '../types/api';

type ArtifactUploadKind =
  | 'dataset_audit'
  | 'training_history'
  | 'calibration'
  | 'evaluation_metrics';

export function AdminPage() {
  // Security rule: Bearer session token is kept strictly in React memory (never localStorage/sessionStorage)
  const [token, setToken] = useState<string | null>(null);
  const [authMode, setAuthMode] = useState<'loading' | 'unclaimed' | 'claimed' | 'env_configured'>(
    'loading'
  );
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [authError, setAuthError] = useState<string | null>(null);
  const [authSubmitting, setAuthSubmitting] = useState(false);

  const [overview, setOverview] = useState<AdminOverviewResponse | null>(null);
  const [loadingOverview, setLoadingOverview] = useState(false);
  const [overviewError, setOverviewError] = useState<string | null>(null);

  // Config editor fields
  const [maxUploadMb, setMaxUploadMb] = useState(10);
  const [dupWindowSec, setDupWindowSec] = useState(8);
  const [pythonApiUrl, setPythonApiUrl] = useState('');
  const [configNotice, setConfigNotice] = useState<string | null>(null);
  const [configError, setConfigError] = useState<string | null>(null);
  const [savingConfig, setSavingConfig] = useState(false);

  // Artifact JSON importer state
  const [artifactKind, setArtifactKind] = useState<ArtifactUploadKind>('evaluation_metrics');
  const [artifactMessage, setArtifactMessage] = useState<string | null>(null);
  const [artifactError, setArtifactError] = useState<string | null>(null);

  useEffect(() => {
    fetchAdminAuthStatus()
      .then((status) => setAuthMode(status.mode))
      .catch(() => setAuthMode('claimed'));
  }, []);

  const loadOverview = async (activeToken: string) => {
    setLoadingOverview(true);
    setOverviewError(null);
    try {
      const data = await fetchAdminOverview(activeToken);
      setOverview(data);
      setMaxUploadMb(data.config.max_upload_mb);
      setDupWindowSec(data.config.duplicate_window_seconds);
      setPythonApiUrl(data.config.python_api_url);
    } catch (err) {
      if (err instanceof Error && err.message === 'UNAUTHORIZED') {
        setToken(null);
        setOverview(null);
        setAuthError('Session expired. Please sign in again.');
      } else {
        setOverviewError(err instanceof Error ? err.message : 'Failed to load admin overview.');
      }
    } finally {
      setLoadingOverview(false);
    }
  };

  useEffect(() => {
    if (token) {
      loadOverview(token);
    }
  }, [token]);

  const handleBootstrap = async (e: FormEvent) => {
    e.preventDefault();
    setAuthError(null);
    if (password.length < 8) {
      setAuthError('Administrator password must be at least 8 characters long.');
      return;
    }
    if (password !== confirmPassword) {
      setAuthError('Passwords do not match.');
      return;
    }
    setAuthSubmitting(true);
    try {
      const session = await bootstrapAdminPassword(password);
      setToken(session.token);
      setAuthMode('claimed');
      setPassword('');
      setConfirmPassword('');
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : 'Could not initialize password.');
    } finally {
      setAuthSubmitting(false);
    }
  };

  const handleLogin = async (e: FormEvent) => {
    e.preventDefault();
    setAuthError(null);
    if (!password) {
      setAuthError('Please enter the administrator password.');
      return;
    }
    setAuthSubmitting(true);
    try {
      const session = await loginAdmin(password);
      setToken(session.token);
      setPassword('');
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : 'Authentication failed.');
    } finally {
      setAuthSubmitting(false);
    }
  };

  const handleLogout = async () => {
    if (token) {
      await logoutAdmin(token).catch(() => {});
    }
    setToken(null);
    setOverview(null);
  };

  const handleSaveConfig = async (e: FormEvent) => {
    e.preventDefault();
    if (!token) return;
    setSavingConfig(true);
    setConfigNotice(null);
    setConfigError(null);
    try {
      const updated = await updateAdminConfig(token, {
        max_upload_mb: Number(maxUploadMb),
        duplicate_window_seconds: Number(dupWindowSec),
        python_api_url: pythonApiUrl.trim(),
      });
      setMaxUploadMb(updated.max_upload_mb);
      setDupWindowSec(updated.duplicate_window_seconds);
      setPythonApiUrl(updated.python_api_url);
      setConfigNotice('Configuration saved to SQLite database.');
      await loadOverview(token);
    } catch (err) {
      setConfigError(err instanceof Error ? err.message : 'Could not save configuration.');
    } finally {
      setSavingConfig(false);
    }
  };

  const handleArtifactFile = async (file: File | undefined) => {
    if (!file || !token) return;
    setArtifactMessage(null);
    setArtifactError(null);
    try {
      const text = await file.text();
      const parsed = JSON.parse(text);
      const res = await uploadArtifactJson(token, artifactKind, parsed);
      setArtifactMessage(`Verified and imported ${res.filename}.`);
      await loadOverview(token);
    } catch (err) {
      setArtifactError(
        err instanceof Error ? err.message : 'Invalid JSON file or schema mismatch.'
      );
    }
  };

  const handleRemoveArtifact = async (kind: ArtifactUploadKind) => {
    if (!token) return;
    setArtifactMessage(null);
    setArtifactError(null);
    try {
      await deleteArtifactJson(token, kind);
      setArtifactMessage(`Removed ${kind}.json from artifacts directory.`);
      await loadOverview(token);
    } catch (err) {
      setArtifactError(err instanceof Error ? err.message : 'Failed to remove artifact.');
    }
  };

  // Unauthenticated View (First-Run Claim or Standard Sign-In)
  if (!token) {
    return (
      <div className="mx-auto max-w-md px-4 py-14 sm:px-6">
        <div className="rounded-lg border border-slate-200 bg-white p-6 sm:p-8 space-y-6">
          <div className="space-y-2">
            <KeyRound className="h-6 w-6 text-[#0E7490]" aria-hidden="true" />
            <h1 className="text-xl font-bold text-[#0F172A]">
              {authMode === 'unclaimed'
                ? 'Initialize Administrator Access'
                : 'Administrator Sign In'}
            </h1>
            <p className="text-xs leading-relaxed text-slate-600">
              {authMode === 'unclaimed'
                ? 'No administrator password is set yet. Create the initial server-hashed passcode to secure system diagnostics, configuration, and experiment artifacts. Setting ADMIN_PASSWORD in environment secrets always overrides this passcode.'
                : authMode === 'env_configured'
                  ? 'Enter the administrator passcode configured via server environment variables.'
                  : 'Enter your administrator password to inspect backend health, model artifacts, and privacy-safe metadata logs.'}
            </p>
          </div>

          {authMode === 'loading' ? (
            <div className="py-6 text-center">
              <Loader2 className="mx-auto h-5 w-5 animate-spin text-[#0E7490]" aria-hidden="true" />
            </div>
          ) : authMode === 'unclaimed' ? (
            <form onSubmit={handleBootstrap} className="space-y-4">
              <div className="space-y-1.5">
                <label htmlFor="admin-new-password" className="block text-xs font-medium text-[#0F172A]">
                  Create Administrator Password (min 8 characters)
                </label>
                <input
                  id="admin-new-password"
                  type="password"
                  required
                  minLength={8}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  className="w-full min-h-[42px] rounded-md border border-slate-300 px-3 py-2 text-sm text-[#0F172A] focus:border-[#0E7490] focus:outline-none focus:ring-2 focus:ring-[#0E7490]/20"
                />
              </div>
              <div className="space-y-1.5">
                <label htmlFor="admin-confirm-password" className="block text-xs font-medium text-[#0F172A]">
                  Confirm Password
                </label>
                <input
                  id="admin-confirm-password"
                  type="password"
                  required
                  minLength={8}
                  value={confirmPassword}
                  onChange={(e) => setConfirmPassword(e.target.value)}
                  className="w-full min-h-[42px] rounded-md border border-slate-300 px-3 py-2 text-sm text-[#0F172A] focus:border-[#0E7490] focus:outline-none focus:ring-2 focus:ring-[#0E7490]/20"
                />
              </div>

              {authError && (
                <div
                  role="alert"
                  className="rounded-md border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800"
                >
                  {authError}
                </div>
              )}

              <button
                type="submit"
                disabled={authSubmitting}
                className="inline-flex min-h-[44px] w-full items-center justify-center rounded-md bg-[#0E7490] px-4 py-2 text-sm font-medium text-white hover:bg-[#155E75] disabled:opacity-50"
              >
                {authSubmitting ? 'Saving Passcode...' : 'Claim Administrator Access'}
              </button>
            </form>
          ) : (
            <form onSubmit={handleLogin} className="space-y-4">
              <div className="space-y-1.5">
                <label htmlFor="admin-password" className="block text-xs font-medium text-[#0F172A]">
                  Administrator Password
                </label>
                <input
                  id="admin-password"
                  type="password"
                  required
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  className="w-full min-h-[42px] rounded-md border border-slate-300 px-3 py-2 text-sm text-[#0F172A] focus:border-[#0E7490] focus:outline-none focus:ring-2 focus:ring-[#0E7490]/20"
                />
              </div>

              {authError && (
                <div
                  role="alert"
                  className="rounded-md border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800"
                >
                  {authError}
                </div>
              )}

              <button
                type="submit"
                disabled={authSubmitting}
                className="inline-flex min-h-[44px] w-full items-center justify-center rounded-md bg-[#0E7490] px-4 py-2 text-sm font-medium text-white hover:bg-[#155E75] disabled:opacity-50"
              >
                {authSubmitting ? 'Verifying...' : 'Sign In'}
              </button>
            </form>
          )}
        </div>
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-[1200px] px-4 py-10 sm:px-6 lg:px-8 space-y-8">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-x-2 text-xs font-medium text-slate-500">
            <span>Protected Administration Console</span>
            <span aria-hidden="true">·</span>
            <span>Bearer Session Active</span>
            <span aria-hidden="true">·</span>
            <span>No Medical Images Stored</span>
          </div>
          <h1 className="text-2xl font-bold tracking-tight text-[#0F172A] sm:text-3xl">
            System Diagnostics & Artifact Management
          </h1>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => loadOverview(token)}
            disabled={loadingOverview}
            className="inline-flex min-h-[40px] items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3.5 py-2 text-xs font-medium text-[#0F172A] hover:bg-slate-50"
          >
            <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Refresh</span>
          </button>
          <button
            type="button"
            onClick={handleLogout}
            className="inline-flex min-h-[40px] items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
          >
            <LogOut className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Sign Out</span>
          </button>
        </div>
      </div>

      {overviewError && (
        <div
          role="alert"
          className="rounded-lg border border-rose-200 bg-rose-50 p-4 text-xs text-rose-800 flex items-center gap-2"
        >
          <AlertCircle className="h-4 w-4 shrink-0" aria-hidden="true" />
          <span>{overviewError}</span>
        </div>
      )}

      {loadingOverview && !overview ? (
        <div className="py-12 text-center">
          <Loader2 className="mx-auto h-6 w-6 animate-spin text-[#0E7490]" aria-hidden="true" />
        </div>
      ) : (
        overview && (
          <div className="space-y-8">
            {/* System & Model Readiness Strip */}
            <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
              <div className="rounded-lg border border-slate-200 bg-white p-5">
                <p className="text-xs text-slate-500">Backend & SQLite Health</p>
                <p className="mt-1 text-base font-semibold text-[#0F172A]">
                  Operational · SQLite Connected
                </p>
                <p className="mt-1 font-mono text-xs text-slate-500 tabular-nums">
                  Node {overview.health.node_version} · Up {overview.health.uptime_seconds}s
                </p>
              </div>
              <div className="rounded-lg border border-slate-200 bg-white p-5">
                <p className="text-xs text-slate-500">PyTorch FastAPI Inference Bridge</p>
                <p className="mt-1 text-base font-semibold text-[#0F172A]">
                  {overview.python_bridge.reachable
                    ? overview.python_bridge.model_ready
                      ? 'Connected · Model Ready'
                      : 'Connected · Weights Missing'
                    : 'Not Connected'}
                </p>
                <p className="mt-1 font-mono text-xs text-slate-500 truncate">
                  {overview.python_bridge.configured_url ?? 'No loopback URL configured'}
                </p>
              </div>
              <div className="rounded-lg border border-slate-200 bg-white p-5">
                <p className="text-xs text-slate-500">Calibration & Model Version</p>
                <p className="mt-1 text-base font-semibold text-[#0F172A]">
                  {overview.artifacts.modelVersion ?? 'Not Loaded'}
                </p>
                <p className="mt-1 font-mono text-xs text-slate-500 tabular-nums">
                  T ={' '}
                  {overview.artifacts.calibrationTemperature !== null
                    ? overview.artifacts.calibrationTemperature.toFixed(4)
                    : 'Unfitted'}
                </p>
              </div>
              <div className="rounded-lg border border-slate-200 bg-white p-5">
                <p className="text-xs text-slate-500">Logged Analysis Requests</p>
                <p className="mt-1 font-mono text-2xl font-semibold text-[#0F172A] tabular-nums">
                  {overview.analysis_counts.total}
                </p>
                <p className="mt-1 font-mono text-xs text-slate-500 tabular-nums">
                  Completed: {overview.analysis_counts.completed} · Non-completed:{' '}
                  {overview.analysis_counts.errors}
                </p>
              </div>
            </section>

            {/* Artifact Inventory + JSON Importer + Config Editor */}
            <section className="grid grid-cols-1 gap-6 lg:grid-cols-12">
              <div className="lg:col-span-7 rounded-lg border border-slate-200 bg-white p-6 space-y-5">
                <div className="space-y-1">
                  <h2 className="text-base font-semibold text-[#0F172A]">
                    Experiment & Model Artifact Readiness
                  </h2>
                  <p className="text-xs text-slate-600">
                    Import schema-validated JSON artifacts generated by <code className="font-mono">ml/dataset_audit.py</code>,{' '}
                    <code className="font-mono">ml/train.py</code>, or{' '}
                    <code className="font-mono">ml/evaluate.py</code>.
                  </p>
                </div>

                <div className="overflow-x-auto">
                  <table className="min-w-full divide-y divide-slate-200 text-xs">
                    <thead className="bg-slate-50 text-slate-600">
                      <tr>
                        <th className="px-3 py-2 text-left">Artifact</th>
                        <th className="px-3 py-2 text-left">Status</th>
                        <th className="px-3 py-2 text-right">Action</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200">
                      {[
                        {
                          label: 'model_best.pt (PyTorch CNN Weights)',
                          present: overview.artifacts.checkpointPresent,
                          kind: null,
                        },
                        {
                          label: 'dataset_audit.json',
                          present: overview.artifacts.datasetAuditPresent,
                          kind: 'dataset_audit' as ArtifactUploadKind,
                        },
                        {
                          label: 'training_history.json',
                          present: overview.artifacts.trainingHistoryPresent,
                          kind: 'training_history' as ArtifactUploadKind,
                        },
                        {
                          label: 'calibration.json',
                          present: overview.artifacts.calibrationPresent,
                          kind: 'calibration' as ArtifactUploadKind,
                        },
                        {
                          label: 'evaluation_metrics.json',
                          present: overview.artifacts.evaluationMetricsPresent,
                          kind: 'evaluation_metrics' as ArtifactUploadKind,
                        },
                      ].map((row) => (
                        <tr key={row.label}>
                          <td className="px-3 py-2.5 font-mono text-[#0F172A]">{row.label}</td>
                          <td className="px-3 py-2.5 font-mono">
                            {row.present ? (
                              <span className="inline-flex items-center gap-1 text-emerald-700">
                                <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
                                Present
                              </span>
                            ) : (
                              <span className="text-slate-500">Missing</span>
                            )}
                          </td>
                          <td className="px-3 py-2.5 text-right">
                            {row.kind && row.present && (
                              <button
                                type="button"
                                onClick={() => handleRemoveArtifact(row.kind!)}
                                className="inline-flex items-center gap-1 text-slate-600 hover:text-rose-700"
                              >
                                <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                                <span>Clear</span>
                              </button>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                {/* Upload JSON Artifact Form */}
                <div className="rounded-md border border-slate-200 bg-slate-50 p-4 space-y-3">
                  <p className="text-xs font-semibold text-[#0F172A]">
                    Import Validated JSON Experiment Artifact
                  </p>
                  <div className="flex flex-wrap items-center gap-3">
                    <select
                      aria-label="Artifact type"
                      value={artifactKind}
                      onChange={(e) => setArtifactKind(e.target.value as ArtifactUploadKind)}
                      className="min-h-[40px] rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs text-[#0F172A]"
                    >
                      <option value="evaluation_metrics">evaluation_metrics.json</option>
                      <option value="dataset_audit">dataset_audit.json</option>
                      <option value="training_history">training_history.json</option>
                      <option value="calibration">calibration.json</option>
                    </select>
                    <label className="inline-flex min-h-[40px] cursor-pointer items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3.5 py-1.5 text-xs font-medium text-[#0F172A] hover:bg-slate-50">
                      <Upload className="h-3.5 w-3.5 text-[#0E7490]" aria-hidden="true" />
                      <span>Select JSON File</span>
                      <input
                        type="file"
                        accept="application/json,.json"
                        className="sr-only"
                        onChange={(e) => {
                          handleArtifactFile(e.target.files?.[0]);
                          e.target.value = '';
                        }}
                      />
                    </label>
                  </div>
                  {artifactMessage && (
                    <p className="text-xs text-emerald-700">{artifactMessage}</p>
                  )}
                  {artifactError && (
                    <p role="alert" className="text-xs text-rose-700">
                      {artifactError}
                    </p>
                  )}
                </div>
              </div>

              {/* Application Configuration */}
              <div className="lg:col-span-5 rounded-lg border border-slate-200 bg-white p-6 space-y-5">
                <h2 className="text-base font-semibold text-[#0F172A]">
                  Application Configuration
                </h2>

                <form onSubmit={handleSaveConfig} className="space-y-4">
                  <div className="space-y-1">
                    <label htmlFor="cfg-max-mb" className="block text-xs font-medium text-[#0F172A]">
                      Max Upload File Size (1–10 MB)
                    </label>
                    <input
                      id="cfg-max-mb"
                      type="number"
                      min={1}
                      max={10}
                      value={maxUploadMb}
                      onChange={(e) => setMaxUploadMb(Number(e.target.value))}
                      className="w-full min-h-[40px] rounded-md border border-slate-300 px-3 py-1.5 font-mono text-sm"
                    />
                  </div>
                  <div className="space-y-1">
                    <label htmlFor="cfg-dup-sec" className="block text-xs font-medium text-[#0F172A]">
                      Duplicate Submission Guard Window (2–60 sec)
                    </label>
                    <input
                      id="cfg-dup-sec"
                      type="number"
                      min={2}
                      max={60}
                      value={dupWindowSec}
                      onChange={(e) => setDupWindowSec(Number(e.target.value))}
                      className="w-full min-h-[40px] rounded-md border border-slate-300 px-3 py-1.5 font-mono text-sm"
                    />
                  </div>
                  <div className="space-y-1">
                    <label htmlFor="cfg-py-url" className="block text-xs font-medium text-[#0F172A]">
                      Local FastAPI Inference URL (localhost / 127.0.0.1 only)
                    </label>
                    <input
                      id="cfg-py-url"
                      type="text"
                      placeholder="http://127.0.0.1:8000"
                      value={pythonApiUrl}
                      onChange={(e) => setPythonApiUrl(e.target.value)}
                      className="w-full min-h-[40px] rounded-md border border-slate-300 px-3 py-1.5 font-mono text-xs"
                    />
                  </div>

                  {configNotice && <p className="text-xs text-emerald-700">{configNotice}</p>}
                  {configError && (
                    <p role="alert" className="text-xs text-rose-700">
                      {configError}
                    </p>
                  )}

                  <button
                    type="submit"
                    disabled={savingConfig}
                    className="inline-flex min-h-[42px] w-full items-center justify-center rounded-md bg-[#0E7490] px-4 py-2 text-xs font-medium text-white hover:bg-[#155E75] disabled:opacity-50"
                  >
                    {savingConfig ? 'Saving...' : 'Save Configuration'}
                  </button>
                </form>

                <div className="rounded-md border border-slate-200 bg-slate-50 p-3.5 text-xs space-y-1">
                  <div className="flex items-center gap-1.5 font-semibold text-[#0F172A]">
                    <ShieldCheck className="h-4 w-4 text-[#0E7490]" aria-hidden="true" />
                    <span>Enforced Privacy Invariant</span>
                  </div>
                  <p className="text-slate-600">{overview.privacy_policy.storage_mode}.</p>
                  <p className="text-slate-500">Logged: {overview.privacy_policy.logged_fields}.</p>
                </div>
              </div>
            </section>

            {/* Permitted Analysis Metadata Table */}
            <section className="rounded-lg border border-slate-200 bg-white p-6 space-y-4">
              <div className="space-y-1">
                <h2 className="text-base font-semibold text-[#0F172A]">
                  Recent Analysis Metadata (Zero Medical Images Exposed)
                </h2>
                <p className="text-xs text-slate-500">
                  Stores operational hashes, dimensions, prediction codes, and latency measurements
                  only.
                </p>
              </div>
              {overview.recent_analyses.length === 0 ? (
                <p className="text-xs text-slate-500">No analysis requests recorded yet.</p>
              ) : (
                <div className="overflow-x-auto">
                  <table className="min-w-full divide-y divide-slate-200 text-xs">
                    <thead className="bg-slate-50 text-slate-600">
                      <tr>
                        <th className="px-3 py-2 text-left">Timestamp</th>
                        <th className="px-3 py-2 text-left">Hash Prefix</th>
                        <th className="px-3 py-2 text-left">Dims</th>
                        <th className="px-3 py-2 text-left">Status</th>
                        <th className="px-3 py-2 text-left">Pred</th>
                        <th className="px-3 py-2 text-right">Cal. Conf</th>
                        <th className="px-3 py-2 text-right">Latency</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200 font-mono tabular-nums">
                      {overview.recent_analyses.map((row) => (
                        <tr key={row.id}>
                          <td className="px-3 py-2 text-slate-600">
                            {new Date(row.created_at).toLocaleString()}
                          </td>
                          <td className="px-3 py-2 text-[#0F172A]">
                            {row.request_hash.slice(0, 10)}
                          </td>
                          <td className="px-3 py-2 text-slate-600">
                            {row.image_width && row.image_height
                              ? `${row.image_width}×${row.image_height}`
                              : '—'}
                          </td>
                          <td className="px-3 py-2 text-[#0F172A]">{row.status}</td>
                          <td className="px-3 py-2">{row.predicted_class ?? '—'}</td>
                          <td className="px-3 py-2 text-right">
                            {row.calibrated_confidence !== null
                              ? `${(row.calibrated_confidence * 100).toFixed(1)}%`
                              : '—'}
                          </td>
                          <td className="px-3 py-2 text-right">
                            {row.inference_time_ms !== null
                              ? `${row.inference_time_ms.toFixed(1)} ms`
                              : '—'}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>

            {/* Error Logs */}
            <section className="rounded-lg border border-slate-200 bg-white p-6 space-y-4">
              <h2 className="text-base font-semibold text-[#0F172A]">Recent System Error Logs</h2>
              {overview.recent_errors.length === 0 ? (
                <p className="text-xs text-slate-500">No error events logged.</p>
              ) : (
                <div className="overflow-x-auto">
                  <table className="min-w-full divide-y divide-slate-200 text-xs">
                    <thead className="bg-slate-50 text-slate-600">
                      <tr>
                        <th className="px-3 py-2 text-left">Timestamp</th>
                        <th className="px-3 py-2 text-left">Route</th>
                        <th className="px-3 py-2 text-left">Code</th>
                        <th className="px-3 py-2 text-left">Sanitized Message</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200">
                      {overview.recent_errors.map((err) => (
                        <tr key={err.id}>
                          <td className="px-3 py-2 font-mono text-slate-600 whitespace-nowrap">
                            {new Date(err.created_at).toLocaleString()}
                          </td>
                          <td className="px-3 py-2 font-mono text-[#0F172A]">{err.route}</td>
                          <td className="px-3 py-2 font-mono text-rose-700">{err.error_code}</td>
                          <td className="px-3 py-2 text-slate-700">{err.message}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>
          </div>
        )
      )}
    </div>
  );
}
