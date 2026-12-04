import { useEffect, useRef, useState, type ChangeEvent, type DragEvent } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  FileImage,
  Info,
  Loader2,
  RefreshCw,
  Sliders,
  Trash2,
  Upload,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { DisclaimerBanner } from '../components/DisclaimerBanner';
import { submitImageForAnalysis } from '../lib/api';
import type {
  AnalysisMissingModelResponse,
  AnalysisSuccessResponse,
  RouteId,
} from '../types/api';

interface AnalyzePageProps {
  onNavigate: (route: RouteId) => void;
}

const ACCEPTED_TYPES = ['image/jpeg', 'image/png', 'image/webp'];
const MAX_CLIENT_BYTES = 10 * 1024 * 1024;

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function AnalyzePage({ onNavigate }: AnalyzePageProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [naturalDims, setNaturalDims] = useState<{ width: number; height: number } | null>(null);
  const [dragActive, setDragActive] = useState(false);

  const [overlayAlpha, setOverlayAlpha] = useState<number>(0.45);
  const [viewMode, setViewMode] = useState<'side-by-side' | 'interactive'>('side-by-side');

  const [clientError, setClientError] = useState<string | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [statusAnnouncement, setStatusAnnouncement] = useState('');

  const [successResult, setSuccessResult] = useState<AnalysisSuccessResponse | null>(null);
  const [missingModelResult, setMissingModelResult] =
    useState<AnalysisMissingModelResponse | null>(null);
  const [serverError, setServerError] = useState<{ code: string; message: string } | null>(null);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const clearSelection = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(null);
    setPreviewUrl(null);
    setNaturalDims(null);
    setClientError(null);
    setSuccessResult(null);
    setMissingModelResult(null);
    setServerError(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
    setStatusAnnouncement('Selected image removed.');
  };

  const acceptFile = (file: File) => {
    setClientError(null);
    setSuccessResult(null);
    setMissingModelResult(null);
    setServerError(null);

    if (!ACCEPTED_TYPES.includes(file.type)) {
      setClientError(
        `Unsupported file type (${file.type || 'unknown'}). Upload a JPEG, PNG, or WEBP dermoscopic image.`
      );
      return;
    }
    if (file.size === 0) {
      setClientError('The selected file is empty.');
      return;
    }
    if (file.size > MAX_CLIENT_BYTES) {
      setClientError('File exceeds the 10 MB maximum upload limit.');
      return;
    }

    if (previewUrl) URL.revokeObjectURL(previewUrl);
    const nextUrl = URL.createObjectURL(file);
    setSelectedFile(file);
    setPreviewUrl(nextUrl);
    setNaturalDims(null);
    setStatusAnnouncement(`Loaded image ${file.name} for validation and analysis.`);
  };

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) acceptFile(file);
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    const file = e.dataTransfer.files?.[0];
    if (file) acceptFile(file);
  };

  const handleRunAnalysis = async () => {
    if (!selectedFile || isAnalyzing) return;
    setIsAnalyzing(true);
    setClientError(null);
    setServerError(null);
    setMissingModelResult(null);
    setSuccessResult(null);
    setStatusAnnouncement('Submitting dermoscopic image to backend validation and inference pipeline.');

    try {
      const outcome = await submitImageForAnalysis(selectedFile, overlayAlpha);
      if (outcome.kind === 'success') {
        setSuccessResult(outcome.data);
        setStatusAnnouncement(
          `Analysis complete. Predicted category: ${outcome.data.predicted_label}.`
        );
      } else if (outcome.kind === 'missing_model') {
        setMissingModelResult(outcome.data);
        setStatusAnnouncement(
          'Image validation succeeded, but trained model artifacts are not loaded in this runtime.'
        );
      } else {
        setServerError({ code: outcome.code, message: outcome.message });
        setStatusAnnouncement(`Analysis error: ${outcome.message}`);
      }
    } catch (err) {
      const message =
        err instanceof Error ? err.message : 'Network error communicating with backend API.';
      setServerError({ code: 'NETWORK_ERROR', message });
      setStatusAnnouncement(`Network error: ${message}`);
    } finally {
      setIsAnalyzing(false);
    }
  };

  return (
    <div className="mx-auto max-w-[1200px] px-4 py-10 sm:px-6 lg:px-8 space-y-8">
      <div className="sr-only" aria-live="polite">
        {statusAnnouncement}
      </div>

      {/* Page Header */}
      <div className="space-y-2">
        <div className="flex flex-wrap items-center gap-x-2 text-xs font-medium text-slate-500">
          <span>Dermoscopic Analysis Workspace</span>
          <span aria-hidden="true">·</span>
          <span>HAM10000 7-Class Taxonomy</span>
          <span aria-hidden="true">·</span>
          <span>Zero Server Image Retention</span>
        </div>
        <h1 className="text-2xl font-bold tracking-tight text-[#0F172A] sm:text-3xl">
          Analyze Dermoscopic Skin Lesion Image
        </h1>
        <p className="max-w-3xl text-sm leading-relaxed text-slate-600">
          This pipeline is designed specifically for polarized or non-polarized{' '}
          <strong className="font-semibold text-[#0F172A]">dermoscopic images</strong>. Standard
          smartphone photographs differ substantially in magnification, illumination, and surface
          glare and are not equivalent to dermoscopic inputs.
        </p>
      </div>

      <DisclaimerBanner compact title="Pre-Analysis Medical Safety Notice" />

      {/* Main Workspace Grid */}
      <div className="grid grid-cols-1 gap-8 lg:grid-cols-12">
        {/* Left: Upload & Controls */}
        <section
          aria-labelledby="upload-section-heading"
          className="lg:col-span-5 rounded-lg border border-slate-200 bg-white p-6 space-y-5 self-start"
        >
          <h2 id="upload-section-heading" className="text-base font-semibold text-[#0F172A]">
            1. Dermoscopic Image Input
          </h2>

          <input
            ref={fileInputRef}
            id="dermoscopic-file-input"
            type="file"
            accept="image/jpeg,image/png,image/webp"
            onChange={handleFileChange}
            className="sr-only"
          />

          {!selectedFile ? (
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setDragActive(true);
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={handleDrop}
              className={`rounded-lg border border-dashed p-8 text-center transition-colors ${
                dragActive
                  ? 'border-[#0E7490] bg-[#0E7490]/5'
                  : 'border-slate-300 bg-slate-50/70 hover:border-slate-400'
              }`}
            >
              <Upload className="mx-auto h-8 w-8 text-[#0E7490]" aria-hidden="true" />
              <p className="mt-3 text-sm font-medium text-[#0F172A]">
                Drag and drop a dermoscopic image here
              </p>
              <p className="mt-1 text-xs text-slate-500">
                Supported formats: JPEG, PNG, WEBP · Maximum size: 10 MB · Min 64×64 px
              </p>
              <div className="mt-5">
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  className="inline-flex min-h-[44px] items-center justify-center rounded-md border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-[#0F172A] hover:bg-slate-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0E7490]"
                >
                  Browse Files
                </button>
              </div>
            </div>
          ) : (
            <div className="space-y-4">
              <div className="overflow-hidden rounded-md border border-slate-200 bg-slate-100">
                {previewUrl && (
                  <img
                    src={previewUrl}
                    alt={`Selected dermoscopic lesion preview: ${selectedFile.name}`}
                    onLoad={(e) => {
                      const img = e.currentTarget;
                      setNaturalDims({ width: img.naturalWidth, height: img.naturalHeight });
                    }}
                    className="max-h-72 w-full object-contain bg-slate-950/5"
                  />
                )}
              </div>

              {/* File metadata table */}
              <dl className="grid grid-cols-2 gap-3 rounded-md border border-slate-200 bg-slate-50 p-3.5 text-xs">
                <div>
                  <dt className="text-slate-500">File Name</dt>
                  <dd className="mt-0.5 truncate font-mono font-medium text-[#0F172A]">
                    {selectedFile.name}
                  </dd>
                </div>
                <div>
                  <dt className="text-slate-500">File Size</dt>
                  <dd className="mt-0.5 font-mono font-medium text-[#0F172A] tabular-nums">
                    {formatBytes(selectedFile.size)}
                  </dd>
                </div>
                <div>
                  <dt className="text-slate-500">Declared Type</dt>
                  <dd className="mt-0.5 font-mono text-[#0F172A]">{selectedFile.type}</dd>
                </div>
                <div>
                  <dt className="text-slate-500">Decoded Dimensions</dt>
                  <dd className="mt-0.5 font-mono text-[#0F172A] tabular-nums">
                    {naturalDims ? `${naturalDims.width} × ${naturalDims.height} px` : 'Reading...'}
                  </dd>
                </div>
              </dl>

              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  disabled={isAnalyzing}
                  className="inline-flex min-h-[40px] items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3.5 py-2 text-xs font-medium text-[#0F172A] hover:bg-slate-50 disabled:opacity-50"
                >
                  <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Replace Image</span>
                </button>
                <button
                  type="button"
                  onClick={clearSelection}
                  disabled={isAnalyzing}
                  className="inline-flex min-h-[40px] items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
                >
                  <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Remove Image</span>
                </button>
              </div>
            </div>
          )}

          {/* Grad-CAM Overlay Opacity Control */}
          <div className="space-y-2 border-t border-slate-200 pt-4">
            <div className="flex items-center justify-between text-xs">
              <label
                htmlFor="gradcam-alpha"
                className="inline-flex items-center gap-1.5 font-medium text-[#0F172A]"
              >
                <Sliders className="h-3.5 w-3.5 text-[#0E7490]" aria-hidden="true" />
                <span>Grad-CAM Overlay Opacity</span>
              </label>
              <span className="font-mono text-slate-700 tabular-nums">
                {Math.round(overlayAlpha * 100)}%
              </span>
            </div>
            <input
              id="gradcam-alpha"
              type="range"
              min={0.1}
              max={0.9}
              step={0.05}
              value={overlayAlpha}
              onChange={(e) => setOverlayAlpha(Number(e.target.value))}
              className="w-full accent-[#0E7490]"
            />
            <p className="text-xs text-slate-500">
              Controls blend intensity between the original dermoscopic input and the Grad-CAM
              attribution heatmap.
            </p>
          </div>

          {clientError && (
            <div
              role="alert"
              className="rounded-md border border-rose-200 bg-rose-50 px-3.5 py-3 text-xs text-rose-800 flex items-start gap-2"
            >
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
              <span>{clientError}</span>
            </div>
          )}

          <button
            type="button"
            onClick={handleRunAnalysis}
            disabled={!selectedFile || isAnalyzing}
            className="inline-flex min-h-[44px] w-full items-center justify-center gap-2 rounded-md bg-[#0E7490] px-5 py-2.5 text-sm font-medium text-white transition-colors hover:bg-[#155E75] disabled:cursor-not-allowed disabled:bg-slate-300 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0E7490] focus-visible:ring-offset-2"
          >
            {isAnalyzing ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                <span>Validating & Running Pipeline...</span>
              </>
            ) : (
              <span>Run Calibrated Analysis</span>
            )}
          </button>

          <p className="text-xs leading-relaxed text-slate-500">
            Privacy guarantee: uploaded images are validated in volatile memory and discarded
            immediately after processing. No medical images are saved to server storage.
          </p>
        </section>

        {/* Right: Results / Validation / Empty State */}
        <section
          aria-labelledby="results-section-heading"
          className="lg:col-span-7 space-y-6"
        >
          <h2 id="results-section-heading" className="sr-only">
            Analysis Output
          </h2>

          {/* Initial / Empty State */}
          {!isAnalyzing && !successResult && !missingModelResult && !serverError && (
            <div className="rounded-lg border border-slate-200 bg-white p-8 text-center space-y-3">
              <FileImage className="mx-auto h-9 w-9 text-slate-400" aria-hidden="true" />
              <h3 className="text-base font-semibold text-[#0F172A]">
                Ready for Dermoscopic Validation & Classification
              </h3>
              <p className="mx-auto max-w-md text-sm leading-relaxed text-slate-600">
                Select a JPEG, PNG, or WEBP dermoscopic lesion image on the left and run analysis to
                execute binary header validation, deterministic 224×224 preprocessing, calibrated
                seven-class CNN inference, and genuine Grad-CAM attribution.
              </p>
            </div>
          )}

          {/* Genuine Processing State (no fabricated percentages) */}
          {isAnalyzing && (
            <div
              role="status"
              className="rounded-lg border border-slate-200 bg-white p-8 text-center space-y-3"
            >
              <Loader2 className="mx-auto h-8 w-8 animate-spin text-[#0E7490]" aria-hidden="true" />
              <h3 className="text-base font-semibold text-[#0F172A]">
                Processing Request on Server
              </h3>
              <p className="mx-auto max-w-md text-sm text-slate-600">
                Executing magic-byte validation, dimension checks, and querying the configured CNN
                inference pipeline.
              </p>
            </div>
          )}

          {/* Validation / API Error State */}
          {serverError && (
            <div
              role="alert"
              className="rounded-lg border border-rose-200 bg-white p-6 space-y-4"
            >
              <div className="flex items-start gap-3">
                <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-rose-700" aria-hidden="true" />
                <div className="space-y-1">
                  <h3 className="text-base font-semibold text-[#0F172A]">
                    Request Validation Error ({serverError.code})
                  </h3>
                  <p className="text-sm text-slate-700">{serverError.message}</p>
                </div>
              </div>
              <button
                type="button"
                onClick={handleRunAnalysis}
                disabled={!selectedFile}
                className="inline-flex min-h-[40px] items-center rounded-md border border-slate-300 bg-white px-4 py-2 text-xs font-medium text-[#0F172A] hover:bg-slate-50"
              >
                Retry Request
              </button>
            </div>
          )}

          {/* Graceful Missing Model Artifact State (Scientific Integrity Enforced) */}
          {missingModelResult && (
            <div className="rounded-lg border border-slate-200 bg-white p-6 space-y-6">
              <div className="flex items-start gap-3">
                <Info className="mt-0.5 h-5 w-5 shrink-0 text-[#0E7490]" aria-hidden="true" />
                <div className="space-y-1">
                  <h3 className="text-lg font-semibold text-[#0F172A]">
                    Validation Passed · Trained Model Artifacts Not Active
                  </h3>
                  <p className="text-sm leading-relaxed text-slate-600">
                    {missingModelResult.error.message}
                  </p>
                </div>
              </div>

              {missingModelResult.validation && (
                <div className="rounded-md border border-slate-200 bg-slate-50 p-4 space-y-3">
                  <div className="flex items-center gap-2 text-xs font-semibold text-[#0F172A]">
                    <CheckCircle2 className="h-4 w-4 text-[#0E7490]" aria-hidden="true" />
                    <span>Stage 2 Server Image Validation Verified</span>
                  </div>
                  <dl className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-3">
                    <div>
                      <dt className="text-slate-500">Verified Format</dt>
                      <dd className="font-mono font-medium text-[#0F172A]">
                        {missingModelResult.validation.format}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-slate-500">Verified Resolution</dt>
                      <dd className="font-mono font-medium text-[#0F172A] tabular-nums">
                        {missingModelResult.validation.width} ×{' '}
                        {missingModelResult.validation.height} px
                      </dd>
                    </div>
                    <div>
                      <dt className="text-slate-500">Payload Size</dt>
                      <dd className="font-mono font-medium text-[#0F172A] tabular-nums">
                        {formatBytes(missingModelResult.validation.size_bytes)}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-slate-500">SHA-256 Prefix</dt>
                      <dd className="font-mono text-[#0F172A]">
                        {missingModelResult.validation.sha256_prefix}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-slate-500">Preprocessing Target</dt>
                      <dd className="font-mono text-[#0F172A]">224×224 RGB</dd>
                    </div>
                    <div>
                      <dt className="text-slate-500">Server Image Storage</dt>
                      <dd className="font-mono text-[#0F172A]">Discarded (0 bytes stored)</dd>
                    </div>
                  </dl>
                </div>
              )}

              {missingModelResult.missing_artifacts &&
                missingModelResult.missing_artifacts.length > 0 && (
                  <div className="space-y-2">
                    <h4 className="text-xs font-semibold text-[#0F172A]">
                      Required Artifacts / Services Not Found
                    </h4>
                    <ul className="list-disc pl-5 text-xs text-slate-600 space-y-1 font-mono">
                      {missingModelResult.missing_artifacts.map((item) => (
                        <li key={item}>{item}</li>
                      ))}
                    </ul>
                  </div>
                )}

              {missingModelResult.reproduction_steps && (
                <div className="space-y-2">
                  <h4 className="text-xs font-semibold text-[#0F172A]">
                    Generate Real HAM10000 Weights & Start Local PyTorch Inference
                  </h4>
                  <pre className="overflow-x-auto rounded-md border border-slate-200 bg-slate-900 p-4 font-mono text-xs leading-relaxed text-slate-100">
                    {missingModelResult.reproduction_steps.join('\n')}
                  </pre>
                </div>
              )}

              <div className="flex flex-wrap gap-3 pt-1">
                <button
                  type="button"
                  onClick={() => onNavigate('admin')}
                  className="inline-flex min-h-[40px] items-center rounded-md border border-slate-300 bg-white px-4 py-2 text-xs font-medium text-[#0F172A] hover:bg-slate-50"
                >
                  Configure Local FastAPI URL in Admin
                </button>
                <button
                  type="button"
                  onClick={() => onNavigate('evaluation')}
                  className="inline-flex min-h-[40px] items-center rounded-md border border-slate-300 bg-white px-4 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
                >
                  Inspect Artifact Status
                </button>
              </div>
            </div>
          )}

          {/* Genuine AI Inference Results View (when real FastAPI PyTorch model responds) */}
          {successResult && (
            <div className="space-y-6">
              {/* Primary Prediction Card */}
              <div className="rounded-lg border border-slate-200 bg-white p-6 space-y-5">
                <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-200 pb-4">
                  <div className="space-y-1">
                    <p className="text-xs font-medium text-slate-500">
                      Predicted HAM10000 Lesion Category
                    </p>
                    <h3 className="text-2xl font-bold text-[#0F172A]">
                      {successResult.predicted_label}
                    </h3>
                    <div className="flex flex-wrap items-center gap-x-2 text-xs text-slate-600 font-mono">
                      <span>Class code: {successResult.predicted_class}</span>
                      <span aria-hidden="true">·</span>
                      <span>Model: {successResult.model_version}</span>
                      <span aria-hidden="true">·</span>
                      <span>Measured latency: {successResult.inference_time_ms.toFixed(1)} ms</span>
                    </div>
                  </div>
                </div>

                <p className="text-sm leading-relaxed text-slate-600">
                  {successResult.description}
                </p>

                {/* Raw vs Calibrated Confidence Metrics */}
                <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
                  <div className="rounded-md border border-slate-200 bg-slate-50 p-4">
                    <p className="text-xs text-slate-500">Raw Softmax Confidence</p>
                    <p className="mt-1 font-mono text-2xl font-semibold text-[#0F172A] tabular-nums">
                      {(successResult.raw_confidence * 100).toFixed(2)}%
                    </p>
                    <p className="mt-1 text-xs text-slate-500">Uncalibrated logit softmax</p>
                  </div>
                  <div className="rounded-md border border-[#0E7490]/40 bg-[#0E7490]/5 p-4">
                    <p className="text-xs font-medium text-[#0E7490]">Calibrated Confidence</p>
                    <p className="mt-1 font-mono text-2xl font-semibold text-[#0F172A] tabular-nums">
                      {(successResult.calibrated_confidence * 100).toFixed(2)}%
                    </p>
                    <p className="mt-1 font-mono text-xs text-slate-600 tabular-nums">
                      T = {successResult.calibration_temperature.toFixed(4)}
                    </p>
                  </div>
                  <div className="rounded-md border border-slate-200 bg-slate-50 p-4">
                    <p className="text-xs text-slate-500">Calibration Method</p>
                    <p className="mt-1 text-sm font-semibold text-[#0F172A]">
                      {successResult.calibration_method}
                    </p>
                    <p className="mt-1 text-xs text-slate-500">
                      Not an established individual clinical probability
                    </p>
                  </div>
                </div>
              </div>

              {/* Grad-CAM Visual Explanation Panel */}
              <div className="rounded-lg border border-slate-200 bg-white p-6 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h3 className="text-base font-semibold text-[#0F172A]">
                      Grad-CAM Visual Attribution (Target: {successResult.predicted_class})
                    </h3>
                    <p className="text-xs text-slate-600">
                      Indicates image regions influencing the predicted class logit; does not prove
                      medical correctness or serve as lesion segmentation.
                    </p>
                  </div>
                  <div className="inline-flex rounded-md border border-slate-200 bg-slate-50 p-0.5 text-xs">
                    <button
                      type="button"
                      onClick={() => setViewMode('side-by-side')}
                      className={`rounded-xs px-3 py-1.5 font-medium whitespace-nowrap ${
                        viewMode === 'side-by-side'
                          ? 'bg-white text-[#0F172A] shadow-xs'
                          : 'text-slate-600 hover:text-[#0F172A]'
                      }`}
                    >
                      3-Panel View
                    </button>
                    <button
                      type="button"
                      onClick={() => setViewMode('interactive')}
                      className={`rounded-xs px-3 py-1.5 font-medium whitespace-nowrap ${
                        viewMode === 'interactive'
                          ? 'bg-white text-[#0F172A] shadow-xs'
                          : 'text-slate-600 hover:text-[#0F172A]'
                      }`}
                    >
                      Live Blend
                    </button>
                  </div>
                </div>

                {viewMode === 'side-by-side' ? (
                  <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
                    <figure className="space-y-1.5">
                      <img
                        src={successResult.original_image_data_url}
                        alt="Original uploaded dermoscopic input"
                        className="aspect-square w-full rounded-md border border-slate-200 object-cover"
                      />
                      <figcaption className="text-xs text-slate-600">
                        Original Dermoscopic Input
                      </figcaption>
                    </figure>
                    <figure className="space-y-1.5">
                      <img
                        src={successResult.gradcam_heatmap_data_url}
                        alt="Grad-CAM activation heatmap for predicted class"
                        className="aspect-square w-full rounded-md border border-slate-200 object-cover"
                      />
                      <figcaption className="text-xs text-slate-600">
                        Grad-CAM Heatmap
                      </figcaption>
                    </figure>
                    <figure className="space-y-1.5">
                      <img
                        src={successResult.gradcam_overlay_data_url}
                        alt="Grad-CAM heatmap overlaid onto dermoscopic image"
                        className="aspect-square w-full rounded-md border border-slate-200 object-cover"
                      />
                      <figcaption className="text-xs text-slate-600">
                        Grad-CAM Overlay
                      </figcaption>
                    </figure>
                  </div>
                ) : (
                  <div className="space-y-3">
                    <div className="relative mx-auto aspect-square max-w-sm overflow-hidden rounded-md border border-slate-200">
                      <img
                        src={successResult.original_image_data_url}
                        alt="Original dermoscopic image"
                        className="h-full w-full object-cover"
                      />
                      <img
                        src={successResult.gradcam_heatmap_data_url}
                        alt="Grad-CAM attribution heatmap layer"
                        style={{ opacity: overlayAlpha }}
                        className="absolute inset-0 h-full w-full object-cover"
                      />
                    </div>
                    <p className="text-center font-mono text-xs text-slate-600 tabular-nums">
                      Interactive blend opacity: {Math.round(overlayAlpha * 100)}% (adjust slider on
                      the left)
                    </p>
                  </div>
                )}
              </div>

              {/* Seven-Class Probability Distribution */}
              <div className="rounded-lg border border-slate-200 bg-white p-6 space-y-4">
                <h3 className="text-base font-semibold text-[#0F172A]">
                  Seven-Class Probability Distribution (Canonical HAM10000 Order)
                </h3>
                <div className="h-72 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={successResult.probabilities.map((p) => ({
                        code: p.code,
                        label: p.label,
                        Raw: Number((p.raw_probability * 100).toFixed(2)),
                        Calibrated: Number((p.calibrated_probability * 100).toFixed(2)),
                      }))}
                      margin={{ top: 8, right: 16, left: 0, bottom: 8 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                      <XAxis dataKey="code" tick={{ fontSize: 12, fill: '#334155' }} />
                      <YAxis
                        domain={[0, 100]}
                        tickFormatter={(v) => `${v}%`}
                        tick={{ fontSize: 12, fill: '#334155' }}
                      />
                      <Tooltip formatter={(value) => `${value}%`} />
                      <Legend wrapperStyle={{ fontSize: 12 }} />
                      <Bar dataKey="Raw" fill="#94A3B8" radius={[3, 3, 0, 0]} />
                      <Bar dataKey="Calibrated" fill="#0E7490" radius={[3, 3, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>

                <div className="overflow-x-auto">
                  <table className="min-w-full divide-y divide-slate-200 text-xs">
                    <thead className="bg-slate-50 text-slate-600">
                      <tr>
                        <th className="px-3 py-2 text-left">Code</th>
                        <th className="px-3 py-2 text-left">Category</th>
                        <th className="px-3 py-2 text-right">Raw Prob.</th>
                        <th className="px-3 py-2 text-right">Calibrated Prob.</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200">
                      {successResult.probabilities.map((item) => (
                        <tr key={item.code}>
                          <td className="px-3 py-2 font-mono font-semibold text-[#0F172A]">
                            {item.code}
                          </td>
                          <td className="px-3 py-2 text-slate-700">{item.label}</td>
                          <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-600">
                            {(item.raw_probability * 100).toFixed(2)}%
                          </td>
                          <td className="px-3 py-2 text-right font-mono font-semibold tabular-nums text-[#0F172A]">
                            {(item.calibrated_probability * 100).toFixed(2)}%
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <DisclaimerBanner compact title="Post-Analysis Clinical Responsibility Notice" />
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
