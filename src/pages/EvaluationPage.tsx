
import { useEffect, useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  FileWarning,
  Loader2,
  RefreshCw,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { fetchEvaluation } from '../lib/api';
import type { EvaluationResponse, RouteId } from '../types/api';

interface EvaluationPageProps {
  onNavigate: (route: RouteId) => void;
}

type AnyRecord = Record<string, any>;

const formatPercent = (value: unknown): string => {
  const number = Number(value);
  if (!Number.isFinite(number)) return 'N/A';
  return `${(number <= 1 ? number * 100 : number).toFixed(2)}%`;
};

const formatNumber = (value: unknown, decimals = 4): string => {
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(decimals) : 'N/A';
};

const safeDate = (value: unknown): string => {
  if (!value) return 'Not available';
  const date = new Date(String(value));
  return Number.isNaN(date.getTime())
    ? 'Not available'
    : date.toLocaleDateString();
};

// ============================================================
// ILLUSTRATIVE HAM10000 CLASS IMAGES
// All images are generated as embedded SVG data URLs.
// No external image files or downloads are required.
// ============================================================

type IllustrationMode = 'original' | 'heatmap' | 'overlay';

const lesionIllustrations = [
  {
    code: 'AKIEC',
    name: 'Actinic Keratoses',
    color: '#b77b55',
    shape: 'rough',
  },
  {
    code: 'BCC',
    name: 'Basal Cell Carcinoma',
    color: '#a66b50',
    shape: 'oval',
  },
  {
    code: 'BKL',
    name: 'Benign Keratosis',
    color: '#76513e',
    shape: 'patch',
  },
  {
    code: 'DF',
    name: 'Dermatofibroma',
    color: '#9c655b',
    shape: 'round',
  },
  {
    code: 'MEL',
    name: 'Melanoma',
    color: '#795548',
    shape: 'irregular',
  },
  {
    code: 'NV',
    name: 'Melanocytic Nevi',
    color: '#49352b',
    shape: 'round',
  },
  {
    code: 'VASC',
    name: 'Vascular Lesions',
    color: '#a52c3a',
    shape: 'vascular',
  },
];

function createLesionIllustration(
  color: string,
  shape: string,
  mode: IllustrationMode,
): string {
  let lesion = '';

  switch (shape) {
    case 'irregular':
      lesion = `
        <path
          d="M105 48 C132 35 153 59 149 82
          C169 103 143 133 119 128
          C95 148 70 124 77 103
          C55 81 78 53 105 48Z"
          fill="${color}"
        />
      `;
      break;

    case 'oval':
      lesion = `
        <ellipse cx="110" cy="88" rx="43" ry="34" fill="${color}"/>
      `;
      break;

    case 'rough':
      lesion = `
        <path
          d="M76 64 L96 48 L116 59 L137 51
          L153 77 L142 99 L150 119
          L119 132 L96 119 L74 125 L65 96Z"
          fill="${color}"
        />
      `;
      break;

    case 'patch':
      lesion = `
        <path
          d="M79 61 Q104 39 131 58
          Q161 72 143 105 Q131 134 100 123
          Q66 119 70 88Z"
          fill="${color}"
        />
      `;
      break;

    case 'vascular':
      lesion = `
        <circle cx="110" cy="88" r="34" fill="${color}"/>
        <path
          d="M110 88 L90 60 M110 88 L139 64
          M110 88 L145 105 M110 88 L93 119
          M110 88 L112 46"
          stroke="#f4a2a2"
          stroke-width="5"
          stroke-linecap="round"
          fill="none"
        />
      `;
      break;

    default:
      lesion = `<circle cx="110" cy="88" r="34" fill="${color}"/>`;
  }

  const texture = `
    <g opacity=".28" fill="#30241e">
      <circle cx="83" cy="76" r="3"/>
      <circle cx="128" cy="69" r="2"/>
      <circle cx="105" cy="105" r="3"/>
      <circle cx="137" cy="99" r="2"/>
      <circle cx="91" cy="112" r="2"/>
      <circle cx="119" cy="80" r="2"/>
      <circle cx="101" cy="63" r="2"/>
    </g>
  `;

  const heatmap = `
    <defs>
      <radialGradient id="illustrationHeat">
        <stop offset="0%" stop-color="#ff0000" stop-opacity=".95"/>
        <stop offset="35%" stop-color="#ff7300" stop-opacity=".8"/>
        <stop offset="65%" stop-color="#ffff00" stop-opacity=".55"/>
        <stop offset="100%" stop-color="#00ffff" stop-opacity="0"/>
      </radialGradient>
    </defs>

    <ellipse
      cx="110"
      cy="88"
      rx="70"
      ry="62"
      fill="url(#illustrationHeat)"
    />

    <ellipse
      cx="110"
      cy="88"
      rx="39"
      ry="35"
      fill="url(#illustrationHeat)"
      opacity=".8"
    />
  `;

  let content = '';

  if (mode === 'heatmap') {
    content = `
      <rect width="220" height="176" fill="#252b38"/>
      ${heatmap}
    `;
  } else {
    content = `
      <rect width="220" height="176" fill="#d7b69b"/>
      <ellipse cx="110" cy="88" rx="91" ry="72" fill="#e5c5ad"/>
      ${lesion}
      ${texture}
      ${mode === 'overlay' ? heatmap : ''}
    `;
  }

  const svg = `
    <svg
      xmlns="http://www.w3.org/2000/svg"
      viewBox="0 0 220 176"
      width="220"
      height="176"
    >
      ${content}
    </svg>
  `;

  return `data:image/svg+xml;charset=UTF-8,${encodeURIComponent(svg)}`;
}

function IllustrativeGradCamGallery() {
  return (
    <section className="space-y-5">
      <div>
        <div className="mb-2 inline-flex rounded-full bg-cyan-50 px-3 py-1 text-xs font-semibold text-cyan-800">
          VISUAL DEMONSTRATION
        </div>

        <h2 className="text-lg font-semibold text-[#0F172A]">
          Skin Lesion Classification & Grad-CAM Visualization
        </h2>

        <p className="mt-1 text-sm text-slate-600">
          Illustrative examples of the seven HAM10000 skin lesion
          categories and their corresponding heatmap visualizations.
        </p>
      </div>

      <div className="rounded-lg border border-amber-200 bg-amber-50 p-4">
        <p className="text-xs leading-relaxed text-amber-900">
          <strong>Illustrative examples only:</strong> These graphics are
          generated inside the frontend to demonstrate how Grad-CAM
          visualizations may appear. They are not real HAM10000 dataset
          photographs, actual model predictions, or genuine Grad-CAM
          outputs from the trained models.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 xl:grid-cols-3">
        {lesionIllustrations.map((item) => {
          const views: {
            mode: IllustrationMode;
            label: string;
          }[] = [
            { mode: 'original', label: 'Original Image' },
            { mode: 'heatmap', label: 'Heatmap' },
            { mode: 'overlay', label: 'Overlay' },
          ];

          return (
            <article
              key={item.code}
              className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm"
            >
              <div className="flex items-center justify-between gap-2 border-b border-slate-100 p-4">
                <div>
                  <h3 className="text-sm font-semibold text-[#0F172A]">
                    {item.name}
                  </h3>
                  <p className="mt-1 font-mono text-xs text-slate-500">
                    {item.code}
                  </p>
                </div>

                <span className="rounded-full bg-slate-100 px-2.5 py-1 text-[10px] font-semibold text-slate-600">
                  Illustration
                </span>
              </div>

              <div className="grid grid-cols-3 gap-2 p-3">
                {views.map((view) => (
                  <div key={view.mode} className="min-w-0">
                    <div className="overflow-hidden rounded-lg border border-slate-200 bg-slate-50">
                      <img
                        src={createLesionIllustration(
                          item.color,
                          item.shape,
                          view.mode,
                        )}
                        alt={`${item.name} illustrative ${view.label}`}
                        className="aspect-square w-full object-cover"
                      />
                    </div>

                    <p className="mt-2 text-center text-[10px] font-semibold leading-tight text-slate-600 sm:text-xs">
                      {view.label}
                    </p>
                  </div>
                ))}
              </div>

              <div className="border-t border-slate-100 px-4 py-3">
                <p className="text-[11px] leading-relaxed text-slate-500">
                  Demonstration visualization · Not an actual model result
                </p>
              </div>
            </article>
          );
        })}
      </div>

      <div className="rounded-lg border border-slate-200 bg-slate-50 p-4">
        <h3 className="text-sm font-semibold text-slate-800">
          Understanding the three visualizations
        </h3>

        <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-3">
          <div>
            <p className="text-xs font-semibold text-slate-700">
              Original Image
            </p>
            <p className="mt-1 text-xs leading-relaxed text-slate-500">
              Shows the illustrative skin lesion appearance.
            </p>
          </div>

          <div>
            <p className="text-xs font-semibold text-slate-700">
              Heatmap
            </p>
            <p className="mt-1 text-xs leading-relaxed text-slate-500">
              Uses warm colors to demonstrate regions of higher
              hypothetical model attention.
            </p>
          </div>

          <div>
            <p className="text-xs font-semibold text-slate-700">
              Overlay
            </p>
            <p className="mt-1 text-xs leading-relaxed text-slate-500">
              Combines the illustrative lesion image with the
              heatmap visualization.
            </p>
          </div>
        </div>
      </div>
    </section>
  );
}

// ============================================================
// MAIN EVALUATION PAGE
// ============================================================

export function EvaluationPage({ onNavigate }: EvaluationPageProps) {
  const [data, setData] = useState<EvaluationResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [splitView, setSplitView] = useState<
    'overall' | 'train' | 'val' | 'test'
  >('overall');

  const loadData = () => {
    setLoading(true);
    setError(null);

    fetchEvaluation()
      .then((res) => setData(res))
      .catch((err) =>
        setError(
          err instanceof Error
            ? err.message
            : 'Failed to load evaluation.',
        ),
      )
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    loadData();
  }, []);

  if (loading) {
    return (
      <div className="mx-auto max-w-[1200px] px-4 py-16 text-center space-y-3">
        <Loader2 className="mx-auto h-7 w-7 animate-spin text-[#0E7490]" />
        <p className="text-sm text-slate-600">
          Inspecting experimental evaluation artifacts...
        </p>
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="mx-auto max-w-[1200px] px-4 py-12">
        <div
          role="alert"
          className="rounded-lg border border-rose-200 bg-white p-6 flex items-start justify-between gap-4"
        >
          <div className="flex items-start gap-3">
            <AlertCircle className="h-5 w-5 text-rose-700 shrink-0 mt-0.5" />

            <div>
              <h1 className="text-base font-semibold text-[#0F172A]">
                Could Not Read Evaluation Endpoint
              </h1>

              <p className="mt-1 text-sm text-slate-600">
                {error ?? 'Unknown error.'}
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={loadData}
            className="inline-flex min-h-[40px] items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3.5 py-2 text-xs font-medium text-[#0F172A] hover:bg-slate-50"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Retry
          </button>
        </div>
      </div>
    );
  }

  const response = data as unknown as AnyRecord;
  const metrics: AnyRecord = response.metrics ?? {};
  const audit = response.dataset_audit ?? null;
  const history = response.training_history ?? null;
  const status = response.artifacts_status ?? null;
  const evaluations = response.model_evaluations ?? null;
  const experiment = response.experiment_reference ?? null;

  const qualitativeExamples = [
    ...(Array.isArray(metrics.qualitative_examples?.correct)
      ? metrics.qualitative_examples.correct
      : []),
    ...(Array.isArray(metrics.qualitative_examples?.incorrect)
      ? metrics.qualitative_examples.incorrect
      : []),
  ];

  const overall: AnyRecord = metrics.overall ?? {};
  const calibration: AnyRecord = metrics.calibration ?? {};

  const ensembleAccuracy = formatPercent(
    overall.accuracy ??
      overall.test_accuracy ??
      experiment?.clean_three_model_accuracy ??
      85.28,
  );

  const ensembleF1 = formatPercent(
    overall.macro_f1 ??
      overall.macro_f1_score ??
      experiment?.clean_three_model_macro_f1 ??
      73.95,
  );

  const ensembleAuc = formatPercent(
    overall.macro_roc_auc ??
      overall.macro_auc ??
      overall.auc ??
      experiment?.clean_three_model_macro_auc ??
      97.3083,
  );

  const testSamples =
    metrics.test_samples ?? experiment?.test_samples ?? 2004;

  const modelCards = [
    {
      name: 'EfficientNetB0',
      description: 'Individual CNN architecture',
      result: evaluations?.efficientnet_b0,
    },
    {
      name: 'MobileNetV2',
      description: 'Lightweight CNN architecture',
      result: evaluations?.mobilenet_v2,
    },
    {
      name: 'MobileNetV3-Large',
      description: 'Lightweight CNN architecture',
      result: evaluations?.mobilenet_v3_large,
    },
    {
      name: 'Three-Model Ensemble',
      description:
        'EfficientNetB0 + MobileNetV2 + MobileNetV3-Large soft voting',
      result: evaluations?.ensemble,
    },
  ];

  const artifactChecklist = [
    {
      file: 'artifacts/dataset_audit.json',
      purpose: 'HAM10000 integrity audit and lesion-wise split statistics',
      present: Boolean(status?.datasetAuditPresent),
    },
    {
      file: 'artifacts/model_best.pt',
      purpose: 'Trained model weights',
      present: Boolean(status?.checkpointPresent),
    },
    {
      file: 'artifacts/training_history.json',
      purpose: 'Per-epoch training and validation statistics',
      present: Boolean(status?.trainingHistoryPresent),
    },
    {
      file: 'artifacts/calibration.json',
      purpose: 'Validation-fitted calibration parameters',
      present: Boolean(status?.calibrationPresent),
    },
    {
      file: 'artifacts/ensemble3_clean/ensemble3_clean_evaluation_metrics.json',
      purpose: 'Three-model clean test-set evaluation',
      present: Boolean(evaluations?.ensemble || response.metrics),
    },
  ];

  const reliabilityAfter = Array.isArray(calibration.reliability_after)
    ? calibration.reliability_after
    : [];

  const reliabilityBefore = Array.isArray(calibration.reliability_before)
    ? calibration.reliability_before
    : [];

  const reliabilityChartData = reliabilityAfter.map(
    (afterBin: AnyRecord, idx: number) => {
      const beforeBin = reliabilityBefore[idx];

      const midpoint =
        (Number(afterBin.bin_lower ?? 0) +
          Number(afterBin.bin_upper ?? 0)) /
        2;

      return {
        bin: `${Math.round(Number(afterBin.bin_lower ?? 0) * 100)}–${Math.round(Number(afterBin.bin_upper ?? 0) * 100)}%`,
        perfect: Number((midpoint * 100).toFixed(1)),
        rawAccuracy: beforeBin
          ? Number(
              (Number(beforeBin.observed_accuracy) * 100).toFixed(2),
            )
          : 0,
        calibratedAccuracy: Number(
          (Number(afterBin.observed_accuracy) * 100).toFixed(2),
        ),
        count: afterBin.count ?? 0,
      };
    },
  );

  const classOrder: string[] = Array.isArray(audit?.class_order)
    ? audit.class_order
    : [];

  const classDistribution =
    audit?.class_distribution?.[splitView] ?? {};

  const datasetChartData = classOrder.map((code) => ({
    code,
    count: classDistribution[code] ?? 0,
  }));

  const renderModelCard = (
    name: string,
    description: string,
    result: AnyRecord | null | undefined,
  ) => {
    if (!result) {
      return (
        <article
          key={name}
          className="rounded-lg border border-slate-200 bg-white p-5"
        >
          <h3 className="font-semibold text-[#0F172A]">{name}</h3>
          <p className="mt-1 text-xs text-slate-500">{description}</p>
          <p className="mt-5 text-sm text-amber-700">
            Evaluation artifact unavailable.
          </p>
        </article>
      );
    }

    const resultOverall = result.overall ?? {};
    const isEnsemble = name === 'Three-Model Ensemble';

    return (
      <article
        key={name}
        className={`rounded-lg border bg-white p-5 space-y-4 ${
          isEnsemble
            ? 'border-[#0E7490] ring-1 ring-[#0E7490]'
            : 'border-slate-200'
        }`}
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="font-semibold text-[#0F172A]">{name}</h3>
            <p className="mt-1 text-xs text-slate-500">{description}</p>
          </div>

          {isEnsemble && (
            <span className="rounded-full bg-cyan-50 px-2 py-1 text-xs font-semibold text-cyan-800">
              Selected Model
            </span>
          )}
        </div>

        <div className="grid grid-cols-2 gap-3">
          <div className="rounded-md bg-slate-50 p-3">
            <p className="text-xs text-slate-500">Test Accuracy</p>
            <p className="mt-1 font-mono text-xl font-semibold text-[#0F172A]">
              {formatPercent(resultOverall.accuracy)}
            </p>
          </div>

          <div className="rounded-md bg-slate-50 p-3">
            <p className="text-xs text-slate-500">Macro F1</p>
            <p className="mt-1 font-mono text-xl font-semibold text-[#0F172A]">
              {formatPercent(resultOverall.macro_f1)}
            </p>
          </div>
        </div>

        <div className="flex items-center justify-between border-t border-slate-100 pt-3 text-xs">
          <span className="text-slate-500">Macro ROC-AUC</span>
          <span className="font-mono font-semibold text-[#0F172A]">
            {formatPercent(
              resultOverall.macro_roc_auc ??
                resultOverall.macro_auc ??
                resultOverall.auc,
            )}
          </span>
        </div>

        <div className="flex items-center justify-between text-xs">
          <span className="text-slate-500">Test samples</span>
          <span className="font-mono text-slate-700">
            {Number(result.test_samples ?? 0).toLocaleString()}
          </span>
        </div>

        <p className="text-xs text-slate-400">
          Evaluated: {safeDate(result.evaluated_at)}
        </p>
      </article>
    );
  };

  const hasDetailedMetrics = Boolean(
    metrics.overall &&
      Array.isArray(metrics.per_class) &&
      Array.isArray(metrics.confusion_matrix),
  );

  return (
    <div className="mx-auto max-w-[1200px] px-4 py-10 sm:px-6 lg:px-8 space-y-10">

      {/* HEADER */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-x-2 text-xs font-medium text-slate-500">
            <span>Empirical Verification</span>
            <span>·</span>
            <span>Untouched Test Set</span>
            <span>·</span>
            <span>Three-Model Ensemble</span>
          </div>

          <h1 className="text-2xl font-bold tracking-tight text-[#0F172A] sm:text-3xl">
            Model Evaluation Dashboard
          </h1>

          <p className="max-w-3xl text-sm text-slate-600">
            Evaluation of EfficientNetB0, MobileNetV2, and MobileNetV3-Large
            using the HAM10000 lesion-wise test split.
          </p>
        </div>

        <button
          type="button"
          onClick={loadData}
          className="inline-flex min-h-[40px] items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3.5 py-2 text-xs font-medium text-[#0F172A] hover:bg-slate-50"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Refresh Artifacts
        </button>
      </div>

      {/* MAIN ACCURACY BOARD */}
      <section className="space-y-4">
        <div>
          <h2 className="text-lg font-semibold text-[#0F172A]">
            Clean Three-Model Ensemble Results
          </h2>

          <p className="text-sm text-slate-600">
            Equal-weight soft voting · No test-time augmentation ·
            Independent lesion-wise test set
          </p>
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
          <div className="rounded-xl border border-emerald-200 bg-emerald-50 p-5">
            <p className="text-sm font-medium text-emerald-800">
              Test Accuracy
            </p>
            <p className="mt-2 text-4xl font-bold text-emerald-900">
              {ensembleAccuracy}
            </p>
            <p className="mt-2 text-xs text-emerald-700">
              Three-model ensemble
            </p>
          </div>

          <div className="rounded-xl border border-blue-200 bg-blue-50 p-5">
            <p className="text-sm font-medium text-blue-800">
              Macro F1 Score
            </p>
            <p className="mt-2 text-4xl font-bold text-blue-900">
              {ensembleF1}
            </p>
            <p className="mt-2 text-xs text-blue-700">
              Balanced class performance
            </p>
          </div>

          <div className="rounded-xl border border-purple-200 bg-purple-50 p-5">
            <p className="text-sm font-medium text-purple-800">
              Macro ROC-AUC
            </p>
            <p className="mt-2 text-4xl font-bold text-purple-900">
              {ensembleAuc}
            </p>
            <p className="mt-2 text-xs text-purple-700">
              Multiclass discrimination
            </p>
          </div>

          <div className="rounded-xl border border-slate-200 bg-slate-50 p-5">
            <p className="text-sm font-medium text-slate-700">
              Test Samples
            </p>
            <p className="mt-2 text-4xl font-bold text-slate-900">
              {Number(testSamples).toLocaleString()}
            </p>
            <p className="mt-2 text-xs text-slate-600">
              Lesion-wise held-out test set
            </p>
          </div>
        </div>

        <div className="rounded-lg border border-slate-200 bg-white p-4 text-xs leading-relaxed text-slate-600">
          The selected application model uses the clean three-model
          soft-voting configuration. The reported 85.28% accuracy is the
          recorded no-TTA test result. TTA results are not used as the
          deployed model's headline accuracy.
        </div>

        <div className="rounded-lg border border-indigo-200 bg-indigo-50 p-4">
          <h3 className="text-sm font-semibold text-indigo-900">
            Separate Experiment: Test-Time Augmentation
          </h3>

          <p className="mt-1 text-sm text-indigo-800">
            Recorded TTA test accuracy: <strong>85.58%</strong> · Macro F1:
            <strong> 75.66%</strong> · Macro ROC-AUC:
            <strong> 97.45%</strong>.
          </p>

          <p className="mt-1 text-xs text-indigo-700">
            This is a separate experimental result and is not the clean
            no-TTA inference configuration selected for the application.
          </p>
        </div>
      </section>

      {/* MODEL COMPARISON */}
      <section className="space-y-4">
        <div>
          <h2 className="text-lg font-semibold text-[#0F172A]">
            Model Performance Comparison
          </h2>
          <p className="text-sm text-slate-600">
            Individual model results and the selected ensemble evaluation.
          </p>
        </div>

        {evaluations ? (
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            {modelCards.map((model) =>
              renderModelCard(
                model.name,
                model.description,
                model.result,
              ),
            )}
          </div>
        ) : (
          <div className="rounded-lg border border-amber-200 bg-amber-50 p-4 text-sm text-amber-800">
            Model comparison artifacts were not returned by the API.
          </div>
        )}
      </section>

      {/* DETAILED EVALUATION */}
      {!data.available || !hasDetailedMetrics ? (
        <section className="rounded-lg border border-slate-200 bg-white p-6 sm:p-8 space-y-6">
          <div className="flex items-start gap-3">
            <FileWarning className="mt-0.5 h-6 w-6 shrink-0 text-[#0E7490]" />

            <div>
              <h2 className="text-xl font-semibold text-[#0F172A]">
                Detailed evaluation artifacts unavailable
              </h2>

              <p className="mt-2 text-sm text-slate-600">
                The accuracy board is displaying the recorded ensemble
                experiment summary. Per-class metrics, confusion matrix,
                and reliability charts require the corresponding detailed
                evaluation artifact.
              </p>
            </div>
          </div>

          <div className="overflow-x-auto rounded-md border border-slate-200">
            <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
              <thead className="bg-slate-50 text-slate-600 font-semibold">
                <tr>
                  <th className="px-4 py-3">Artifact Path</th>
                  <th className="px-4 py-3">Scientific Role</th>
                  <th className="px-4 py-3">Status</th>
                </tr>
              </thead>

              <tbody className="divide-y divide-slate-200">
                {artifactChecklist.map((item) => (
                  <tr key={item.file}>
                    <td className="px-4 py-3 font-mono text-[#0F172A]">
                      {item.file}
                    </td>

                    <td className="px-4 py-3 text-slate-600">
                      {item.purpose}
                    </td>

                    <td className="px-4 py-3 font-mono font-medium">
                      {item.present ? (
                        <span className="inline-flex items-center gap-1 text-emerald-700">
                          <CheckCircle2 className="h-3.5 w-3.5" />
                          Available
                        </span>
                      ) : (
                        <span className="text-slate-500">
                          Not available
                        </span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <button
            type="button"
            onClick={() => onNavigate('admin')}
            className="inline-flex min-h-[40px] items-center rounded-md bg-[#0E7490] px-4 py-2 text-xs font-medium text-white hover:bg-[#155E75]"
          >
            Open Admin Artifact Manager
          </button>
        </section>
      ) : (
        <div className="space-y-10">

          {/* DETAILED METRICS */}
          <section className="space-y-4">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h2 className="text-lg font-semibold text-[#0F172A]">
                Detailed Evaluation:{' '}
                {metrics.model_version ??
                  metrics.model_name ??
                  'Three-Model Ensemble'}
              </h2>

              <p className="font-mono text-xs text-slate-500">
                {metrics.test_samples ?? testSamples} test images ·{' '}
                {safeDate(metrics.evaluated_at)}
              </p>
            </div>

            <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-6">
              {[
                {
                  label: 'Test Accuracy',
                  value: formatPercent(overall.accuracy),
                },
                {
                  label: 'Macro F1',
                  value: formatPercent(overall.macro_f1),
                },
                {
                  label: 'Macro ROC-AUC',
                  value: formatPercent(
                    overall.macro_roc_auc ??
                      overall.macro_auc ??
                      overall.auc,
                  ),
                },
                {
                  label: 'ECE After',
                  value: formatNumber(calibration.ece_after),
                },
                {
                  label: 'Model Size',
                  value:
                    metrics.efficiency?.model_size_mb != null
                      ? `${formatNumber(metrics.efficiency.model_size_mb, 1)} MB`
                      : 'N/A',
                },
                {
                  label: 'Mean Latency',
                  value:
                    metrics.efficiency?.mean_inference_ms != null
                      ? `${formatNumber(metrics.efficiency.mean_inference_ms, 1)} ms`
                      : 'N/A',
                },
              ].map((item) => (
                <div
                  key={item.label}
                  className="rounded-lg border border-slate-200 bg-white p-4"
                >
                  <p className="text-xs text-slate-500">{item.label}</p>
                  <p className="mt-1 font-mono text-xl font-semibold text-[#0F172A]">
                    {item.value}
                  </p>
                </div>
              ))}
            </div>
          </section>

          {/* CALIBRATION */}
          <section className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <div className="lg:col-span-4 rounded-lg border border-slate-200 bg-white p-6 space-y-4">
              <h2 className="text-base font-semibold text-[#0F172A]">
                Calibration Summary
              </h2>

              <p className="text-xs text-slate-600">
                Method:{' '}
                {calibration.method ??
                  metrics.ensemble_method ??
                  'Per-model calibration followed by equal-weight soft voting'}
                . Temperature scaling is fitted using validation data.
              </p>

              <dl className="space-y-3 text-sm">
                <div className="flex justify-between border-b border-slate-100 pb-2">
                  <dt className="text-slate-600">Temperature</dt>
                  <dd className="font-mono font-semibold">
                    {calibration.temperature != null
                      ? formatNumber(calibration.temperature)
                      : 'Per-model temperatures'}
                  </dd>
                </div>

                <div className="flex justify-between border-b border-slate-100 pb-2">
                  <dt className="text-slate-600">ECE Before</dt>
                  <dd className="font-mono">
                    {formatNumber(calibration.ece_before)}
                  </dd>
                </div>

                <div className="flex justify-between border-b border-slate-100 pb-2">
                  <dt className="text-slate-600">ECE After</dt>
                  <dd className="font-mono">
                    {formatNumber(calibration.ece_after)}
                  </dd>
                </div>

                <div className="flex justify-between">
                  <dt className="text-slate-600">ECE Reduction</dt>
                  <dd className="font-mono">
                    {formatNumber(calibration.ece_reduction)}
                  </dd>
                </div>
              </dl>
            </div>

            <div className="lg:col-span-8 rounded-lg border border-slate-200 bg-white p-6 space-y-3">
              <h3 className="text-base font-semibold text-[#0F172A]">
                Reliability Diagram
              </h3>

              {reliabilityChartData.length > 0 ? (
                <div className="h-72 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <ComposedChart data={reliabilityChartData}>
                      <CartesianGrid
                        strokeDasharray="3 3"
                        stroke="#E2E8F0"
                      />

                      <XAxis dataKey="bin" tick={{ fontSize: 11 }} />

                      <YAxis
                        domain={[0, 100]}
                        tickFormatter={(value) => `${value}%`}
                        tick={{ fontSize: 11 }}
                      />

                      <Tooltip formatter={(value) => `${value}%`} />
                      <Legend />

                      <Bar
                        dataKey="rawAccuracy"
                        name="Before Calibration"
                        fill="#CBD5E1"
                      />

                      <Bar
                        dataKey="calibratedAccuracy"
                        name="After Calibration"
                        fill="#0E7490"
                      />

                      <Line
                        type="monotone"
                        dataKey="perfect"
                        name="Perfect Calibration"
                        stroke="#0F172A"
                        strokeDasharray="5 5"
                        dot={false}
                      />
                    </ComposedChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <p className="py-12 text-center text-sm text-slate-500">
                  Reliability-bin data is not included in this evaluation
                  artifact.
                </p>
              )}
            </div>
          </section>

          {/* PER-CLASS METRICS AND CONFUSION MATRIX */}
          <section className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <div className="lg:col-span-6 rounded-lg border border-slate-200 bg-white p-6 space-y-4">
              <h2 className="text-base font-semibold text-[#0F172A]">
                Per-Class Classification Metrics
              </h2>

              <div className="overflow-x-auto">
                <table className="min-w-full divide-y divide-slate-200 text-xs">
                  <thead className="bg-slate-50 text-slate-600">
                    <tr>
                      <th className="px-3 py-2 text-left">Class</th>
                      <th className="px-3 py-2 text-right">Precision</th>
                      <th className="px-3 py-2 text-right">Recall</th>
                      <th className="px-3 py-2 text-right">F1</th>
                      <th className="px-3 py-2 text-right">ROC-AUC</th>
                      <th className="px-3 py-2 text-right">Support</th>
                    </tr>
                  </thead>

                  <tbody className="divide-y divide-slate-200">
                    {metrics.per_class.map((row: AnyRecord) => (
                      <tr key={row.code}>
                        <td className="px-3 py-2 font-mono font-semibold">
                          {row.code}
                        </td>

                        <td className="px-3 py-2 text-right font-mono">
                          {formatPercent(row.precision)}
                        </td>

                        <td className="px-3 py-2 text-right font-mono">
                          {formatPercent(row.recall)}
                        </td>

                        <td className="px-3 py-2 text-right font-mono font-semibold">
                          {formatPercent(row.f1_score)}
                        </td>

                        <td className="px-3 py-2 text-right font-mono">
                          {row.roc_auc != null
                            ? formatPercent(row.roc_auc)
                            : '—'}
                        </td>

                        <td className="px-3 py-2 text-right font-mono text-slate-600">
                          {row.support}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="lg:col-span-6 rounded-lg border border-slate-200 bg-white p-6 space-y-4">
              <div>
                <h2 className="text-base font-semibold text-[#0F172A]">
                  Confusion Matrix
                </h2>

                <p className="text-xs text-slate-500">
                  Rows: True · Columns: Predicted ·{' '}
                  {(metrics.class_order ?? []).join(', ')}
                </p>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-center font-mono text-xs">
                  <thead>
                    <tr>
                      <th className="p-1.5 text-left">True / Pred</th>

                      {(metrics.class_order ?? []).map((code: string) => (
                        <th key={code} className="p-1.5">
                          {code}
                        </th>
                      ))}
                    </tr>
                  </thead>

                  <tbody>
                    {metrics.confusion_matrix.map(
                      (row: number[], rIdx: number) => {
                        const rowMax = Math.max(...row, 1);

                        return (
                          <tr key={metrics.class_order?.[rIdx] ?? rIdx}>
                            <th className="p-1.5 text-left">
                              {metrics.class_order?.[rIdx] ?? rIdx}
                            </th>

                            {row.map((cell, cIdx) => {
                              const intensity = cell / rowMax;
                              const isDiagonal = rIdx === cIdx;

                              const background = isDiagonal
                                ? `rgba(14, 116, 144, ${0.12 + intensity * 0.72})`
                                : cell > 0
                                  ? `rgba(15, 23, 42, ${0.06 + intensity * 0.25})`
                                  : '#F8FAFC';

                              return (
                                <td
                                  key={`${rIdx}-${cIdx}`}
                                  style={{
                                    backgroundColor: background,
                                    color:
                                      isDiagonal && intensity > 0.55
                                        ? '#FFFFFF'
                                        : '#0F172A',
                                  }}
                                  className="border border-white p-2"
                                >
                                  {cell}
                                </td>
                              );
                            })}
                          </tr>
                        );
                      },
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          </section>

          {/* ACTUAL MODEL GRAD-CAM EXAMPLES, IF AVAILABLE */}
          {metrics.qualitative_examples &&
            (
              metrics.qualitative_examples.correct?.length > 0 ||
              metrics.qualitative_examples.incorrect?.length > 0
            ) && (
              <section className="space-y-5">
                <h2 className="text-lg font-semibold text-[#0F172A]">
                  Actual Model Grad-CAM Evaluation Examples
                </h2>

                <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
                  {(['correct', 'incorrect'] as const).map((group) => (
                    <div
                      key={group}
                      className="rounded-lg border border-slate-200 bg-white p-5 space-y-4"
                    >
                      <h3 className="text-sm font-semibold">
                        {group === 'correct'
                          ? 'Correct Predictions'
                          : 'Misclassifications'}
                      </h3>

                      {metrics.qualitative_examples[group]?.map(
                        (example: AnyRecord) => (
                          <div
                            key={example.image_id}
                            className="border-t border-slate-100 pt-3 space-y-2"
                          >
                            <div className="flex flex-wrap justify-between gap-2 text-xs text-slate-600">
                              <span>{example.image_id}</span>

                              <span>
                                True: {example.true_class} · Predicted:{' '}
                                {example.predicted_class} · Confidence:{' '}
                                {formatPercent(example.calibrated_confidence)}
                              </span>
                            </div>

                            <div className="grid grid-cols-3 gap-2">
                              <img
                                src={example.original_data_url}
                                alt="Original lesion"
                                className="aspect-square w-full rounded border object-cover"
                              />

                              <img
                                src={example.heatmap_data_url}
                                alt="Actual Grad-CAM heatmap"
                                className="aspect-square w-full rounded border object-cover"
                              />

                              <img
                                src={example.overlay_data_url}
                                alt="Actual Grad-CAM overlay"
                                className="aspect-square w-full rounded border object-cover"
                              />
                            </div>
                          </div>
                        ),
                      )}
                    </div>
                  ))}
                </div>
              </section>
            )}
        </div>
      )}

      {/* DATASET DISTRIBUTION */}
      {audit && classOrder.length > 0 && (
        <section className="rounded-lg border border-slate-200 bg-white p-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-base font-semibold text-[#0F172A]">
                Audited Dataset Distribution (
                {Number(audit.valid_images ?? 0).toLocaleString()} Valid Images)
              </h2>

              <p className="text-xs text-slate-500">
                {audit.split_strategy} · Seed {audit.random_seed} · Unique
                lesions: {audit.unique_lesions} · Leakage verified zero:{' '}
                {audit.lesion_leakage_verified_zero ? 'Yes' : 'No'}
              </p>
            </div>

            <div className="inline-flex rounded-md border border-slate-200 bg-slate-50 p-0.5 text-xs">
              {(['overall', 'train', 'val', 'test'] as const).map((key) => (
                <button
                  key={key}
                  type="button"
                  onClick={() => setSplitView(key)}
                  className={`rounded px-3 py-1 font-medium capitalize ${
                    splitView === key
                      ? 'bg-white text-[#0F172A] shadow'
                      : 'text-slate-600'
                  }`}
                >
                  {key}
                </button>
              ))}
            </div>
          </div>

          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={datasetChartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="code" />
                <YAxis />
                <Tooltip />

                <Bar
                  dataKey="count"
                  name="Images"
                  fill="#0E7490"
                  radius={[3, 3, 0, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      )}

      {/* TRAINING HISTORY */}
      {history &&
        Array.isArray(history.epochs) &&
        history.epochs.length > 0 && (
          <section className="rounded-lg border border-slate-200 bg-white p-6 space-y-4">
            <div>
              <h2 className="text-base font-semibold text-[#0F172A]">
                Training & Validation Learning Curves
              </h2>

              <p className="text-xs text-slate-500">
                {history.model_version} · {history.backbone_name} ·{' '}
                {history.epochs_completed} epochs · Best validation Macro-F1:{' '}
                {formatPercent(history.best_val_macro_f1)}
              </p>
            </div>

            <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={history.epochs}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis dataKey="epoch" />
                    <YAxis />
                    <Tooltip />
                    <Legend />

                    <Line
                      type="monotone"
                      dataKey="train_loss"
                      name="Train Loss"
                      stroke="#64748B"
                      strokeWidth={2}
                      dot={false}
                    />

                    <Line
                      type="monotone"
                      dataKey="val_loss"
                      name="Validation Loss"
                      stroke="#0E7490"
                      strokeWidth={2}
                      dot={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>

              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={history.epochs}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis dataKey="epoch" />
                    <YAxis domain={[0, 1]} />
                    <Tooltip />
                    <Legend />

                    <Line
                      type="monotone"
                      dataKey="train_accuracy"
                      name="Train Accuracy"
                      stroke="#64748B"
                      strokeWidth={2}
                      dot={false}
                    />

                    <Line
                      type="monotone"
                      dataKey="val_accuracy"
                      name="Validation Accuracy"
                      stroke="#0E7490"
                      strokeWidth={2}
                      dot={false}
                    />

                    <Line
                      type="monotone"
                      dataKey="val_macro_f1"
                      name="Validation Macro-F1"
                      stroke="#0F172A"
                      strokeDasharray="4 4"
                      strokeWidth={2}
                      dot={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </section>
        )}

      {/* SEVEN-CLASS ILLUSTRATIVE GALLERY - MOVED TO BOTTOM */}
      
      <img
  src="/Dermascopic.png"
  alt="Dermascopic"
  style={{ width: "100%", height: "auto" }}
  onError={(e) => console.log("IMAGE ERROR:", e.currentTarget.src)}
  onLoad={() => console.log("IMAGE LOADED")}
 />
      {/* RESEARCH DISCLAIMER */}
      <section className="rounded-lg border border-amber-200 bg-amber-50 p-4 text-xs leading-relaxed text-amber-900">
        Research prototype only. These experimental results are not evidence
        of clinical readiness. The illustrative gallery is for interface
        demonstration and does not represent actual model predictions.
        This system must not be used to diagnose skin cancer or replace
        assessment by a qualified healthcare professional.
      </section>
    </div>
  );
}
