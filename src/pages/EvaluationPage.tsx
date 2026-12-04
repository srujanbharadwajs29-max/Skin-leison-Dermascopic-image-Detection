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
import type {
  EvaluationMetricsArtifact,
  EvaluationResponse,
  RouteId,
} from '../types/api';

interface EvaluationPageProps {
  onNavigate: (route: RouteId) => void;
}

export function EvaluationPage({ onNavigate }: EvaluationPageProps) {
  const [data, setData] = useState<EvaluationResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [splitView, setSplitView] = useState<'overall' | 'train' | 'val' | 'test'>('overall');

  const loadData = () => {
    setLoading(true);
    setError(null);

    fetchEvaluation()
      .then((res) => setData(res))
      .catch((err) =>
        setError(err instanceof Error ? err.message : 'Failed to load evaluation.'),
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

  const metrics = data.metrics;
  const audit = data.dataset_audit;
  const history = data.training_history;
  const status = data.artifacts_status;
  const evaluations = data.model_evaluations;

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
      name: 'Ensemble',
      description: 'EfficientNetB0 + MobileNetV2 soft voting',
      result: evaluations?.ensemble,
    },
  ];

  const artifactChecklist = [
    {
      file: 'artifacts/dataset_audit.json',
      purpose: 'HAM10000 integrity audit and lesion-wise split statistics',
      present: status.datasetAuditPresent,
    },
    {
      file: 'artifacts/model_best.pt',
      purpose: 'Trained EfficientNetB0 / MobileNetV2 PyTorch weights',
      present: status.checkpointPresent,
    },
    {
      file: 'artifacts/training_history.json',
      purpose: 'Per-epoch training and validation statistics',
      present: status.trainingHistoryPresent,
    },
    {
      file: 'artifacts/calibration.json',
      purpose: 'Validation-fitted temperature scaling parameters',
      present: status.calibrationPresent,
    },
    {
      file: 'artifacts/evaluation_metrics.json',
      purpose: 'Test-set classification metrics and evaluation results',
      present: status.evaluationMetricsPresent,
    },
  ];

  const reliabilityChartData =
    metrics?.calibration.reliability_after.map((afterBin, idx) => {
      const beforeBin = metrics.calibration.reliability_before[idx];
      const midpoint = (afterBin.bin_lower + afterBin.bin_upper) / 2;

      return {
        bin: `${Math.round(afterBin.bin_lower * 100)}–${Math.round(afterBin.bin_upper * 100)}%`,
        perfect: Number((midpoint * 100).toFixed(1)),
        rawAccuracy: beforeBin
          ? Number((beforeBin.observed_accuracy * 100).toFixed(2))
          : 0,
        calibratedAccuracy: Number(
          (afterBin.observed_accuracy * 100).toFixed(2),
        ),
        count: afterBin.count,
      };
    }) ?? [];

  const datasetChartData = audit
    ? audit.class_order.map((code) => ({
        code,
        count: audit.class_distribution[splitView][code] ?? 0,
      }))
    : [];

  const formatPercent = (value: number) => `${(value * 100).toFixed(2)}%`;

  const renderModelCard = (
    name: string,
    description: string,
    result: EvaluationMetricsArtifact | NonNullable<
      NonNullable<EvaluationResponse['model_evaluations']>['ensemble']
    > | null,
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

    const isEnsemble = name === 'Ensemble';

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
              Best Overall
            </span>
          )}
        </div>

        <div className="grid grid-cols-2 gap-3">
          <div className="rounded-md bg-slate-50 p-3">
            <p className="text-xs text-slate-500">Test Accuracy</p>
            <p className="mt-1 font-mono text-xl font-semibold text-[#0F172A]">
              {formatPercent(result.overall.accuracy)}
            </p>
          </div>
          <div className="rounded-md bg-slate-50 p-3">
            <p className="text-xs text-slate-500">Macro F1</p>
            <p className="mt-1 font-mono text-xl font-semibold text-[#0F172A]">
              {formatPercent(result.overall.macro_f1)}
            </p>
          </div>
        </div>

        <div className="flex items-center justify-between border-t border-slate-100 pt-3 text-xs">
          <span className="text-slate-500">Macro ROC-AUC</span>
          <span className="font-mono font-semibold text-[#0F172A]">
            {result.overall.macro_roc_auc !== null
              ? result.overall.macro_roc_auc.toFixed(4)
              : 'N/A'}
          </span>
        </div>

        <div className="flex items-center justify-between text-xs">
          <span className="text-slate-500">Test samples</span>
          <span className="font-mono text-slate-700">
            {result.test_samples.toLocaleString()}
          </span>
        </div>

        <p className="text-xs text-slate-400">
          Evaluated: {new Date(result.evaluated_at).toLocaleDateString()}
        </p>
      </article>
    );
  };

  return (
    <div className="mx-auto max-w-[1200px] px-4 py-10 sm:px-6 lg:px-8 space-y-10">
      {/* Header */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-x-2 text-xs font-medium text-slate-500">
            <span>Empirical Verification</span>
            <span>·</span>
            <span>Untouched Test Set Only</span>
            <span>·</span>
            <span>Artifact-Driven Rendering</span>
          </div>
          <h1 className="text-2xl font-bold tracking-tight text-[#0F172A] sm:text-3xl">
            Model Evaluation Dashboard
          </h1>
          <p className="max-w-3xl text-sm text-slate-600">
            Compare EfficientNetB0, MobileNetV2, and their soft-voting ensemble
            using verified experiment artifacts from the HAM10000 test set.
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

      {/* Three-model comparison */}
      <section className="space-y-4">
        <div>
          <h2 className="text-lg font-semibold text-[#0F172A]">
            Three-Model Performance Comparison
          </h2>
          <p className="text-sm text-slate-600">
            All results are from the same untouched test split.
          </p>
        </div>

        {evaluations ? (
          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            {modelCards.map((model) =>
              renderModelCard(
                model.name,
                model.description,
                model.result ?? null,
              ),
            )}
          </div>
        ) : (
          <div className="rounded-lg border border-amber-200 bg-amber-50 p-4 text-sm text-amber-800">
            The model comparison artifacts have not been returned by the API.
            Check the /api/evaluation response.
          </div>
        )}
      </section>

      {/* Empty state */}
      {!data.available || !metrics ? (
        <section className="rounded-lg border border-slate-200 bg-white p-6 sm:p-8 space-y-6">
          <div className="flex items-start gap-3">
            <FileWarning className="mt-0.5 h-6 w-6 shrink-0 text-[#0E7490]" />
            <div>
              <h2 className="text-xl font-semibold text-[#0F172A]">
                Detailed evaluation results are unavailable.
              </h2>
              <p className="mt-2 text-sm text-slate-600">
                The primary detailed evaluation artifact is missing. No
                synthetic charts or confusion matrices will be substituted.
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
                          Verified
                        </span>
                      ) : (
                        <span className="text-slate-500">Not generated</span>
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
          {/* Primary detailed evaluation */}
          <section className="space-y-4">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h2 className="text-lg font-semibold text-[#0F172A]">
                Detailed Evaluation: {metrics.model_version}
              </h2>
              <p className="font-mono text-xs text-slate-500">
                {metrics.test_samples} test images ·{' '}
                {new Date(metrics.evaluated_at).toLocaleDateString()}
              </p>
            </div>

            <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-6">
              {[
                {
                  label: 'Test Accuracy',
                  value: formatPercent(metrics.overall.accuracy),
                },
                {
                  label: 'Macro F1',
                  value: formatPercent(metrics.overall.macro_f1),
                },
                {
                  label: 'Macro ROC-AUC',
                  value:
                    metrics.overall.macro_roc_auc?.toFixed(4) ?? 'N/A',
                },
                {
                  label: 'ECE After',
                  value: metrics.calibration.ece_after.toFixed(4),
                },
                {
                  label: 'Model Size',
                  value: `${metrics.efficiency.model_size_mb.toFixed(1)} MB`,
                },
                {
                  label: 'Mean Latency',
                  value: `${metrics.efficiency.mean_inference_ms.toFixed(1)} ms`,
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

          {/* Calibration */}
          <section className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <div className="lg:col-span-4 rounded-lg border border-slate-200 bg-white p-6 space-y-4">
              <h2 className="text-base font-semibold text-[#0F172A]">
                Calibration Summary
              </h2>
              <p className="text-xs text-slate-600">
                Method: {metrics.calibration.method}. Temperature was fitted on
                the validation split.
              </p>

              <dl className="space-y-3 text-sm">
                <div className="flex justify-between border-b border-slate-100 pb-2">
                  <dt className="text-slate-600">Temperature</dt>
                  <dd className="font-mono font-semibold">
                    {metrics.calibration.temperature.toFixed(4)}
                  </dd>
                </div>
                <div className="flex justify-between border-b border-slate-100 pb-2">
                  <dt className="text-slate-600">ECE Before</dt>
                  <dd className="font-mono">
                    {metrics.calibration.ece_before.toFixed(4)}
                  </dd>
                </div>
                <div className="flex justify-between border-b border-slate-100 pb-2">
                  <dt className="text-slate-600">ECE After</dt>
                  <dd className="font-mono">
                    {metrics.calibration.ece_after.toFixed(4)}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-600">ECE Reduction</dt>
                  <dd className="font-mono">
                    {metrics.calibration.ece_reduction.toFixed(4)}
                  </dd>
                </div>
              </dl>
            </div>

            <div className="lg:col-span-8 rounded-lg border border-slate-200 bg-white p-6 space-y-3">
              <h3 className="text-base font-semibold text-[#0F172A]">
                Reliability Diagram
              </h3>
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <ComposedChart data={reliabilityChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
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
            </div>
          </section>

          {/* Per-class metrics and confusion matrix */}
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
                    {metrics.per_class.map((row) => (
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
                          {row.roc_auc !== null
                            ? row.roc_auc.toFixed(3)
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
                  {metrics.class_order.join(', ')}
                </p>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-center font-mono text-xs">
                  <thead>
                    <tr>
                      <th className="p-1.5 text-left">True / Pred</th>
                      {metrics.class_order.map((code) => (
                        <th key={code} className="p-1.5">
                          {code}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {metrics.confusion_matrix.map((row, rIdx) => {
                      const rowMax = Math.max(...row, 1);

                      return (
                        <tr key={metrics.class_order[rIdx]}>
                          <th className="p-1.5 text-left">
                            {metrics.class_order[rIdx]}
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
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          </section>

          {/* Grad-CAM examples */}
          {metrics.qualitative_examples &&
            (metrics.qualitative_examples.correct.length > 0 ||
              metrics.qualitative_examples.incorrect.length > 0) && (
              <section className="space-y-5">
                <h2 className="text-lg font-semibold text-[#0F172A]">
                  Qualitative Grad-CAM Evaluation Examples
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

                      {metrics.qualitative_examples?.[group].map((example) => (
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
                              alt="Grad-CAM heatmap"
                              className="aspect-square w-full rounded border object-cover"
                            />
                            <img
                              src={example.overlay_data_url}
                              alt="Grad-CAM overlay"
                              className="aspect-square w-full rounded border object-cover"
                            />
                          </div>
                        </div>
                      ))}
                    </div>
                  ))}
                </div>
              </section>
            )}

          {/* Segmentation status */}
          <section className="rounded-lg border border-slate-200 bg-white p-5 text-xs text-slate-600">
            <strong className="text-[#0F172A]">
              Optional Segmentation Status:{' '}
            </strong>
            {metrics.segmentation.implemented
              ? `Implemented · Dice: ${metrics.segmentation.dice_score?.toFixed(4)} · IoU: ${metrics.segmentation.iou_score?.toFixed(4)}`
              : metrics.segmentation.reason}
          </section>
        </div>
      )}

      {/* Dataset distribution */}
      {audit && (
        <section className="rounded-lg border border-slate-200 bg-white p-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-base font-semibold text-[#0F172A]">
                Audited Dataset Distribution ({audit.valid_images} Valid Images)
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

      {/* Training history */}
      {history && history.epochs.length > 0 && (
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

      <section className="rounded-lg border border-amber-200 bg-amber-50 p-4 text-xs leading-relaxed text-amber-900">
        Research prototype only. These experimental results are not evidence of
        clinical readiness. This system must not be used to diagnose skin
        cancer or replace assessment by a qualified healthcare professional.
      </section>
    </div>
  );
}