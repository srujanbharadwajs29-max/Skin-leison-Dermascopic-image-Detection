import { useEffect, useState } from 'react';
import { ArrowRight, BookOpen, CheckCircle2, Layers, Microscope, Scale } from 'lucide-react';
import { DisclaimerBanner } from '../components/DisclaimerBanner';
import { fetchModelInfo } from '../lib/api';
import type { ModelInfoResponse, RouteId } from '../types/api';

interface HomePageProps {
  onNavigate: (route: RouteId) => void;
}

const HERO_IMAGE_PATH = '/src/assets/images/dermatoscope_optics_hero_1796460634710.jpg';

const WORKFLOW_STAGES = [
  {
    step: '01',
    name: 'Dermoscopic Image Input',
    summary: 'Accepts polarized or non-polarized dermoscopic lesion imagery (JPEG, PNG, WEBP).',
  },
  {
    step: '02',
    name: 'Image Validation',
    summary: 'Verifies true file magic bytes, safe resolution bounds, file size, and deduplication hash.',
  },
  {
    step: '03',
    name: 'Deterministic Preprocessing',
    summary: 'Resizes to 224×224 RGB and applies identical ImageNet normalization as training.',
  },
  {
    step: '04',
    name: 'Optional Segmentation',
    summary: 'Reserved for U-Net when annotated lesion masks exist; never fabricated from Grad-CAM.',
  },
  {
    step: '05',
    name: 'Deep Learning Classification',
    summary: 'Lightweight pretrained EfficientNetB0 or MobileNetV2 outputs seven canonical class logits.',
  },
  {
    step: '06',
    name: 'Confidence Calibration',
    summary: 'Applies validation-fitted Temperature Scaling (T) to align predicted probabilities.',
  },
  {
    step: '07',
    name: 'Grad-CAM Explainability',
    summary: 'Computes target-class gradients on the final convolutional block for visual attribution.',
  },
  {
    step: '08',
    name: 'Result Visualization',
    summary: 'Presents raw vs calibrated confidence, full 7-class distribution, and adjustable overlays.',
  },
  {
    step: '09',
    name: 'Scientific Evaluation',
    summary: 'Audits untouched test-set accuracy, per-class F1, ROC-AUC, ECE, and measured latency.',
  },
];

const CAPABILITIES = [
  {
    title: 'Lightweight CNN Classification',
    body: 'Transfer learning with EfficientNetB0 and MobileNetV2 across all seven canonical HAM10000 categories with class-imbalance handling.',
    icon: Layers,
  },
  {
    title: 'Post-Hoc Confidence Calibration',
    body: 'Validation-only Temperature Scaling separates raw softmax scores from calibrated probabilities to reduce neural overconfidence.',
    icon: Scale,
  },
  {
    title: 'Genuine Grad-CAM Attribution',
    body: 'Backpropagates actual predicted-class logits through the final convolutional feature map to render original, heatmap, and blended views.',
    icon: Microscope,
  },
  {
    title: 'Reproducible Scientific Evaluation',
    body: 'Lesion-wise leak-free HAM10000 splits, untouched test-set reliability diagrams, confusion matrices, and artifact-verified metrics.',
    icon: CheckCircle2,
  },
];

export function HomePage({ onNavigate }: HomePageProps) {
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null);
  const [heroImgFailed, setHeroImgFailed] = useState(false);

  useEffect(() => {
    let active = true;
    fetchModelInfo()
      .then((info) => {
        if (active) setModelInfo(info);
      })
      .catch(() => {
        // Non-blocking on homepage; fallback metadata still renders cleanly
      });
    return () => {
      active = false;
    };
  }, []);

  const classes = modelInfo?.classes ?? [
    {
      code: 'nv',
      label: 'Melanocytic nevi',
      clinicalGroup: 'Benign melanocytic',
      description: 'Common benign neoplasms of melanocytes across dermoscopic variants.',
    },
    {
      code: 'mel',
      label: 'Melanoma',
      clinicalGroup: 'Malignant melanocytic',
      description: 'Malignant neoplasm derived from melanocytes requiring clinical assessment.',
    },
    {
      code: 'bkl',
      label: 'Benign keratosis-like lesions',
      clinicalGroup: 'Benign keratinocytic',
      description: 'Seborrheic keratoses, solar lentigines, and lichen-planus-like keratoses.',
    },
    {
      code: 'bcc',
      label: 'Basal cell carcinoma',
      clinicalGroup: 'Malignant epithelial',
      description: 'Common epithelial skin malignancy requiring clinical diagnosis and care.',
    },
    {
      code: 'akiec',
      label: 'Actinic keratoses / intraepithelial carcinoma',
      clinicalGroup: 'Pre-malignant / in-situ',
      description: 'Non-invasive squamous cell carcinoma variants (AK and Bowen disease).',
    },
    {
      code: 'vasc',
      label: 'Vascular lesions',
      clinicalGroup: 'Vascular',
      description: 'Cherry angiomas, angiokeratomas, pyogenic granulomas, and hemorrhage.',
    },
    {
      code: 'df',
      label: 'Dermatofibroma',
      clinicalGroup: 'Benign fibrous',
      description: 'Benign fibrous proliferation or reactive lesion.',
    },
  ];

  return (
    <div className="mx-auto max-w-[1200px] px-4 py-10 sm:px-6 lg:px-8 lg:py-14 space-y-16">
      {/* Hero Split */}
      <section aria-labelledby="hero-heading" className="grid grid-cols-1 gap-10 lg:grid-cols-12 lg:items-stretch">
        <div className="lg:col-span-7 flex flex-col justify-center space-y-6">
          <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-xs font-medium text-slate-600">
            <span>Academic Research Prototype</span>
            <span aria-hidden="true">·</span>
            <span>Maharaja Institute of Technology Mysore</span>
            <span aria-hidden="true">·</span>
            <span>Team 27 (2026–2027)</span>
          </div>

          <h1
            id="hero-heading"
            className="text-3xl font-bold tracking-tight text-[#0F172A] sm:text-4xl lg:text-[2.75rem] lg:leading-[1.15]"
          >
            Calibrated AI Skin Lesion Diagnosis System
          </h1>

          <p className="max-w-2xl text-base leading-relaxed text-slate-600 sm:text-lg">
            Explore confidence-aware skin lesion classification through explainable artificial
            intelligence.
          </p>

          <p className="max-w-2xl text-sm leading-relaxed text-slate-600">
            Designed by 5th Semester Computer Science and Engineering (Artificial Intelligence)
            students under the guidance of Prof. Saritha D, this screening-support prototype pairs
            lightweight transfer-learning CNNs on HAM10000 with post-hoc Temperature Scaling and
            genuine Grad-CAM visual attribution.
          </p>

          <div className="flex flex-wrap items-center gap-3 pt-1">
            <button
              type="button"
              onClick={() => onNavigate('analyze')}
              className="inline-flex min-h-[44px] items-center gap-2 rounded-md bg-[#0E7490] px-5 py-2.5 text-sm font-medium text-white transition-colors hover:bg-[#155E75] whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0E7490] focus-visible:ring-offset-2"
            >
              <span>Analyze Dermoscopic Image</span>
              <ArrowRight className="h-4 w-4" aria-hidden="true" />
            </button>

            <button
              type="button"
              onClick={() => onNavigate('how-it-works')}
              className="inline-flex min-h-[44px] items-center gap-2 rounded-md border border-slate-300 bg-white px-5 py-2.5 text-sm font-medium text-[#0F172A] transition-colors hover:bg-slate-50 whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0E7490] focus-visible:ring-offset-2"
            >
              <BookOpen className="h-4 w-4 text-slate-600" aria-hidden="true" />
              <span>Explore How It Works</span>
            </button>
          </div>
        </div>

        <div className="lg:col-span-5 flex flex-col">
          <div className="relative h-full min-h-[280px] overflow-hidden rounded-lg border border-slate-200 bg-white">
            {!heroImgFailed ? (
              <img
                src={HERO_IMAGE_PATH}
                alt="Precision polarized medical dermatoscope optical lens on a clean laboratory surface"
                referrerPolicy="no-referrer"
                onError={() => setHeroImgFailed(true)}
                className="h-full w-full object-cover"
              />
            ) : (
              <div className="flex h-full min-h-[280px] flex-col items-center justify-center bg-slate-100 p-8 text-center">
                <Microscope className="h-10 w-10 text-[#0E7490]" aria-hidden="true" />
                <p className="mt-3 text-sm font-semibold text-slate-900">
                  Optical Dermoscopy Pipeline
                </p>
                <p className="mt-1 text-xs text-slate-600">
                  HAM10000 7-Class Classification · Temperature Scaling · Grad-CAM
                </p>
              </div>
            )}
          </div>
          <p className="mt-2 text-xs text-slate-500">
            Pipeline target: polarized and non-polarized dermoscopic imagery (224×224 RGB normalized
            input).
          </p>
        </div>
      </section>

      {/* Pre-analysis medical safety disclaimer */}
      <DisclaimerBanner />

      {/* Four Major Capability Cards */}
      <section aria-labelledby="capabilities-heading" className="space-y-6">
        <div className="max-w-2xl space-y-2">
          <h2
            id="capabilities-heading"
            className="text-2xl font-bold tracking-tight text-[#0F172A]"
          >
            Core Research Capabilities
          </h2>
          <p className="text-sm leading-relaxed text-slate-600">
            Every system module directly operationalizes the three formal objectives approved in the
            Milestone 1B synopsis without synthetic outputs or hidden approximations.
          </p>
        </div>

        <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-4">
          {CAPABILITIES.map((cap) => {
            const Icon = cap.icon;
            return (
              <article
                key={cap.title}
                className="rounded-lg border border-slate-200 bg-white p-6 space-y-3"
              >
                <Icon className="h-5 w-5 text-[#0E7490]" aria-hidden="true" />
                <h3 className="text-base font-semibold text-[#0F172A]">{cap.title}</h3>
                <p className="text-sm leading-relaxed text-slate-600">{cap.body}</p>
              </article>
            );
          })}
        </div>
      </section>

      {/* Approved 9-Stage Scientific Workflow */}
      <section aria-labelledby="workflow-heading" className="space-y-6">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
          <div className="max-w-2xl space-y-2">
            <h2
              id="workflow-heading"
              className="text-2xl font-bold tracking-tight text-[#0F172A]"
            >
              End-to-End Scientific Workflow
            </h2>
            <p className="text-sm leading-relaxed text-slate-600">
              Each stage maps directly to modular Python ML (`ml/`), FastAPI (`backend/`), Express
              API (`server.ts`), and preserved Streamlit (`streamlit_app/`) components.
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('how-it-works')}
            className="text-sm font-medium text-[#0E7490] hover:text-[#155E75] underline-offset-4 hover:underline whitespace-nowrap shrink-0 self-start sm:self-auto"
          >
            Read technical stage specifications →
          </button>
        </div>

        <ol className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {WORKFLOW_STAGES.map((stage) => (
            <li
              key={stage.step}
              className="rounded-lg border border-slate-200 bg-white p-5 space-y-2"
            >
              <div className="flex items-baseline gap-2.5">
                <span className="font-mono text-xs font-semibold text-[#0E7490] tabular-nums">
                  {stage.step}
                </span>
                <h3 className="text-sm font-semibold text-[#0F172A]">{stage.name}</h3>
              </div>
              <p className="text-xs leading-relaxed text-slate-600">{stage.summary}</p>
            </li>
          ))}
        </ol>
      </section>

      {/* Dataset Information & Model Methodology Split */}
      <section
        aria-labelledby="dataset-heading"
        className="grid grid-cols-1 gap-8 lg:grid-cols-12"
      >
        <div className="lg:col-span-7 space-y-4">
          <div className="space-y-1">
            <h2 id="dataset-heading" className="text-2xl font-bold tracking-tight text-[#0F172A]">
              HAM10000 Canonical Seven-Class Taxonomy
            </h2>
            <p className="text-sm text-slate-600">
              Consistent class ordering is enforced across lesion-wise splitting, training,
              calibration, inference, confusion matrices, and API schemas.
            </p>
          </div>

          <div className="overflow-x-auto rounded-lg border border-slate-200 bg-white">
            <table className="min-w-full divide-y divide-slate-200 text-left text-sm">
              <thead className="bg-slate-50 text-xs font-semibold text-slate-600">
                <tr>
                  <th scope="col" className="px-4 py-3">
                    Idx
                  </th>
                  <th scope="col" className="px-4 py-3">
                    Code
                  </th>
                  <th scope="col" className="px-4 py-3">
                    Lesion Category
                  </th>
                  <th scope="col" className="px-4 py-3">
                    Group
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 text-slate-700">
                {classes.map((cls, idx) => (
                  <tr key={cls.code} className="hover:bg-slate-50/70">
                    <td className="px-4 py-3 font-mono text-xs text-slate-500 tabular-nums">
                      {idx}
                    </td>
                    <td className="px-4 py-3 font-mono text-xs font-semibold text-[#0F172A]">
                      {cls.code}
                    </td>
                    <td className="px-4 py-3 font-medium text-[#0F172A]">{cls.label}</td>
                    <td className="px-4 py-3 text-xs text-slate-600">{cls.clinicalGroup}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="lg:col-span-5 space-y-5">
          <div className="rounded-lg border border-slate-200 bg-white p-6 space-y-4">
            <h3 className="text-lg font-semibold text-[#0F172A]">
              Model & Calibration Methodology
            </h3>
            <dl className="space-y-3 text-sm">
              <div className="border-b border-slate-100 pb-3">
                <dt className="text-xs font-medium text-slate-500">Approved CNN Backbones</dt>
                <dd className="mt-0.5 font-medium text-[#0F172A]">
                  EfficientNetB0 · MobileNetV2 (PyTorch transfer learning)
                </dd>
              </div>
              <div className="border-b border-slate-100 pb-3">
                <dt className="text-xs font-medium text-slate-500">Data Leakage Prevention</dt>
                <dd className="mt-0.5 text-slate-700">
                  Lesion-wise StratifiedGroupKFold split grouped strictly on{' '}
                  <code className="font-mono text-xs">lesion_id</code> (seed 42).
                </dd>
              </div>
              <div className="border-b border-slate-100 pb-3">
                <dt className="text-xs font-medium text-slate-500">Confidence Calibration</dt>
                <dd className="mt-0.5 text-slate-700">
                  Independent Temperature Scaling optimized via L-BFGS on validation logits only,
                  then frozen for untouched test-set ECE evaluation.
                </dd>
              </div>
              <div className="border-b border-slate-100 pb-3">
                <dt className="text-xs font-medium text-slate-500">Optional Segmentation</dt>
                <dd className="mt-0.5 text-slate-700">
                  Not fabricated when annotated masks are absent; reserved for U-Net extension.
                </dd>
              </div>
              <div>
                <dt className="text-xs font-medium text-slate-500">Current Runtime Readiness</dt>
                <dd className="mt-0.5 font-mono text-xs text-slate-700 tabular-nums">
                  {modelInfo
                    ? modelInfo.model_ready
                      ? 'Trained weights & calibration active'
                      : 'Awaiting trained artifacts (model_best.pt & calibration.json)'
                    : 'Inspecting artifact directory...'}
                </dd>
              </div>
            </dl>

            <div className="pt-2 flex flex-wrap gap-3">
              <button
                type="button"
                onClick={() => onNavigate('evaluation')}
                className="text-sm font-medium text-[#0E7490] hover:text-[#155E75] underline-offset-4 hover:underline"
              >
                Open Evaluation Dashboard →
              </button>
              <button
                type="button"
                onClick={() => onNavigate('research')}
                className="text-sm font-medium text-slate-700 hover:text-[#0F172A] underline-offset-4 hover:underline"
              >
                Read Research Synopsis →
              </button>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
