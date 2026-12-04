import { useState } from 'react';
import { ChevronDown, ChevronUp } from 'lucide-react';
import { DisclaimerBanner } from '../components/DisclaimerBanner';
import type { RouteId } from '../types/api';

interface HowItWorksPageProps {
  onNavigate: (route: RouteId) => void;
}

interface PipelineStage {
  id: number;
  title: string;
  subtitle: string;
  overview: string;
  technicalDetails: string[];
  implementationModule: string;
  caveat: string;
}

const PIPELINE_STAGES: PipelineStage[] = [
  {
    id: 1,
    title: '01. Dermoscopic Image Input',
    subtitle: 'Polarized and non-polarized dermoscopy acquisition',
    overview:
      'Users supply a single skin lesion dermoscopic photograph in JPEG, PNG, or WEBP format through the web workspace or preserved Streamlit prototype.',
    technicalDetails: [
      'Designed specifically for dermoscopic magnification matching the HAM10000 imaging domain.',
      'Uploaded bytes are read into volatile memory only and never persisted to server storage.',
      'Duplicate rapid submissions are detected via SHA-256 content hashing within a configurable window.',
    ],
    implementationModule: 'src/pages/AnalyzePage.tsx · server.ts (multer memoryStorage)',
    caveat:
      'Ordinary smartphone photos differ in lighting, scale, and specular glare and should not be treated as equivalent to dermoscopy.',
  },
  {
    id: 2,
    title: '02. Image Validation',
    subtitle: 'Binary signature verification and resolution safety bounds',
    overview:
      'Before any tensor preprocessing occurs, the backend validates binary magic bytes, payload size, and decoded pixel dimensions.',
    technicalDetails: [
      'Inspects raw JPEG (FF D8 FF), PNG (89 50 4E 47), and WEBP (RIFF/WEBP) signatures rather than trusting filenames.',
      'Enforces configurable upload size ceiling (default 10 MB) and resolution bounds (64×64 to 6000×6000 px).',
      'Safely handles EXIF orientation and rejects truncated or corrupted headers with structured HTTP 400 errors.',
    ],
    implementationModule: 'server/imageValidator.ts · ml/preprocessing.py',
    caveat:
      'Format validation confirms structural image integrity; it cannot automatically guarantee clinical dermoscopic quality or absence of hair/ruler artifacts.',
  },
  {
    id: 3,
    title: '03. Deterministic Preprocessing',
    subtitle: 'Identical inference normalization across training, FastAPI, and Streamlit',
    overview:
      'Validated RGB images are resized to 224×224 pixels and standardized using ImageNet channel statistics.',
    technicalDetails: [
      'Shared single-source preprocessing function imported identically by training, evaluation, FastAPI, and Streamlit.',
      'Training-only augmentations (random flips, ±20° rotation, subtle color jitter) are strictly excluded from validation, testing, and live inference.',
      'RGB channel normalization: mean = (0.485, 0.456, 0.406), std = (0.229, 0.224, 0.225).',
    ],
    implementationModule: 'ml/preprocessing.py',
    caveat:
      'Centering and color standardization preserve relative lesion structure, but extreme cropping or heavy vignette borders may still influence feature maps.',
  },
  {
    id: 4,
    title: '04. Optional Lesion Segmentation',
    subtitle: 'Reserved U-Net component contingent on annotated masks',
    overview:
      'Lesion boundary segmentation via U-Net is documented as an optional modular stage that activates only when compatible pixel-level lesion masks exist.',
    technicalDetails: [
      'Evaluated with Dice similarity coefficient and Intersection over Union (IoU) when ground-truth masks are available.',
      'In the standard HAM10000 classification distribution without bundled masks, this stage remains explicitly disabled.',
      'The system never synthesizes fake lesion contours and never labels Grad-CAM maps as segmentation masks.',
    ],
    implementationModule: 'Documented optional extension (segmentation_enabled = false)',
    caveat:
      'Omission of pixel-level segmentation is reported transparently across API responses and evaluation artifacts.',
  },
  {
    id: 5,
    title: '05. Lightweight CNN Classification',
    subtitle: 'Transfer learning on canonical HAM10000 7-class taxonomy',
    overview:
      'A compact pretrained convolutional neural network (EfficientNetB0 or MobileNetV2) extracts spatial dermatological features and produces seven raw class logits.',
    technicalDetails: [
      'Canonical class index order strictly fixed across every module: [nv, mel, bkl, bcc, akiec, vasc, df].',
      'Addresses severe HAM10000 class imbalance (~67% nv) using inverse-frequency class-weighted cross-entropy or focal loss chosen via validation macro-F1.',
      'Trained on lesion-wise StratifiedGroupKFold splits so multiple images of the same lesion never leak across train/val/test.',
    ],
    implementationModule: 'ml/model.py · ml/train.py · ml/dataset_audit.py',
    caveat:
      'Compact transfer-learning models balance student-laptop efficiency and reproducibility, but remain constrained by HAM10000 skin-tone and demographic representation.',
  },
  {
    id: 6,
    title: '06. Post-Hoc Confidence Calibration',
    subtitle: 'Validation-only Temperature Scaling to curb overconfidence',
    overview:
      'Modern neural networks frequently output overconfident softmax probabilities. Post-hoc Temperature Scaling divides raw logits by a learned scalar T > 0 before softmax.',
    technicalDetails: [
      'Calibrated probability vector: p_cal = softmax(z / T), preserving top-1 class accuracy while aligning confidence with empirical accuracy.',
      'Scalar temperature T is optimized via L-BFGS minimizing Negative Log-Likelihood (NLL) exclusively on the validation split, then frozen in artifacts/calibration.json.',
      'Both raw confidence and calibrated confidence are presented side by side alongside the calibration method and model version.',
    ],
    implementationModule: 'ml/calibrate.py · artifacts/calibration.json',
    caveat:
      'Calibrated confidence is a statistical aggregate measured on a held-out dataset and is not an established individual clinical probability.',
  },
  {
    id: 7,
    title: '07. Genuine Grad-CAM Explainability',
    subtitle: 'Gradient-weighted Class Activation Mapping on the final conv block',
    overview:
      'Grad-CAM computes gradients of the predicted class score with respect to activations in the trained CNN’s final convolutional block, visualizing regions that drove the prediction.',
    technicalDetails: [
      'Channel weights alpha_k = global average pooling of d(y_c) / d(A_k); heatmap = ReLU(sum_k alpha_k * A_k).',
      'Upsampled bilinearly to match input dimensions, mapped to a JET colormap, and blended with user-adjustable overlay opacity (10%–90%).',
      'Generated strictly from real model hooks; never approximated or fabricated when weights are absent.',
    ],
    implementationModule: 'ml/gradcam.py · ml/inference.py',
    caveat:
      'Grad-CAM highlights regions influencing model logits—including potential artifacts such as rulers or gel bubbles—and does not prove medical correctness.',
  },
  {
    id: 8,
    title: '08. Scientific Model Evaluation',
    subtitle: 'Untouched test-set benchmarking and reliability auditing',
    overview:
      'Final performance is measured once on the untouched test split covering discrimination, calibration quality, computational efficiency, and qualitative error inspection.',
    technicalDetails: [
      'Classification: Accuracy, per-class Precision/Recall/F1, 7×7 Confusion Matrix, and One-vs-Rest ROC-AUC.',
      'Calibration: 10-bin Reliability Diagram and Expected Calibration Error (ECE) comparing raw vs temperature-scaled outputs.',
      'Efficiency & Error Analysis: Model checkpoint size (MB), measured inference latency (ms), and representative correct/incorrect Grad-CAM samples.',
    ],
    implementationModule: 'ml/evaluate.py · src/pages/EvaluationPage.tsx',
    caveat:
      'The test split is never used for hyperparameter tuning or temperature fitting; dashboard metrics remain unavailable until real evaluation artifacts are generated.',
  },
];

export function HowItWorksPage({ onNavigate }: HowItWorksPageProps) {
  const [expandedIds, setExpandedIds] = useState<number[]>([1, 5, 6, 7]);

  const toggleStage = (id: number) => {
    setExpandedIds((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id]
    );
  };

  const expandAll = () => setExpandedIds(PIPELINE_STAGES.map((s) => s.id));
  const collapseAll = () => setExpandedIds([]);

  return (
    <div className="mx-auto max-w-[1200px] px-4 py-10 sm:px-6 lg:px-8 space-y-10">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="max-w-3xl space-y-2">
          <div className="flex flex-wrap items-center gap-x-2 text-xs font-medium text-slate-500">
            <span>Technical Architecture</span>
            <span aria-hidden="true">·</span>
            <span>Eight Pipeline Stages</span>
            <span aria-hidden="true">·</span>
            <span>Shared Python & Web Modules</span>
          </div>
          <h1 className="text-2xl font-bold tracking-tight text-[#0F172A] sm:text-3xl">
            How the Calibrated AI Pipeline Works
          </h1>
          <p className="text-sm leading-relaxed text-slate-600">
            Each stage below corresponds directly to implemented modules shared between the React
            platform, FastAPI service, training scripts, and preserved Streamlit demonstration
            interface.
          </p>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={expandAll}
            className="min-h-[38px] rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-[#0F172A] hover:bg-slate-50 whitespace-nowrap"
          >
            Expand All
          </button>
          <button
            type="button"
            onClick={collapseAll}
            className="min-h-[38px] rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-50 whitespace-nowrap"
          >
            Collapse All
          </button>
        </div>
      </div>

      {/* Expandable Stage Accordions */}
      <div className="space-y-3">
        {PIPELINE_STAGES.map((stage) => {
          const isOpen = expandedIds.includes(stage.id);
          return (
            <article
              key={stage.id}
              className="rounded-lg border border-slate-200 bg-white overflow-hidden"
            >
              <button
                type="button"
                onClick={() => toggleStage(stage.id)}
                aria-expanded={isOpen}
                aria-controls={`stage-panel-${stage.id}`}
                className="flex w-full items-center justify-between gap-4 px-6 py-4 text-left hover:bg-slate-50/70 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#0E7490]"
              >
                <div className="space-y-0.5">
                  <h2 className="text-base font-semibold text-[#0F172A]">{stage.title}</h2>
                  <p className="text-xs text-slate-500">{stage.subtitle}</p>
                </div>
                {isOpen ? (
                  <ChevronUp className="h-5 w-5 shrink-0 text-slate-500" aria-hidden="true" />
                ) : (
                  <ChevronDown className="h-5 w-5 shrink-0 text-slate-500" aria-hidden="true" />
                )}
              </button>

              {isOpen && (
                <div
                  id={`stage-panel-${stage.id}`}
                  className="border-t border-slate-200 px-6 py-5 space-y-4 bg-white"
                >
                  <p className="text-sm leading-relaxed text-slate-700">{stage.overview}</p>

                  <div className="space-y-1.5">
                    <h3 className="text-xs font-semibold text-[#0F172A]">
                      Technical Implementation Details
                    </h3>
                    <ul className="list-disc pl-5 text-sm text-slate-600 space-y-1.5">
                      {stage.technicalDetails.map((detail) => (
                        <li key={detail}>{detail}</li>
                      ))}
                    </ul>
                  </div>

                  <div className="grid grid-cols-1 gap-3 border-t border-slate-100 pt-3 sm:grid-cols-2 text-xs">
                    <div>
                      <span className="font-semibold text-[#0F172A]">Code Modules: </span>
                      <code className="font-mono text-slate-600">{stage.implementationModule}</code>
                    </div>
                    <div>
                      <span className="font-semibold text-[#0F172A]">Scientific Caveat: </span>
                      <span className="text-slate-600">{stage.caveat}</span>
                    </div>
                  </div>
                </div>
              )}
            </article>
          );
        })}
      </div>

      {/* Action Strip */}
      <section className="rounded-lg border border-slate-200 bg-white p-6 flex flex-wrap items-center justify-between gap-4">
        <div className="space-y-1">
          <h2 className="text-base font-semibold text-[#0F172A]">
            Inspect the Live Pipeline or Experimental Benchmarks
          </h2>
          <p className="text-xs text-slate-600">
            Test dermoscopic image validation immediately or inspect verified experiment artifacts.
          </p>
        </div>
        <div className="flex flex-wrap gap-3">
          <button
            type="button"
            onClick={() => onNavigate('analyze')}
            className="min-h-[42px] rounded-md bg-[#0E7490] px-4 py-2 text-sm font-medium text-white hover:bg-[#155E75]"
          >
            Open Analysis Workspace
          </button>
          <button
            type="button"
            onClick={() => onNavigate('evaluation')}
            className="min-h-[42px] rounded-md border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-[#0F172A] hover:bg-slate-50"
          >
            View Evaluation Dashboard
          </button>
        </div>
      </section>

      <DisclaimerBanner compact />
    </div>
  );
}
