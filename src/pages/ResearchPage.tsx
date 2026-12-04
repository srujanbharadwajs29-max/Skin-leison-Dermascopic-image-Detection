import { useState } from 'react';
import { Microscope } from 'lucide-react';
import { DisclaimerBanner } from '../components/DisclaimerBanner';

const LAB_IMAGE_PATH = '/src/assets/images/research_lab_optics_1796460636091.jpg';

const LITERATURE_SURVEY = [
  {
    citation: 'Tschandl et al. (2018) — HAM10000 Dataset',
    focus: 'Dermoscopic benchmark dataset (10,015 images across 7 diagnostic categories)',
    finding:
      'Established multi-source public dermatoscopic benchmark with histopathology, follow-up, and expert consensus ground truth.',
    gap: 'Severe class imbalance (~67% melanocytic nevi) and repeated images per lesion requiring lesion-wise splitting.',
  },
  {
    citation: 'Guo et al. (2017) — On Calibration of Modern Neural Networks',
    focus: 'Post-hoc probability calibration via Temperature Scaling',
    finding:
      'Demonstrated that modern deep CNNs are frequently overconfident and that a single validation-fitted temperature scalar substantially reduces ECE without altering accuracy.',
    gap: 'Often omitted in student and baseline medical imaging prototypes that report only raw softmax percentages.',
  },
  {
    citation: 'Selvaraju et al. (2017) — Grad-CAM',
    focus: 'Gradient-weighted visual explanations for convolutional networks',
    finding:
      'Produces class-discriminative localization maps from final convolutional activations without modifying CNN architecture.',
    gap: 'Visual heatmaps indicate model focus rather than clinical causality and must be paired with error analysis.',
  },
  {
    citation: 'Tan & Le (2019) / Sandler et al. (2018) — EfficientNetB0 & MobileNetV2',
    focus: 'Compound-scaled and inverted-residual lightweight CNN backbones',
    finding:
      'Achieve strong transfer-learning accuracy with low parameter counts suitable for CPU and modest student-laptop hardware.',
    gap: 'Require class-imbalance mitigation and calibration when fine-tuned on imbalanced clinical datasets.',
  },
  {
    citation: 'Ronneberger et al. (2015) — U-Net',
    focus: 'Biomedical pixel-level lesion segmentation',
    finding:
      'Encoder-decoder skip connections enable accurate lesion boundary extraction when ground-truth segmentation masks are available.',
    gap: 'Cannot be reliably trained or validated when compatible pixel-level lesion masks are absent.',
  },
];

const REFERENCES = [
  'Tschandl, P., Rosendahl, C., & Kittler, H. (2018). The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. Scientific Data, 5, 180161.',
  'Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. Proceedings of the 34th International Conference on Machine Learning (ICML), PMLR 70, 1321–1330.',
  'Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. IEEE International Conference on Computer Vision (ICCV), 618–626.',
  'Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. Proceedings of the 36th International Conference on Machine Learning (ICML).',
  'Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). MobileNetV2: Inverted Residuals and Linear Bottlenecks. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR).',
  'Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI 2015, LNCS 9351, 234–241.',
];

export function ResearchPage() {
  const [imgFailed, setImgFailed] = useState(false);

  return (
    <div className="mx-auto max-w-[1200px] px-4 py-10 sm:px-6 lg:px-8 space-y-12">
      {/* Academic Identity Header */}
      <section className="space-y-6">
        <div className="space-y-2">
          <div className="flex flex-wrap items-center gap-x-2 text-xs font-medium text-slate-500">
            <span>Academic Research Dossier</span>
            <span aria-hidden="true">·</span>
            <span>Milestone 1B Official Synopsis</span>
            <span aria-hidden="true">·</span>
            <span>Academic Year 2026–2027</span>
          </div>
          <h1 className="text-2xl font-bold tracking-tight text-[#0F172A] sm:text-3xl">
            Calibrated AI Skin Lesion Diagnosis System
          </h1>
          <p className="max-w-3xl text-sm leading-relaxed text-slate-600">
            Maharaja Institute of Technology Mysore · Department of Computer Science and
            Engineering (Artificial Intelligence) · 5th Semester · Project Team 27.
          </p>
        </div>

        {/* Team & Supervision Metadata Grid */}
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-lg border border-slate-200 bg-white p-4">
            <p className="text-xs text-slate-500">Institution & Department</p>
            <p className="mt-1 text-sm font-semibold text-[#0F172A]">
              Maharaja Institute of Technology Mysore
            </p>
            <p className="mt-0.5 text-xs text-slate-600">CSE (Artificial Intelligence)</p>
          </div>
          <div className="rounded-lg border border-slate-200 bg-white p-4">
            <p className="text-xs text-slate-500">Project Team</p>
            <p className="mt-1 text-sm font-semibold text-[#0F172A]">Team 27 · 5th Semester</p>
            <p className="mt-0.5 text-xs text-slate-600">Academic Year 2026–2027</p>
          </div>
          <div className="rounded-lg border border-slate-200 bg-white p-4">
            <p className="text-xs text-slate-500">Team Members</p>
            <p className="mt-1 text-sm font-semibold text-[#0F172A]">Vikas H Y</p>
            <p className="font-mono text-xs text-slate-600">4MH24CA058</p>
            <p className="mt-1.5 text-sm font-semibold text-[#0F172A]">Srujan Bharadwaj S</p>
            <p className="font-mono text-xs text-slate-600">4MH24CA052</p>
          </div>
          <div className="rounded-lg border border-slate-200 bg-white p-4">
            <p className="text-xs text-slate-500">Project Guide</p>
            <p className="mt-1 text-sm font-semibold text-[#0F172A]">Prof. Saritha D</p>
            <p className="mt-0.5 text-xs text-slate-600">Faculty Supervisor</p>
          </div>
        </div>

        {/* Lab Optics Editorial Visual */}
        <div className="overflow-hidden rounded-lg border border-slate-200 bg-white">
          {!imgFailed ? (
            <img
              src={LAB_IMAGE_PATH}
              alt="Clean biomedical computer vision research desk with optical lenses and calibration target"
              referrerPolicy="no-referrer"
              onError={() => setImgFailed(true)}
              className="h-64 w-full object-cover sm:h-72"
            />
          ) : (
            <div className="flex h-56 flex-col items-center justify-center bg-slate-100 p-6 text-center">
              <Microscope className="h-8 w-8 text-[#0E7490]" aria-hidden="true" />
              <p className="mt-2 text-sm font-semibold text-[#0F172A]">
                Biomedical Imaging & Explainable AI Research Prototype
              </p>
            </div>
          )}
        </div>
      </section>

      {/* Abstract, Introduction, Problem Statement, Research Gap */}
      <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <article className="rounded-lg border border-slate-200 bg-white p-6 space-y-3">
          <h2 className="text-lg font-semibold text-[#0F172A]">Abstract</h2>
          <p className="text-sm leading-relaxed text-slate-600">
            Automated skin lesion screening using convolutional neural networks shows strong
            pattern-recognition potential on dermoscopic benchmarks such as HAM10000, yet standard
            deep classifiers suffer from two major reliability barriers: uncalibrated, overconfident
            softmax probabilities and opaque decision-making. This academic research prototype
            implements a reproducible, lightweight transfer-learning pipeline combining
            EfficientNetB0/MobileNetV2 classification, validation-fitted Temperature Scaling, and
            genuine Grad-CAM visual attribution inside a transparent web and Streamlit interface
            framed with explicit medical disclaimers.
          </p>
        </article>

        <article className="rounded-lg border border-slate-200 bg-white p-6 space-y-3">
          <h2 className="text-lg font-semibold text-[#0F172A]">Introduction</h2>
          <p className="text-sm leading-relaxed text-slate-600">
            Early dermatological triage of pigmented skin lesions—particularly distinguishing
            melanoma and basal cell carcinoma from benign melanocytic nevi and keratoses—benefits
            from dermoscopic magnification. While deep learning models can assist educational and
            screening-support workflows, clinically responsible research prototypes must prioritize
            reproducible data splits without lesion leakage, confidence reliability measurement
            (Expected Calibration Error and reliability diagrams), and interpretable spatial
            explanations over inflated accuracy claims.
          </p>
        </article>

        <article className="rounded-lg border border-slate-200 bg-white p-6 space-y-3">
          <h2 className="text-lg font-semibold text-[#0F172A]">Problem Statement</h2>
          <p className="text-sm leading-relaxed text-slate-600">
            Existing lightweight skin-lesion classifiers frequently output poorly calibrated raw
            confidence scores—assigning high probabilities even to misclassified or out-of-domain
            inputs—while offering limited transparency into which image features influenced the
            prediction. Furthermore, naive random splitting of dermoscopic datasets risks lesion-level
            data leakage across training and evaluation partitions, inflating reported metrics.
          </p>
        </article>

        <article className="rounded-lg border border-slate-200 bg-white p-6 space-y-3">
          <h2 className="text-lg font-semibold text-[#0F172A]">Research Gap</h2>
          <p className="text-sm leading-relaxed text-slate-600">
            Prior academic implementations often prioritize heavy multi-model ensembles without
            evaluating probability calibration, omit lesion-wise leakage checks, or display raw
            softmax outputs without explaining uncertainty. There is a clear need for an efficient,
            student-reproducible prototype that jointly integrates leak-free HAM10000 auditing,
            post-hoc Temperature Scaling, genuine Grad-CAM attribution, and artifact-verified
            evaluation within an accessible screening-support interface.
          </p>
        </article>
      </section>

      {/* Formal Objectives (Exact 3 Preserved Verbatim) */}
      <section className="rounded-lg border border-slate-200 bg-white p-6 sm:p-8 space-y-4">
        <h2 className="text-xl font-bold text-[#0F172A]">Formal Project Objectives</h2>
        <p className="text-xs text-slate-500">
          Preserved verbatim from the approved Milestone 1B Project Synopsis.
        </p>
        <ol className="space-y-4 text-sm text-slate-700">
          <li className="flex gap-3">
            <span className="font-mono font-semibold text-[#0E7490] tabular-nums">01.</span>
            <span>
              Prepare and preprocess a suitable dermoscopic skin-lesion dataset for reliable model
              training and evaluation.
            </span>
          </li>
          <li className="flex gap-3">
            <span className="font-mono font-semibold text-[#0E7490] tabular-nums">02.</span>
            <span>
              Develop a lightweight deep-learning model for skin-lesion classification and generate
              Grad-CAM visual explanations.
            </span>
          </li>
          <li className="flex gap-3">
            <span className="font-mono font-semibold text-[#0E7490] tabular-nums">03.</span>
            <span>
              Evaluate model performance and confidence reliability, and present predictions through
              a simple user interface with an appropriate medical disclaimer.
            </span>
          </li>
        </ol>
      </section>

      {/* Literature Survey (Explicitly Separated from Experimental Results) */}
      <section className="space-y-4">
        <div className="space-y-1">
          <h2 className="text-xl font-bold text-[#0F172A]">Literature Survey</h2>
          <p className="text-sm text-slate-600">
            Note: Summaries below reflect findings reported in published peer-reviewed literature
            and are strictly distinguished from this project’s own measured test-set results (shown
            exclusively on the Model Evaluation Dashboard once experiment artifacts are generated).
          </p>
        </div>

        <div className="overflow-x-auto rounded-lg border border-slate-200 bg-white">
          <table className="min-w-full divide-y divide-slate-200 text-left text-xs sm:text-sm">
            <thead className="bg-slate-50 text-xs font-semibold text-slate-600">
              <tr>
                <th className="px-4 py-3">Work & Focus</th>
                <th className="px-4 py-3">Literature-Reported Contribution</th>
                <th className="px-4 py-3">Identified Limitation / Relevance</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 text-slate-700">
              {LITERATURE_SURVEY.map((row) => (
                <tr key={row.citation} className="align-top">
                  <td className="px-4 py-3.5">
                    <p className="font-semibold text-[#0F172A]">{row.citation}</p>
                    <p className="mt-0.5 text-xs text-slate-500">{row.focus}</p>
                  </td>
                  <td className="px-4 py-3.5 leading-relaxed">{row.finding}</td>
                  <td className="px-4 py-3.5 leading-relaxed text-slate-600">{row.gap}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Methodology, Architecture, Expected Outcomes & Limitations */}
      <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <article className="rounded-lg border border-slate-200 bg-white p-6 space-y-3">
          <h2 className="text-lg font-semibold text-[#0F172A]">System Architecture & Methodology</h2>
          <ul className="list-disc pl-5 text-sm leading-relaxed text-slate-600 space-y-2">
            <li>
              <strong>Dataset & Auditing:</strong> HAM10000 downloaded reproducibly via{' '}
              <code className="font-mono text-xs">kagglehub</code>, audited for corrupted files and
              exact duplicates, and partitioned using lesion-wise StratifiedGroupKFold (seed 42).
            </li>
            <li>
              <strong>Classification & Imbalance:</strong> Lightweight pretrained EfficientNetB0 or
              MobileNetV2 trained with class-weighted cross-entropy or focal loss; untouched test
              split never artificially balanced.
            </li>
            <li>
              <strong>Calibration & XAI:</strong> Independent validation-only Temperature Scaling and
              final-conv Grad-CAM shared across FastAPI, React, and preserved Streamlit prototypes.
            </li>
            <li>
              <strong>Operational Persistence:</strong> SQLite stores non-image analysis metadata,
              sanitized error logs, and administrator configuration while keeping medical images
              strictly transient in memory.
            </li>
          </ul>
        </article>

        <article className="rounded-lg border border-slate-200 bg-white p-6 space-y-3">
          <h2 className="text-lg font-semibold text-[#0F172A]">Expected Outcomes & Limitations</h2>
          <div className="space-y-3 text-sm leading-relaxed text-slate-600">
            <p>
              <strong className="text-[#0F172A]">Expected Outcomes:</strong> A reproducible,
              end-to-end academic prototype demonstrating measurable calibration improvement (ECE
              reduction via Temperature Scaling), genuine Grad-CAM visualizations, transparent
              per-class evaluation across all seven HAM10000 categories, and fast student-laptop
              inference.
            </p>
            <p>
              <strong className="text-[#0F172A]">Known Limitations:</strong> Performance is bounded
              by HAM10000 class imbalance (especially rare categories such as <code className="font-mono text-xs">df</code> and{' '}
              <code className="font-mono text-xs">vasc</code>) and demographic distribution;
              smartphone clinical photographs are out-of-domain relative to dermoscopy; pixel-level
              U-Net segmentation is not bundled without compatible lesion masks; and the system is
              strictly non-diagnostic.
            </p>
          </div>
        </article>
      </section>

      {/* Academic References */}
      <section className="rounded-lg border border-slate-200 bg-white p-6 space-y-4">
        <h2 className="text-lg font-semibold text-[#0F172A]">References</h2>
        <ol className="list-decimal pl-5 space-y-2 text-xs leading-relaxed text-slate-600 sm:text-sm">
          {REFERENCES.map((ref) => (
            <li key={ref}>{ref}</li>
          ))}
        </ol>
      </section>

      <DisclaimerBanner />
    </div>
  );
}
