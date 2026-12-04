import fs from 'node:fs';
import path from 'node:path';
import { z } from 'zod';
import { ARTIFACT_FILE_MAP, type ArtifactKind } from './constants.ts';

const DatasetAuditSchema = z.object({
  dataset_name: z.string(),
  kaggle_slug: z.string().optional(),
  license_reference: z.string().optional(),
  audited_at: z.string(),
  random_seed: z.number(),
  split_strategy: z.string(),
  lesion_leakage_verified_zero: z.boolean(),
  total_metadata_rows: z.number(),
  valid_images: z.number(),
  unique_lesions: z.number(),
  missing_images_count: z.number(),
  corrupted_images_count: z.number(),
  invalid_labels_count: z.number(),
  exact_duplicate_groups_count: z.number(),
  class_order: z.array(z.string()).length(7),
  class_distribution: z.object({
    overall: z.record(z.string(), z.number()),
    train: z.record(z.string(), z.number()),
    val: z.record(z.string(), z.number()),
    test: z.record(z.string(), z.number()),
  }),
  split_counts: z.object({
    train: z.number(),
    val: z.number(),
    test: z.number(),
  }),
});

const TrainingHistorySchema = z.object({
  model_version: z.string(),
  backbone_name: z.string(),
  loss_type: z.string().optional(),
  random_seed: z.number().optional(),
  epochs_completed: z.number(),
  best_val_macro_f1: z.number(),
  epochs: z.array(
    z.object({
      epoch: z.number(),
      train_loss: z.number(),
      train_accuracy: z.number(),
      val_loss: z.number(),
      val_accuracy: z.number(),
      val_macro_f1: z.number(),
      learning_rate: z.number().optional(),
    })
  ),
});

const CalibrationSchema = z.object({
  method: z.string(),
  temperature: z.number().positive(),
  fitted_on_split: z.string(),
  validation_samples: z.number(),
  nll_before: z.number(),
  nll_after: z.number(),
  ece_val_before: z.number(),
  ece_val_after: z.number(),
  model_version: z.string(),
  calibrated_at: z.string(),
});

const ReliabilityBinSchema = z.object({
  bin_index: z.number(),
  bin_lower: z.number(),
  bin_upper: z.number(),
  count: z.number(),
  mean_confidence: z.number(),
  observed_accuracy: z.number(),
  calibration_gap: z.number(),
});

const QualitativeExampleSchema = z.object({
  image_id: z.string(),
  true_class: z.string(),
  predicted_class: z.string(),
  raw_confidence: z.number(),
  calibrated_confidence: z.number(),
  original_data_url: z.string().startsWith('data:image/'),
  heatmap_data_url: z.string().startsWith('data:image/'),
  overlay_data_url: z.string().startsWith('data:image/'),
});

const EvaluationMetricsSchema = z.object({
  model_version: z.string(),
  backbone_name: z.string(),
  evaluated_at: z.string(),
  evaluated_split: z.string(),
  test_samples: z.number(),
  class_order: z.array(z.string()).length(7),
  overall: z.object({
    accuracy: z.number(),
    macro_precision: z.number(),
    macro_recall: z.number(),
    macro_f1: z.number(),
    weighted_precision: z.number(),
    weighted_recall: z.number(),
    weighted_f1: z.number(),
    macro_roc_auc: z.number().nullable(),
  }),
  per_class: z.array(
    z.object({
      code: z.string(),
      label: z.string(),
      precision: z.number(),
      recall: z.number(),
      f1_score: z.number(),
      roc_auc: z.number().nullable(),
      support: z.number(),
    })
  ),
  confusion_matrix: z.array(z.array(z.number()).length(7)).length(7),
  calibration: z.object({
    method: z.string(),
    temperature: z.number(),
    ece_before: z.number(),
    ece_after: z.number(),
    ece_reduction: z.number(),
    reliability_before: z.array(ReliabilityBinSchema),
    reliability_after: z.array(ReliabilityBinSchema),
  }),
  efficiency: z.object({
    model_size_mb: z.number(),
    mean_inference_ms: z.number(),
    median_inference_ms: z.number(),
    device: z.string(),
  }),
  segmentation: z.object({
    implemented: z.boolean(),
    reason: z.string(),
    dice_score: z.number().optional(),
    iou_score: z.number().optional(),
  }),
  qualitative_examples: z
    .object({
      correct: z.array(QualitativeExampleSchema),
      incorrect: z.array(QualitativeExampleSchema),
    })
    .optional(),
});

const SCHEMA_BY_KIND: Record<ArtifactKind, z.ZodTypeAny> = {
  dataset_audit: DatasetAuditSchema,
  training_history: TrainingHistorySchema,
  calibration: CalibrationSchema,
  evaluation_metrics: EvaluationMetricsSchema,
};

export interface ArtifactInventory {
  artifactsDir: string;
  checkpointPresent: boolean;
  checkpointSizeMb: number | null;
  onnxPresent: boolean;
  datasetAuditPresent: boolean;
  trainingHistoryPresent: boolean;
  calibrationPresent: boolean;
  evaluationMetricsPresent: boolean;
  modelVersion: string | null;
  backboneName: string | null;
  calibrationTemperature: number | null;
}

export class ArtifactManager {
  private readonly baseDir: string;

  constructor(artifactsDir: string) {
    this.baseDir = path.resolve(artifactsDir);
  }

  private resolveSafe(filename: string): string {
    const resolved = path.resolve(this.baseDir, filename);
    if (!resolved.startsWith(this.baseDir + path.sep)) {
      throw new Error('Path traversal attempt blocked.');
    }
    return resolved;
  }

  readArtifact<T = unknown>(kind: ArtifactKind): T | null {
    const filename = ARTIFACT_FILE_MAP[kind];
    const targetPath = this.resolveSafe(filename);
    if (!fs.existsSync(targetPath)) {
      return null;
    }
    try {
      const raw = fs.readFileSync(targetPath, 'utf-8');
      const parsed = JSON.parse(raw);
      const checked = SCHEMA_BY_KIND[kind].safeParse(parsed);
      if (!checked.success) {
        return null;
      }
      return checked.data as T;
    } catch {
      return null;
    }
  }

  saveValidatedArtifact(kind: ArtifactKind, payload: unknown): { saved: true; filename: string } {
    const checked = SCHEMA_BY_KIND[kind].safeParse(payload);
    if (!checked.success) {
      throw new Error(
        `Artifact schema validation failed for ${kind}: ${checked.error.issues
          .slice(0, 3)
          .map((i) => `${i.path.join('.')}: ${i.message}`)
          .join('; ')}`
      );
    }
    fs.mkdirSync(this.baseDir, { recursive: true });
    const filename = ARTIFACT_FILE_MAP[kind];
    const targetPath = this.resolveSafe(filename);
    fs.writeFileSync(targetPath, JSON.stringify(checked.data, null, 2), 'utf-8');
    return { saved: true, filename };
  }

  deleteArtifact(kind: ArtifactKind): boolean {
    const filename = ARTIFACT_FILE_MAP[kind];
    const targetPath = this.resolveSafe(filename);
    if (!fs.existsSync(targetPath)) return false;
    fs.unlinkSync(targetPath);
    return true;
  }

  getInventory(): ArtifactInventory {
    const ptPath = this.resolveSafe('model_best.pt');
    const onnxPath = this.resolveSafe('model_best.onnx');
    const checkpointPresent = fs.existsSync(ptPath);
    const onnxPresent = fs.existsSync(onnxPath);
    const checkpointSizeMb = checkpointPresent
      ? Number((fs.statSync(ptPath).size / (1024 * 1024)).toFixed(3))
      : null;

    const calibration = this.readArtifact<z.infer<typeof CalibrationSchema>>('calibration');
    const evaluation = this.readArtifact<z.infer<typeof EvaluationMetricsSchema>>('evaluation_metrics');
    const history = this.readArtifact<z.infer<typeof TrainingHistorySchema>>('training_history');
    const datasetAudit = this.readArtifact<z.infer<typeof DatasetAuditSchema>>('dataset_audit');

    return {
      artifactsDir: this.baseDir,
      checkpointPresent,
      checkpointSizeMb,
      onnxPresent,
      datasetAuditPresent: datasetAudit !== null,
      trainingHistoryPresent: history !== null,
      calibrationPresent: calibration !== null,
      evaluationMetricsPresent: evaluation !== null,
      modelVersion:
        evaluation?.model_version ?? calibration?.model_version ?? history?.model_version ?? null,
      backboneName: evaluation?.backbone_name ?? history?.backbone_name ?? null,
      calibrationTemperature: calibration?.temperature ?? null,
    };
  }
}
