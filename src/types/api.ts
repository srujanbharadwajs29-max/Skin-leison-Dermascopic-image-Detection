export type RouteId =
  | 'home'
  | 'analyze'
  | 'evaluation'
  | 'how-it-works'
  | 'research'
  | 'admin';

export interface LesionClassMeta {
  code: string;
  label: string;
  clinicalGroup: string;
  description: string;
}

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

export interface HealthResponse {
  status: string;
  timestamp: string;
  database: string;
  python_inference_bridge: {
    configured: boolean;
    reachable: boolean;
    model_ready: boolean;
  };
  model_ready: boolean;
  artifacts: ArtifactInventory;
}

export interface CalibrationArtifact {
  method: string;
  temperature: number;
  fitted_on_split: string;
  validation_samples: number;
  nll_before: number;
  nll_after: number;
  ece_val_before: number;
  ece_val_after: number;
  model_version: string;
  calibrated_at: string;
}

export interface ModelInfoResponse {
  academic_identity: {
    projectTitle: string;
    institution: string;
    department: string;
    semester: string;
    teamName: string;
    academicYear: string;
    members: Array<{ name: string; usn: string }>;
    guide: string;
  };
  class_order: string[];
  classes: LesionClassMeta[];
  approved_architectures: string[];
  input_resolution: string;
  segmentation: {
    implemented: boolean;
    status: string;
    note: string;
  };
  calibration_artifact: CalibrationArtifact | null;
  model_ready: boolean;
  artifacts: ArtifactInventory;
  disclaimer: string;
}

export interface DatasetAuditReport {
  dataset_name: string;
  kaggle_slug?: string;
  license_reference?: string;
  audited_at: string;
  random_seed: number;
  split_strategy: string;
  lesion_leakage_verified_zero: boolean;
  total_metadata_rows: number;
  valid_images: number;
  unique_lesions: number;
  missing_images_count: number;
  corrupted_images_count: number;
  invalid_labels_count: number;
  exact_duplicate_groups_count: number;
  class_order: string[];
  class_distribution: {
    overall: Record<string, number>;
    train: Record<string, number>;
    val: Record<string, number>;
    test: Record<string, number>;
  };
  split_counts: {
    train: number;
    val: number;
    test: number;
  };
}

export interface TrainingEpochPoint {
  epoch: number;
  train_loss: number;
  train_accuracy: number;
  val_loss: number;
  val_accuracy: number;
  val_macro_f1: number;
  learning_rate?: number;
}

export interface TrainingHistoryArtifact {
  model_version: string;
  backbone_name: string;
  loss_type?: string;
  random_seed?: number;
  epochs_completed: number;
  best_val_macro_f1: number;
  epochs: TrainingEpochPoint[];
}

export interface ReliabilityBin {
  bin_index: number;
  bin_lower: number;
  bin_upper: number;
  count: number;
  mean_confidence: number;
  observed_accuracy: number;
  calibration_gap: number;
}

export interface QualitativeExample {
  image_id: string;
  true_class: string;
  predicted_class: string;
  raw_confidence: number;
  calibrated_confidence: number;
  original_data_url: string;
  heatmap_data_url: string;
  overlay_data_url: string;
}

export interface EvaluationOverallMetrics {
  accuracy: number;
  macro_precision: number;
  macro_recall: number;
  macro_f1: number;
  weighted_precision: number;
  weighted_recall: number;
  weighted_f1: number;
  macro_roc_auc: number | null;
}

export interface EvaluationPerClassMetric {
  code: string;
  label: string;
  precision: number;
  recall: number;
  f1_score: number;
  roc_auc: number | null;
  support: number;
}

export interface EvaluationMetricsArtifact {
  model_version: string;
  backbone_name: string;
  evaluated_at: string;
  evaluated_split: string;
  test_samples: number;
  class_order: string[];
  overall: EvaluationOverallMetrics;
  per_class: EvaluationPerClassMetric[];
  confusion_matrix: number[][];
  calibration: {
    method: string;
    temperature: number;
    ece_before: number;
    ece_after: number;
    ece_reduction: number;
    reliability_before: ReliabilityBin[];
    reliability_after: ReliabilityBin[];
  };
  efficiency: {
    model_size_mb: number;
    mean_inference_ms: number;
    median_inference_ms: number;
    device: string;
  };
  segmentation: {
    implemented: boolean;
    reason: string;
    dice_score?: number;
    iou_score?: number;
  };
  qualitative_examples?: {
    correct: QualitativeExample[];
    incorrect: QualitativeExample[];
  };
}

/** Evaluation artifact produced by the three-model ensemble. */
export interface EnsembleEvaluationArtifact {
  model_name: string;
  evaluated_at: string;
  evaluated_split: string;
  test_samples: number;
  class_order: string[];
  ensemble_method: string;
  calibration_temperatures: {
    efficientnet_b0: number;
    mobilenet_v2: number;
    mobilenet_v3_large: number;
  };
  overall: EvaluationOverallMetrics;
  per_class: EvaluationPerClassMetric[];
  confusion_matrix: number[][];
  calibration: {
    ece_before: number;
    ece_after: number;
    ece_reduction: number;
    reliability_before: ReliabilityBin[];
    reliability_after: ReliabilityBin[];
  };
}

export interface EvaluationResponse {
  available: boolean;
  message?: string;
  metrics?: EvaluationMetricsArtifact | EnsembleEvaluationArtifact;
  model_evaluations?: {
    efficientnet_b0: EvaluationMetricsArtifact | null;
    mobilenet_v2: EvaluationMetricsArtifact | null;
    mobilenet_v3_large: EvaluationMetricsArtifact | null;
    ensemble: EnsembleEvaluationArtifact | null;
  };
  training_history: TrainingHistoryArtifact | null;
  dataset_audit: DatasetAuditReport | null;
  calibration: CalibrationArtifact | null;
  artifacts_status: ArtifactInventory;
}

export interface ProbabilityItem {
  code: string;
  label: string;
  raw_probability: number;
  calibrated_probability: number;
}

export interface AnalysisSuccessResponse {
  predicted_class: string;
  predicted_label: string;
  description: string;
  raw_confidence: number;
  calibrated_confidence: number;
  calibration_method: string;
  calibration_temperature: number;
  model_version: string;
  backbone_name: string;
  inference_time_ms: number;
  probabilities: ProbabilityItem[];
  original_image_data_url: string;
  gradcam_heatmap_data_url: string;
  gradcam_overlay_data_url: string;
  image_metadata: {
    width: number;
    height: number;
    format: string;
    size_bytes: number;
  };
  validation?: {
    passed: boolean;
    format: string;
    width: number;
    height: number;
    size_bytes: number;
    sha256_prefix: string;
    stored_on_server: boolean;
  };
  disclaimer: string;
}

export interface AnalysisMissingModelResponse {
  error: {
    code: string;
    message: string;
  };
  validation?: {
    passed: boolean;
    format: string;
    width: number;
    height: number;
    size_bytes: number;
    sha256_prefix: string;
    target_preprocessing?: string;
    stored_on_server?: boolean;
  };
  missing_artifacts?: string[];
  reproduction_steps?: string[];
  disclaimer?: string;
}

export interface AdminOverviewResponse {
  health: {
    status: string;
    uptime_seconds: number;
    node_version: string;
    database_status: string;
  };
  python_bridge: {
    configured_url: string | null;
    reachable: boolean;
    model_ready: boolean;
  };
  artifacts: ArtifactInventory;
  config: {
    max_upload_mb: number;
    duplicate_window_seconds: number;
    retain_uploaded_images: boolean;
    segmentation_enabled: boolean;
    python_api_url: string;
  };
  analysis_counts: {
    total: number;
    completed: number;
    errors: number;
  };
  recent_analyses: Array<{
    id: number;
    request_hash: string;
    created_at: string;
    file_ext: string | null;
    file_size_bytes: number | null;
    image_width: number | null;
    image_height: number | null;
    status: string;
    predicted_class: string | null;
    raw_confidence: number | null;
    calibrated_confidence: number | null;
    inference_time_ms: number | null;
    model_version: string | null;
    error_code: string | null;
  }>;
  recent_errors: Array<{
    id: number;
    created_at: string;
    route: string;
    error_code: string;
    message: string;
  }>;
  privacy_policy: {
    retain_uploaded_images: boolean;
    storage_mode: string;
    logged_fields: string;
  };
}