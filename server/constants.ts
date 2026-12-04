export const HAM10000_CLASSES = [
  'nv',
  'mel',
  'bkl',
  'bcc',
  'akiec',
  'vasc',
  'df',
] as const;

export type LesionClassCode = (typeof HAM10000_CLASSES)[number];

export interface LesionClassMeta {
  code: LesionClassCode;
  label: string;
  clinicalGroup: string;
  description: string;
}

export const HAM10000_CLASS_METADATA: LesionClassMeta[] = [
  {
    code: 'nv',
    label: 'Melanocytic nevi',
    clinicalGroup: 'Benign melanocytic',
    description:
      'Common benign neoplasms of melanocytes appearing in diverse morphological variants under polarized and non-polarized dermoscopy.',
  },
  {
    code: 'mel',
    label: 'Melanoma',
    clinicalGroup: 'Malignant melanocytic',
    description:
      'Malignant neoplasm derived from melanocytes. Requires prompt clinical dermatological inspection and histopathological confirmation.',
  },
  {
    code: 'bkl',
    label: 'Benign keratosis-like lesions',
    clinicalGroup: 'Benign keratinocytic',
    description:
      'Grouped benign keratosis category encompassing seborrheic keratoses, solar lentigines, and lichen-planus-like keratoses.',
  },
  {
    code: 'bcc',
    label: 'Basal cell carcinoma',
    clinicalGroup: 'Malignant epithelial',
    description:
      'Common epithelial skin malignancy that rarely metastasizes but requires clinical diagnosis and appropriate excision or management.',
  },
  {
    code: 'akiec',
    label: 'Actinic keratoses / intraepithelial carcinoma',
    clinicalGroup: 'Pre-malignant / in-situ',
    description:
      'Common non-invasive variants of squamous cell carcinoma (Actinic Keratoses and Bowen disease) typically managed locally.',
  },
  {
    code: 'vasc',
    label: 'Vascular lesions',
    clinicalGroup: 'Vascular',
    description:
      'Dermoscopic vascular lesions spanning cherry angiomas, angiokeratomas, pyogenic granulomas, and hemorrhage.',
  },
  {
    code: 'df',
    label: 'Dermatofibroma',
    clinicalGroup: 'Benign fibrous',
    description:
      'Benign cutaneous fibrous proliferation or reactive lesion often displaying a central white patch and peripheral pigment network.',
  },
];

export const MEDICAL_DISCLAIMER =
  'Academic research and screening-support prototype only. This software is not a clinically approved diagnostic device, does not provide medical diagnoses or treatment recommendations, and must not replace evaluation by a qualified dermatologist. Calibrated model confidence is a statistical property of validation data and is not an established individual medical probability. Grad-CAM visualizations highlight image regions that influenced the neural network and do not prove medical correctness.';

export const ACADEMIC_IDENTITY = {
  projectTitle: 'Calibrated AI Skin Lesion Diagnosis System',
  institution: 'Maharaja Institute of Technology Mysore',
  department: 'Computer Science and Engineering (Artificial Intelligence)',
  semester: '5th Semester',
  teamName: 'Team 27',
  academicYear: '2026–2027',
  members: [
    { name: 'Vikas H Y', usn: '4MH24CA058' },
    { name: 'Srujan Bharadwaj S', usn: '4MH24CA052' },
  ],
  guide: 'Prof. Saritha D',
};

export const ARTIFACT_FILE_MAP = {
  dataset_audit: 'dataset_audit.json',
  training_history: 'training_history.json',
  calibration: 'calibration.json',
  evaluation_metrics: 'evaluation_metrics.json',
} as const;

export type ArtifactKind = keyof typeof ARTIFACT_FILE_MAP;
