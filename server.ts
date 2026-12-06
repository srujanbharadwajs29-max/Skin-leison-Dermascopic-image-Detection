import 'dotenv/config';
import express, { type Express, type NextFunction, type Request, type Response } from 'express';
import fs from 'node:fs';
import path from 'node:path';
import multer from 'multer';
import { z } from 'zod';
import { createServer as createViteServer } from 'vite';
import {
  ACADEMIC_IDENTITY,
  ARTIFACT_FILE_MAP,
  HAM10000_CLASSES,
  HAM10000_CLASS_METADATA,
  MEDICAL_DISCLAIMER,
  type ArtifactKind,
} from './server/constants.ts';
import { ResearchDatabase } from './server/db.ts';
import { createAdminAuthService } from './server/auth.ts';
import { ArtifactManager } from './server/artifacts.ts';
import { ImageValidationError, validateDermoscopicImageBuffer } from './server/imageValidator.ts';

export interface ServerContext {
  app: Express;
  db: ResearchDatabase;
  artifacts: ArtifactManager;
}

function isAllowedPythonInferenceUrl(rawUrl: string): boolean {
  if (!rawUrl) return false;

  try {
    const parsed = new URL(rawUrl);

    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      return false;
    }

    return new Set(['127.0.0.1', 'localhost']).has(parsed.hostname);
  } catch {
    return false;
  }
}

export function createApp(options?: {
  dbPath?: string;
  artifactsDir?: string;
}): ServerContext {
  const dbPath =
    options?.dbPath ??
    process.env.DATABASE_PATH ??
    './data/research_app.sqlite';

  const artifactsDir =
    options?.artifactsDir ??
    process.env.ARTIFACTS_DIR ??
    './artifacts';

  const db = new ResearchDatabase(dbPath);
  const auth = createAdminAuthService(db);
  const artifacts = new ArtifactManager(artifactsDir);

  const app = express();

  app.disable('x-powered-by');
  app.use(express.json({ limit: '5mb' }));

  const allowedOrigin = process.env.APP_URL?.trim();

  app.use((req: Request, res: Response, next: NextFunction) => {
    const origin = req.headers.origin;

    if (
      origin &&
      (
        origin === allowedOrigin ||
        origin === 'http://localhost:3000' ||
        origin === 'http://127.0.0.1:3000'
      )
    ) {
      res.setHeader('Access-Control-Allow-Origin', origin);
      res.setHeader('Vary', 'Origin');
      res.setHeader(
        'Access-Control-Allow-Methods',
        'GET, POST, PATCH, DELETE, OPTIONS',
      );
      res.setHeader(
        'Access-Control-Allow-Headers',
        'Authorization, Content-Type',
      );
    }

    if (req.method === 'OPTIONS') {
      res.status(204).end();
      return;
    }

    next();
  });

  const upload = multer({
    storage: multer.memoryStorage(),
    limits: {
      fileSize: 10 * 1024 * 1024,
      files: 1,
    },
  });

  const recentSubmissionTimestamps = new Map<string, number>();

  const resolvePythonBridgeUrl = (): string => {
    const envUrl = (process.env.PYTHON_API_URL ?? '').trim();
    const cfgUrl = db.getConfig().python_api_url.trim();
    const candidate = envUrl || cfgUrl;

    return isAllowedPythonInferenceUrl(candidate)
      ? candidate.replace(/\/+$/, '')
      : '';
  };

  async function probePythonBridge(
    baseUrl: string,
  ): Promise<{ reachable: boolean; modelReady: boolean }> {
    if (!baseUrl) {
      return { reachable: false, modelReady: false };
    }

    try {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), 1500);

      try {
        const response = await fetch(`${baseUrl}/api/health`, {
          signal: controller.signal,
        });

        if (!response.ok) {
          return { reachable: false, modelReady: false };
        }

        const body = (await response.json()) as {
          model_ready?: boolean;
        };

        return {
          reachable: true,
          modelReady: Boolean(body.model_ready),
        };
      } finally {
        clearTimeout(timer);
      }
    } catch {
      return { reachable: false, modelReady: false };
    }
  }

  function readEvaluationFile(relativePath: string): any | null {
    const filePath = path.resolve(artifactsDir, relativePath);

    if (!fs.existsSync(filePath)) {
      return null;
    }

    try {
      return JSON.parse(fs.readFileSync(filePath, 'utf-8'));
    } catch (error) {
      console.error(`Failed to read evaluation file ${filePath}:`, error);
      return null;
    }
  }

  // HEALTH
  app.get('/api/health', async (_req: Request, res: Response) => {
    const inventory = artifacts.getInventory();
    const bridgeUrl = resolvePythonBridgeUrl();
    const bridgeStatus = await probePythonBridge(bridgeUrl);

    res.json({
      status: 'ok',
      timestamp: new Date().toISOString(),
      database: 'connected',
      python_inference_bridge: {
        configured: Boolean(bridgeUrl),
        reachable: bridgeStatus.reachable,
        model_ready: bridgeStatus.modelReady,
      },
      model_ready:
        (
          inventory.checkpointPresent &&
          inventory.calibrationPresent &&
          bridgeStatus.reachable
        ) ||
        bridgeStatus.modelReady,
      artifacts: inventory,
    });
  });

  // MODEL INFO
  app.get('/api/model-info', async (_req: Request, res: Response) => {
    const inventory = artifacts.getInventory();
    const calibration = artifacts.readArtifact('calibration');
    const bridgeUrl = resolvePythonBridgeUrl();
    const bridgeStatus = await probePythonBridge(bridgeUrl);

    res.json({
      academic_identity: ACADEMIC_IDENTITY,
      class_order: HAM10000_CLASSES,
      classes: HAM10000_CLASS_METADATA,
      approved_architectures: [
        'EfficientNetB0',
        'MobileNetV2',
        'MobileNetV3-Large',
      ],
      input_resolution: '224×224 RGB (ImageNet mean/std normalization)',
      segmentation: {
        implemented: false,
        status: 'Optional / Future Component',
        note: 'Grad-CAM attribution is not segmentation.',
      },
      calibration_artifact: calibration,
      model_ready: bridgeStatus.modelReady,
      ensemble: true,
      ensemble_method: 'equal_weight_soft_voting',
      models: [
        'efficientnet_b0',
        'mobilenet_v2',
        'mobilenet_v3_large',
      ],
      artifacts: inventory,
      disclaimer: MEDICAL_DISCLAIMER,
    });
  });

  // DATASET STATS
  app.get('/api/dataset-stats', (_req: Request, res: Response) => {
    const audit = artifacts.readArtifact('dataset_audit');

    if (!audit) {
      res.json({
        available: false,
        message: 'Dataset audit results are not available yet.',
        kaggle_slug: 'kmader/skin-cancer-mnist-ham10000',
        class_order: HAM10000_CLASSES,
        classes: HAM10000_CLASS_METADATA,
      });
      return;
    }

    res.json({
      available: true,
      audit,
      classes: HAM10000_CLASS_METADATA,
    });
  });

  // EVALUATION
  app.get('/api/evaluation', (_req: Request, res: Response) => {
    const legacyMetrics = artifacts.readArtifact('evaluation_metrics');
    const history = artifacts.readArtifact('training_history');
    const audit = artifacts.readArtifact('dataset_audit');
    const calibration = artifacts.readArtifact('calibration');

    const threeModelEnsemble = readEvaluationFile(
      'ensemble3_clean/ensemble3_clean_evaluation_metrics.json',
    );

    const modelEvaluations = {
      efficientnet_b0: readEvaluationFile(
        'evaluation_metrics.json',
      ),
      mobilenet_v2: readEvaluationFile(
        'mobilenet_v2/evaluation_metrics.json',
      ),
      mobilenet_v3_large: readEvaluationFile(
        'mobilenet_v3_large/evaluation_metrics.json',
      ),
      ensemble: threeModelEnsemble,
    };

    res.json({
      available: Boolean(
        threeModelEnsemble ||
        Object.values(modelEvaluations).some(Boolean),
      ),

      // The clean three-model test evaluation always takes priority.
      metrics: threeModelEnsemble ?? legacyMetrics,

      // Explicitly identify which evaluation is being displayed.
      selected_evaluation: threeModelEnsemble
        ? 'three-model-clean-ensemble'
        : 'legacy-evaluation',

      model_evaluations: modelEvaluations,
      training_history: history,
      dataset_audit: audit,
      calibration,
      artifacts_status: artifacts.getInventory(),

      // Recorded experimental results, kept separate from the selected artifact.
      experiment_reference: {
        clean_three_model_accuracy: 85.28,
        clean_three_model_macro_f1: 73.95,
        clean_three_model_macro_auc: 97.3083,
        test_samples: 2004,
        test_time_augmentation_used: false,
      },
    });
  });

  // IMAGE ANALYSIS
  app.post('/api/analyze', (req: Request, res: Response) => {
    upload.single('image')(req, res, async (uploadErr: unknown) => {
      if (uploadErr) {
        const message =
          uploadErr instanceof multer.MulterError &&
          uploadErr.code === 'LIMIT_FILE_SIZE'
            ? 'Uploaded file exceeds the 10 MB maximum file size limit.'
            : 'Invalid multipart upload request.';

        db.logError('/api/analyze', 'UPLOAD_ERROR', message);

        res.status(400).json({
          error: { code: 'UPLOAD_ERROR', message },
        });

        return;
      }

      if (!req.file?.buffer) {
        res.status(400).json({
          error: {
            code: 'MISSING_FILE',
            message: 'Please select a dermoscopic image file.',
          },
        });

        return;
      }

      const config = db.getConfig();
      const maxBytes = config.max_upload_mb * 1024 * 1024;

      const fileExt =
        path.extname(req.file.originalname || '').toLowerCase().slice(0, 12) ||
        null;

      let validated;

      try {
        validated = validateDermoscopicImageBuffer(
          req.file.buffer,
          maxBytes,
        );
      } catch (err) {
        const code =
          err instanceof ImageValidationError
            ? err.code
            : 'VALIDATION_ERROR';

        const message =
          err instanceof Error
            ? err.message
            : 'Image validation failed.';

        db.logAnalysis({
          request_hash: 'invalid',
          file_ext: fileExt,
          file_size_bytes: req.file.size,
          image_width: null,
          image_height: null,
          status: 'validation_failed',
          predicted_class: null,
          raw_confidence: null,
          calibrated_confidence: null,
          inference_time_ms: null,
          model_version: null,
          error_code: code,
        });

        db.logError('/api/analyze', code, message);

        res.status(400).json({
          error: { code, message },
        });

        return;
      }

      // Duplicate submission protection
      const now = Date.now();
      const windowMs = config.duplicate_window_seconds * 1000;

      const lastSeen = recentSubmissionTimestamps.get(
        validated.sha256,
      );

      if (lastSeen && now - lastSeen < windowMs) {
        res.status(429).json({
          error: {
            code: 'DUPLICATE_SUBMISSION',
            message: `This exact image was just submitted. Wait ${config.duplicate_window_seconds} seconds.`,
          },
          validation: {
            passed: true,
            format: validated.format,
            width: validated.width,
            height: validated.height,
            size_bytes: validated.sizeBytes,
            sha256_prefix: validated.sha256.slice(0, 12),
          },
        });

        return;
      }

      recentSubmissionTimestamps.set(validated.sha256, now);

      // Grad-CAM opacity
      const rawAlpha = Number(req.body?.overlay_alpha ?? 0.45);

      const overlayAlpha = Number.isFinite(rawAlpha)
        ? Math.min(Math.max(rawAlpha, 0.1), 0.9)
        : 0.45;

      // Python FastAPI bridge
      const bridgeUrl = resolvePythonBridgeUrl();

      if (bridgeUrl) {
        try {
          const formData = new FormData();

          const blob = new Blob(
            [new Uint8Array(req.file.buffer)],
            { type: validated.mimeType },
          );

          formData.append(
            'image',
            blob,
            `input.${validated.format.toLowerCase()}`,
          );

          formData.append(
            'overlay_alpha',
            String(overlayAlpha),
          );

          const upstream = await fetch(
            `${bridgeUrl}/api/analyze`,
            {
              method: 'POST',
              body: formData,
            },
          );

          if (upstream.ok) {
            const data = (await upstream.json()) as Record<string, any>;

            db.logAnalysis({
              request_hash: validated.sha256,
              file_ext: fileExt,
              file_size_bytes: validated.sizeBytes,
              image_width: validated.width,
              image_height: validated.height,
              status: 'completed',
              predicted_class: data.predicted_class,
              raw_confidence: data.raw_confidence,
              calibrated_confidence: data.calibrated_confidence,
              inference_time_ms: data.inference_time_ms,
              model_version: data.model_version,
              error_code: null,
            });

            res.json({
              ...data,
              validation: {
                passed: true,
                format: validated.format,
                width: validated.width,
                height: validated.height,
                size_bytes: validated.sizeBytes,
                sha256_prefix: validated.sha256.slice(0, 12),
                stored_on_server: false,
              },
            });

            return;
          }

          const errorBody = await upstream.text();

          db.logError(
            '/api/analyze',
            'PYTHON_INFERENCE_ERROR',
            errorBody,
          );

          res.status(upstream.status).json({
            error: {
              code: 'PYTHON_INFERENCE_ERROR',
              message: errorBody,
            },
          });

          return;
        } catch (bridgeErr) {
          db.logError(
            '/api/analyze',
            'PYTHON_BRIDGE_UNREACHABLE',
            bridgeErr instanceof Error
              ? bridgeErr.message
              : 'FastAPI inference service unreachable',
          );
        }
      }

      // Never fabricate predictions
      const inventory = artifacts.getInventory();

      const missingArtifacts: string[] = [];

      if (!inventory.checkpointPresent) {
        missingArtifacts.push('artifacts/model_best.pt');
      }

      if (!inventory.calibrationPresent) {
        missingArtifacts.push('artifacts/calibration.json');
      }

      if (!bridgeUrl) {
        missingArtifacts.push(
          'Local FastAPI inference server (PYTHON_API_URL)',
        );
      }

      db.logAnalysis({
        request_hash: validated.sha256,
        file_ext: fileExt,
        file_size_bytes: validated.sizeBytes,
        image_width: validated.width,
        image_height: validated.height,
        status: 'model_unavailable',
        predicted_class: null,
        raw_confidence: null,
        calibrated_confidence: null,
        inference_time_ms: null,
        model_version: inventory.modelVersion,
        error_code: 'MODEL_ARTIFACT_MISSING',
      });

      res.status(503).json({
        error: {
          code: 'MODEL_ARTIFACT_MISSING',
          message: 'The local Python inference service is unavailable.',
        },
        validation: {
          passed: true,
          format: validated.format,
          width: validated.width,
          height: validated.height,
          size_bytes: validated.sizeBytes,
          sha256_prefix: validated.sha256.slice(0, 12),
          stored_on_server: false,
        },
        missing_artifacts: missingArtifacts,
        disclaimer: MEDICAL_DISCLAIMER,
      });
    });
  });

  // ADMIN AUTH STATUS
  app.get('/api/admin/auth-status', (_req: Request, res: Response) => {
    res.json(auth.getStatus());
  });

  const PasswordPayloadSchema = z.object({
    password: z.string().min(1).max(128),
  });

  // ADMIN BOOTSTRAP
  app.post('/api/admin/bootstrap', (req: Request, res: Response) => {
    const parsed = PasswordPayloadSchema.safeParse(req.body);

    if (!parsed.success || parsed.data.password.length < 8) {
      res.status(400).json({
        error: {
          code: 'INVALID_PASSWORD',
          message: 'Administrator password must be at least 8 characters long.',
        },
      });

      return;
    }

    try {
      const session = auth.claimFirstRunPassword(
        parsed.data.password,
      );

      res.status(201).json({
        token: session.token,
        expires_at: session.expiresAt,
        mode: 'claimed',
      });
    } catch (err) {
      const code =
        err instanceof Error
          ? err.message
          : 'BOOTSTRAP_FAILED';

      const status =
        code === 'ALREADY_CLAIMED' ||
        code === 'ENV_PASSWORD_ACTIVE'
          ? 409
          : 400;

      res.status(status).json({
        error: {
          code,
          message:
            code === 'ENV_PASSWORD_ACTIVE'
              ? 'An environment-configured administrator password is already active. Please sign in.'
              : 'Administrator password has already been claimed. Please sign in.',
        },
      });
    }
  });

  // ADMIN LOGIN
  app.post('/api/admin/login', (req: Request, res: Response) => {
    const parsed = PasswordPayloadSchema.safeParse(req.body);

    if (!parsed.success) {
      res.status(400).json({
        error: {
          code: 'INVALID_REQUEST',
          message: 'Password is required.',
        },
      });

      return;
    }

    const session = auth.login(parsed.data.password);

    if (!session) {
      db.logError(
        '/api/admin/login',
        'AUTH_FAILED',
        'Invalid administrator login attempt.',
      );

      res.status(401).json({
        error: {
          code: 'INVALID_CREDENTIALS',
          message: 'Incorrect administrator password.',
        },
      });

      return;
    }

    res.json({
      token: session.token,
      expires_at: session.expiresAt,
    });
  });

  // ADMIN LOGOUT
  app.post(
    '/api/admin/logout',
    auth.requireAdmin,
    (req: Request, res: Response) => {
      const rawToken = (req.headers.authorization ?? '')
        .slice('Bearer '.length)
        .trim();

      auth.logout(rawToken);

      res.json({ ok: true });
    },
  );

  // ADMIN OVERVIEW
  app.get(
    '/api/admin/overview',
    auth.requireAdmin,
    async (_req: Request, res: Response) => {
      const inventory = artifacts.getInventory();
      const bridgeUrl = resolvePythonBridgeUrl();
      const bridgeStatus = await probePythonBridge(bridgeUrl);

      res.json({
        health: {
          status: 'ok',
          uptime_seconds: Math.round(process.uptime()),
          node_version: process.version,
          database_status: 'connected',
        },
        python_bridge: {
          configured_url: bridgeUrl || null,
          reachable: bridgeStatus.reachable,
          model_ready: bridgeStatus.modelReady,
        },
        artifacts: inventory,
        config: db.getConfig(),
        analysis_counts: db.getAnalysisCounts(),
        recent_analyses: db.getRecentAnalysisLogs(25),
        recent_errors: db.getRecentErrorLogs(25),
        privacy_policy: {
          retain_uploaded_images: false,
          storage_mode:
            'In-memory transient buffer discarded after request completion',
          logged_fields:
            'SHA-256 hash, dimensions, file size, model version, and numeric summary only',
        },
      });
    },
  );

  // ADMIN CONFIGURATION
  const UpdateConfigSchema = z.object({
    max_upload_mb: z.number().min(1).max(10).optional(),
    duplicate_window_seconds: z.number().min(2).max(60).optional(),
    python_api_url: z.string().max(200).optional(),
  });

  app.patch(
    '/api/admin/config',
    auth.requireAdmin,
    (req: Request, res: Response) => {
      const parsed = UpdateConfigSchema.safeParse(req.body);

      if (!parsed.success) {
        res.status(400).json({
          error: {
            code: 'INVALID_CONFIG',
            message: 'Configuration values are outside allowed bounds.',
          },
        });

        return;
      }

      if (
        parsed.data.python_api_url &&
        parsed.data.python_api_url.trim().length > 0 &&
        !isAllowedPythonInferenceUrl(
          parsed.data.python_api_url.trim(),
        )
      ) {
        res.status(400).json({
          error: {
            code: 'INVALID_BRIDGE_URL',
            message:
              'Python FastAPI URL must point to localhost or 127.0.0.1.',
          },
        });

        return;
      }

      const updated = db.updateConfig(parsed.data);

      res.json({ config: updated });
    },
  );

  // ADMIN ARTIFACT UPLOAD
  app.post(
    '/api/admin/artifacts/:kind',
    auth.requireAdmin,
    (req: Request, res: Response) => {
      const kind = req.params.kind as ArtifactKind;

      if (!(kind in ARTIFACT_FILE_MAP)) {
        res.status(400).json({
          error: {
            code: 'UNKNOWN_ARTIFACT_KIND',
            message: `Supported artifact types: ${Object.keys(ARTIFACT_FILE_MAP).join(', ')}.`,
          },
        });

        return;
      }

      try {
        const saved = artifacts.saveValidatedArtifact(
          kind,
          req.body,
        );

        res.status(201).json({
          ...saved,
          inventory: artifacts.getInventory(),
        });
      } catch (err) {
        const message =
          err instanceof Error
            ? err.message
            : 'Invalid artifact JSON payload.';

        db.logError(
          `/api/admin/artifacts/${kind}`,
          'ARTIFACT_VALIDATION_ERROR',
          message,
        );

        res.status(400).json({
          error: {
            code: 'ARTIFACT_VALIDATION_ERROR',
            message,
          },
        });
      }
    },
  );

  // ADMIN ARTIFACT DELETE
  app.delete(
    '/api/admin/artifacts/:kind',
    auth.requireAdmin,
    (req: Request, res: Response) => {
      const kind = req.params.kind as ArtifactKind;

      if (!(kind in ARTIFACT_FILE_MAP)) {
        res.status(400).json({
          error: {
            code: 'UNKNOWN_ARTIFACT_KIND',
            message: 'Unknown artifact type.',
          },
        });

        return;
      }

      const removed = artifacts.deleteArtifact(kind);

      res.json({
        removed,
        inventory: artifacts.getInventory(),
      });
    },
  );

  return { app, db, artifacts };
}

async function startServer(): Promise<void> {
  const { app } = createApp();

  const isProd = process.env.NODE_ENV === 'production';
  const port = Number(process.env.PORT ?? 3000);

  if (!isProd) {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });

    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve('dist');

    app.use(express.static(distDir));

    app.get('*', (_req: Request, res: Response) => {
      const indexPath = path.join(distDir, 'index.html');

      if (fs.existsSync(indexPath)) {
        res.sendFile(indexPath);
      } else {
        res.status(404).send(
          'Build output not found. Run npm run build first.',
        );
      }
    });
  }

  app.listen(port, '0.0.0.0', () => {
    console.log(
      `AI Skin Lesion Analysis System running on http://localhost:${port}`,
    );
  });
}

const isDirectRun =
  process.argv[1] &&
  path.resolve(process.argv[1]) === path.resolve('server.ts');

if (isDirectRun) {
  startServer().catch((err) => {
    console.error('Failed to start server:', err);
    process.exit(1);
  });
}
