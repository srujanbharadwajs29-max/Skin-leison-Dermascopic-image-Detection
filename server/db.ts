import fs from 'node:fs';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';

export interface AnalysisLogRow {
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
}

export interface ErrorLogRow {
  id: number;
  created_at: string;
  route: string;
  error_code: string;
  message: string;
}

export interface AppConfig {
  max_upload_mb: number;
  duplicate_window_seconds: number;
  retain_uploaded_images: boolean;
  segmentation_enabled: boolean;
  python_api_url: string;
}

const DEFAULT_CONFIG: AppConfig = {
  max_upload_mb: 10,
  duplicate_window_seconds: 8,
  retain_uploaded_images: false,
  segmentation_enabled: false,
  python_api_url: '',
};

export class ResearchDatabase {
  private readonly db: DatabaseSync;

  constructor(dbPath: string) {
    if (dbPath !== ':memory:') {
      fs.mkdirSync(path.dirname(dbPath), { recursive: true });
    }
    this.db = new DatabaseSync(dbPath);
    this.initSchema();
  }

  private initSchema(): void {
    this.db.exec(`
      CREATE TABLE IF NOT EXISTS admin_credentials (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        password_hash TEXT NOT NULL,
        password_salt TEXT NOT NULL,
        claimed_at TEXT NOT NULL
      );

      CREATE TABLE IF NOT EXISTS admin_sessions (
        token_hash TEXT PRIMARY KEY,
        created_at TEXT NOT NULL,
        expires_at TEXT NOT NULL
      );

      CREATE TABLE IF NOT EXISTS analysis_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        request_hash TEXT NOT NULL,
        created_at TEXT NOT NULL,
        file_ext TEXT,
        file_size_bytes INTEGER,
        image_width INTEGER,
        image_height INTEGER,
        status TEXT NOT NULL,
        predicted_class TEXT,
        raw_confidence REAL,
        calibrated_confidence REAL,
        inference_time_ms REAL,
        model_version TEXT,
        error_code TEXT
      );

      CREATE TABLE IF NOT EXISTS error_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL,
        route TEXT NOT NULL,
        error_code TEXT NOT NULL,
        message TEXT NOT NULL
      );

      CREATE TABLE IF NOT EXISTS app_config (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL,
        updated_at TEXT NOT NULL
      );
    `);
  }

  getAdminCredential(): { password_hash: string; password_salt: string; claimed_at: string } | null {
    const stmt = this.db.prepare(
      'SELECT password_hash, password_salt, claimed_at FROM admin_credentials WHERE id = 1'
    );
    const row = stmt.get() as
      | { password_hash: string; password_salt: string; claimed_at: string }
      | undefined;
    return row ?? null;
  }

  claimAdminCredential(passwordHash: string, passwordSalt: string): boolean {
    const stmt = this.db.prepare(
      'INSERT OR IGNORE INTO admin_credentials (id, password_hash, password_salt, claimed_at) VALUES (1, ?, ?, ?)'
    );
    const result = stmt.run(passwordHash, passwordSalt, new Date().toISOString());
    return Number(result.changes) > 0;
  }

  createSession(tokenHash: string, expiresAtIso: string): void {
    this.purgeExpiredSessions();
    const stmt = this.db.prepare(
      'INSERT INTO admin_sessions (token_hash, created_at, expires_at) VALUES (?, ?, ?)'
    );
    stmt.run(tokenHash, new Date().toISOString(), expiresAtIso);
  }

  hasValidSession(tokenHash: string): boolean {
    const stmt = this.db.prepare(
      'SELECT expires_at FROM admin_sessions WHERE token_hash = ?'
    );
    const row = stmt.get(tokenHash) as { expires_at: string } | undefined;
    if (!row) return false;
    if (Date.parse(row.expires_at) <= Date.now()) {
      this.deleteSession(tokenHash);
      return false;
    }
    return true;
  }

  deleteSession(tokenHash: string): void {
    const stmt = this.db.prepare('DELETE FROM admin_sessions WHERE token_hash = ?');
    stmt.run(tokenHash);
  }

  purgeExpiredSessions(): void {
    const stmt = this.db.prepare('DELETE FROM admin_sessions WHERE expires_at <= ?');
    stmt.run(new Date().toISOString());
  }

  logAnalysis(entry: Omit<AnalysisLogRow, 'id' | 'created_at'>): number {
    const stmt = this.db.prepare(`
      INSERT INTO analysis_logs (
        request_hash, created_at, file_ext, file_size_bytes, image_width, image_height,
        status, predicted_class, raw_confidence, calibrated_confidence,
        inference_time_ms, model_version, error_code
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    `);
    const res = stmt.run(
      entry.request_hash,
      new Date().toISOString(),
      entry.file_ext,
      entry.file_size_bytes,
      entry.image_width,
      entry.image_height,
      entry.status,
      entry.predicted_class,
      entry.raw_confidence,
      entry.calibrated_confidence,
      entry.inference_time_ms,
      entry.model_version,
      entry.error_code
    );
    return Number(res.lastInsertRowid);
  }

  getRecentAnalysisLogs(limit = 30): AnalysisLogRow[] {
    const stmt = this.db.prepare(
      'SELECT * FROM analysis_logs ORDER BY id DESC LIMIT ?'
    );
    return stmt.all(limit) as unknown as AnalysisLogRow[];
  }

  getAnalysisCounts(): { total: number; completed: number; errors: number } {
    const totalRow = this.db.prepare('SELECT COUNT(*) as c FROM analysis_logs').get() as {
      c: number;
    };
    const completedRow = this.db
      .prepare("SELECT COUNT(*) as c FROM analysis_logs WHERE status = 'completed'")
      .get() as { c: number };
    const errorRow = this.db
      .prepare("SELECT COUNT(*) as c FROM analysis_logs WHERE status != 'completed'")
      .get() as { c: number };
    return {
      total: Number(totalRow.c),
      completed: Number(completedRow.c),
      errors: Number(errorRow.c),
    };
  }

  logError(route: string, errorCode: string, message: string): void {
    const safeMessage = message.slice(0, 300);
    const stmt = this.db.prepare(
      'INSERT INTO error_logs (created_at, route, error_code, message) VALUES (?, ?, ?, ?)'
    );
    stmt.run(new Date().toISOString(), route, errorCode, safeMessage);
  }

  getRecentErrorLogs(limit = 30): ErrorLogRow[] {
    const stmt = this.db.prepare('SELECT * FROM error_logs ORDER BY id DESC LIMIT ?');
    return stmt.all(limit) as unknown as ErrorLogRow[];
  }

  getConfig(): AppConfig {
    const stmt = this.db.prepare('SELECT key, value FROM app_config');
    const rows = stmt.all() as unknown as Array<{ key: string; value: string }>;
    const merged: AppConfig = { ...DEFAULT_CONFIG };
    for (const row of rows) {
      if (row.key === 'max_upload_mb') {
        const parsed = Number(row.value);
        if (Number.isFinite(parsed) && parsed >= 1 && parsed <= 10) {
          merged.max_upload_mb = parsed;
        }
      } else if (row.key === 'duplicate_window_seconds') {
        const parsed = Number(row.value);
        if (Number.isFinite(parsed) && parsed >= 2 && parsed <= 60) {
          merged.duplicate_window_seconds = parsed;
        }
      } else if (row.key === 'python_api_url') {
        merged.python_api_url = row.value;
      }
    }
    // Privacy & scientific honesty invariants: medical images are never persisted by default,
    // and segmentation remains disabled unless annotated masks and a trained U-Net are present.
    merged.retain_uploaded_images = false;
    merged.segmentation_enabled = false;
    return merged;
  }

  updateConfig(partial: Partial<Pick<AppConfig, 'max_upload_mb' | 'duplicate_window_seconds' | 'python_api_url'>>): AppConfig {
    const upsert = this.db.prepare(
      'INSERT INTO app_config (key, value, updated_at) VALUES (?, ?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at'
    );
    const now = new Date().toISOString();
    if (partial.max_upload_mb !== undefined) {
      upsert.run('max_upload_mb', String(partial.max_upload_mb), now);
    }
    if (partial.duplicate_window_seconds !== undefined) {
      upsert.run('duplicate_window_seconds', String(partial.duplicate_window_seconds), now);
    }
    if (partial.python_api_url !== undefined) {
      upsert.run('python_api_url', partial.python_api_url.trim(), now);
    }
    return this.getConfig();
  }

  close(): void {
    this.db.close();
  }
}
