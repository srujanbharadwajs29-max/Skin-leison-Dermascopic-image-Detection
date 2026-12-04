import crypto from 'node:crypto';
import type { NextFunction, Request, Response } from 'express';
import type { ResearchDatabase } from './db.ts';

const SESSION_DURATION_MS = 8 * 60 * 60 * 1000; // 8 hours

export function hashPassword(password: string, saltHex?: string): { hash: string; salt: string } {
  const salt = saltHex ?? crypto.randomBytes(16).toString('hex');
  const derived = crypto.scryptSync(password, salt, 64).toString('hex');
  return { hash: derived, salt };
}

export function verifyPassword(password: string, storedHash: string, storedSalt: string): boolean {
  const { hash } = hashPassword(password, storedSalt);
  const a = Buffer.from(hash, 'hex');
  const b = Buffer.from(storedHash, 'hex');
  if (a.length !== b.length) return false;
  return crypto.timingSafeEqual(a, b);
}

export function verifyConstantTimeSecret(provided: string, expected: string): boolean {
  const a = crypto.createHash('sha256').update(provided).digest();
  const b = crypto.createHash('sha256').update(expected).digest();
  return crypto.timingSafeEqual(a, b);
}

export function hashSessionToken(rawToken: string): string {
  return crypto.createHash('sha256').update(rawToken).digest('hex');
}

export interface AdminAuthService {
  getStatus: () => { mode: 'env_configured' | 'claimed' | 'unclaimed'; claimedAt: string | null };
  claimFirstRunPassword: (password: string) => { token: string; expiresAt: string };
  login: (password: string) => { token: string; expiresAt: string } | null;
  logout: (rawToken: string) => void;
  requireAdmin: (req: Request, res: Response, next: NextFunction) => void;
}

export function createAdminAuthService(db: ResearchDatabase): AdminAuthService {
  const getEnvPassword = (): string => (process.env.ADMIN_PASSWORD ?? '').trim();

  const issueSession = (): { token: string; expiresAt: string } => {
    const rawToken = crypto.randomBytes(32).toString('hex');
    const tokenHash = hashSessionToken(rawToken);
    const expiresAt = new Date(Date.now() + SESSION_DURATION_MS).toISOString();
    db.createSession(tokenHash, expiresAt);
    return { token: rawToken, expiresAt };
  };

  const getStatus = (): {
    mode: 'env_configured' | 'claimed' | 'unclaimed';
    claimedAt: string | null;
  } => {
    if (getEnvPassword().length > 0) {
      return { mode: 'env_configured', claimedAt: null };
    }
    const existing = db.getAdminCredential();
    if (existing) {
      return { mode: 'claimed', claimedAt: existing.claimed_at };
    }
    return { mode: 'unclaimed', claimedAt: null };
  };

  const claimFirstRunPassword = (password: string): { token: string; expiresAt: string } => {
    if (getEnvPassword().length > 0) {
      throw new Error('ENV_PASSWORD_ACTIVE');
    }
    if (password.length < 8) {
      throw new Error('PASSWORD_TOO_SHORT');
    }
    const { hash, salt } = hashPassword(password);
    const claimed = db.claimAdminCredential(hash, salt);
    if (!claimed) {
      throw new Error('ALREADY_CLAIMED');
    }
    return issueSession();
  };

  const login = (password: string): { token: string; expiresAt: string } | null => {
    const envPassword = getEnvPassword();
    if (envPassword.length > 0) {
      // Configured environment passcode always overrides any claimed fallback hash
      if (!verifyConstantTimeSecret(password, envPassword)) {
        return null;
      }
      return issueSession();
    }
    const stored = db.getAdminCredential();
    if (!stored) {
      return null;
    }
    if (!verifyPassword(password, stored.password_hash, stored.password_salt)) {
      return null;
    }
    return issueSession();
  };

  const logout = (rawToken: string): void => {
    if (!rawToken) return;
    db.deleteSession(hashSessionToken(rawToken));
  };

  const requireAdmin = (req: Request, res: Response, next: NextFunction): void => {
    const header = req.headers.authorization;
    if (!header || !header.startsWith('Bearer ')) {
      res.status(401).json({
        error: {
          code: 'UNAUTHORIZED',
          message: 'Administrator authentication is required.',
        },
      });
      return;
    }
    const rawToken = header.slice('Bearer '.length).trim();
    if (!rawToken || !db.hasValidSession(hashSessionToken(rawToken))) {
      res.status(401).json({
        error: {
          code: 'SESSION_EXPIRED',
          message: 'Administrator session is invalid or expired. Please sign in again.',
        },
      });
      return;
    }
    next();
  };

  return {
    getStatus,
    claimFirstRunPassword,
    login,
    logout,
    requireAdmin,
  };
}
