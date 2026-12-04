import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import type { AddressInfo } from 'node:net';
import type { Server } from 'node:http';
import { createApp, type ServerContext } from '../server.ts';
import { HAM10000_CLASSES } from '../server/constants.ts';
import { validateDermoscopicImageBuffer, ImageValidationError } from '../server/imageValidator.ts';

/** Build a minimal syntactically valid PNG header with custom width & height for testing. */
function makeMinimalPng(width: number, height: number): Buffer {
  const buf = Buffer.alloc(33);
  // PNG signature
  Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]).copy(buf, 0);
  // IHDR length (13)
  buf.writeUInt32BE(13, 8);
  // Chunk type 'IHDR'
  buf.write('IHDR', 12, 'ascii');
  buf.writeUInt32BE(width, 16);
  buf.writeUInt32BE(height, 20);
  buf[24] = 8; // bit depth
  buf[25] = 2; // RGB color type
  return buf;
}

describe('Calibrated AI Skin Lesion Backend Integration Suite', () => {
  let tmpDir: string;
  let ctx: ServerContext;
  let server: Server;
  let baseUrl: string;
  let adminToken = '';

  before(async () => {
    tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'calibrated-skin-test-'));
    const artifactsDir = path.join(tmpDir, 'artifacts');
    fs.mkdirSync(artifactsDir, { recursive: true });
    ctx = createApp({ dbPath: ':memory:', artifactsDir });
    await new Promise<void>((resolve) => {
      server = ctx.app.listen(0, '127.0.0.1', () => {
        const addr = server.address() as AddressInfo;
        baseUrl = `http://127.0.0.1:${addr.port}`;
        resolve();
      });
    });
  });

  after(async () => {
    await new Promise<void>((resolve) => server.close(() => resolve()));
    ctx.db.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  });

  it('validates PNG magic bytes and rejects forged or low-resolution payloads', () => {
    const validPng = makeMinimalPng(256, 256);
    const meta = validateDermoscopicImageBuffer(validPng, 10 * 1024 * 1024);
    assert.equal(meta.format, 'PNG');
    assert.equal(meta.width, 256);
    assert.equal(meta.height, 256);

    assert.throws(
      () => validateDermoscopicImageBuffer(Buffer.from('not-an-image'), 1024 * 1024),
      (err: unknown) => err instanceof ImageValidationError && err.code === 'UNSUPPORTED_FORMAT'
    );

    assert.throws(
      () => validateDermoscopicImageBuffer(makeMinimalPng(32, 32), 1024 * 1024),
      (err: unknown) => err instanceof ImageValidationError && err.code === 'RESOLUTION_TOO_LOW'
    );
  });

  it('returns healthy status and canonical 7-class HAM10000 ordering', async () => {
    const healthRes = await fetch(`${baseUrl}/api/health`);
    assert.equal(healthRes.status, 200);
    const health = (await healthRes.json()) as { status: string; database: string };
    assert.equal(health.status, 'ok');
    assert.equal(health.database, 'connected');

    const modelRes = await fetch(`${baseUrl}/api/model-info`);
    assert.equal(modelRes.status, 200);
    const modelInfo = (await modelRes.json()) as { class_order: string[] };
    assert.deepEqual(modelInfo.class_order, [...HAM10000_CLASSES]);
  });

  it('reports evaluation results unavailable until real artifacts exist', async () => {
    const res = await fetch(`${baseUrl}/api/evaluation`);
    assert.equal(res.status, 200);
    const body = (await res.json()) as { available: boolean; message: string };
    assert.equal(body.available, false);
    assert.equal(body.message, 'Evaluation results are not available yet.');
  });

  it('validates uploaded images, refuses fabricated predictions, and guards duplicates', async () => {
    const pngBytes = makeMinimalPng(224, 224);
    const form1 = new FormData();
    form1.append('image', new Blob([new Uint8Array(pngBytes)], { type: 'image/png' }), 'lesion.png');

    const res1 = await fetch(`${baseUrl}/api/analyze`, { method: 'POST', body: form1 });
    assert.equal(res1.status, 503);
    const body1 = (await res1.json()) as {
      error: { code: string };
      validation: { passed: boolean; width: number; height: number; stored_on_server: boolean };
    };
    assert.equal(body1.error.code, 'MODEL_ARTIFACT_MISSING');
    assert.equal(body1.validation.passed, true);
    assert.equal(body1.validation.width, 224);
    assert.equal(body1.validation.stored_on_server, false);

    // Immediate identical resubmission should be blocked as duplicate
    const form2 = new FormData();
    form2.append('image', new Blob([new Uint8Array(pngBytes)], { type: 'image/png' }), 'lesion.png');
    const res2 = await fetch(`${baseUrl}/api/analyze`, { method: 'POST', body: form2 });
    assert.equal(res2.status, 429);
    const body2 = (await res2.json()) as { error: { code: string } };
    assert.equal(body2.error.code, 'DUPLICATE_SUBMISSION');
  });

  it('enforces admin auth bootstrap, login, SSRF guard on config, artifact import, and logout', async () => {
    // Unauthenticated access blocked
    const unauth = await fetch(`${baseUrl}/api/admin/overview`);
    assert.equal(unauth.status, 401);

    // First-run bootstrap claim succeeds once
    const bootRes = await fetch(`${baseUrl}/api/admin/bootstrap`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ password: 'ResearchPassword123!' }),
    });
    assert.equal(bootRes.status, 201);
    const bootData = (await bootRes.json()) as { token: string };
    assert.ok(bootData.token.length >= 32);

    // Second bootstrap attempt is atomically locked
    const bootAgain = await fetch(`${baseUrl}/api/admin/bootstrap`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ password: 'AnotherPassword123!' }),
    });
    assert.equal(bootAgain.status, 409);

    // Login with wrong password fails
    const badLogin = await fetch(`${baseUrl}/api/admin/login`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ password: 'WrongPassword!' }),
    });
    assert.equal(badLogin.status, 401);

    // Login with correct password succeeds
    const goodLogin = await fetch(`${baseUrl}/api/admin/login`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ password: 'ResearchPassword123!' }),
    });
    assert.equal(goodLogin.status, 200);
    const loginData = (await goodLogin.json()) as { token: string };
    adminToken = loginData.token;

    // Overview accessible with valid Bearer token
    const overviewRes = await fetch(`${baseUrl}/api/admin/overview`, {
      headers: { Authorization: `Bearer ${adminToken}` },
    });
    assert.equal(overviewRes.status, 200);
    const overview = (await overviewRes.json()) as { analysis_counts: { total: number } };
    assert.ok(overview.analysis_counts.total >= 1);

    // SSRF guard blocks non-loopback python_api_url
    const ssrfRes = await fetch(`${baseUrl}/api/admin/config`, {
      method: 'PATCH',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${adminToken}`,
      },
      body: JSON.stringify({ python_api_url: 'http://169.254.169.254/latest/meta-data' }),
    });
    assert.equal(ssrfRes.status, 400);

    // Valid calibration artifact JSON import passes Zod schema validation
    const calPayload = {
      method: 'Temperature Scaling (Validation NLL Minimization)',
      temperature: 1.42,
      fitted_on_split: 'val',
      validation_samples: 1500,
      nll_before: 0.72,
      nll_after: 0.61,
      ece_val_before: 0.089,
      ece_val_after: 0.031,
      model_version: 'efficientnet_b0-ham10000-v1',
      calibrated_at: new Date().toISOString(),
    };
    const importRes = await fetch(`${baseUrl}/api/admin/artifacts/calibration`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${adminToken}`,
      },
      body: JSON.stringify(calPayload),
    });
    assert.equal(importRes.status, 201);

    // Logout revokes token
    const logoutRes = await fetch(`${baseUrl}/api/admin/logout`, {
      method: 'POST',
      headers: { Authorization: `Bearer ${adminToken}` },
    });
    assert.equal(logoutRes.status, 200);

    const postLogout = await fetch(`${baseUrl}/api/admin/overview`, {
      headers: { Authorization: `Bearer ${adminToken}` },
    });
    assert.equal(postLogout.status, 401);
  });
});
