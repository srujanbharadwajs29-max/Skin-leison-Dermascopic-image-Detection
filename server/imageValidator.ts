import crypto from 'node:crypto';

export interface ValidatedImageMetadata {
  format: 'JPEG' | 'PNG' | 'WEBP';
  mimeType: 'image/jpeg' | 'image/png' | 'image/webp';
  width: number;
  height: number;
  sizeBytes: number;
  sha256: string;
}

export class ImageValidationError extends Error {
  readonly code: string;

  constructor(code: string, message: string) {
    super(message);
    this.code = code;
  }
}

const MIN_DIMENSION = 64;
const MAX_DIMENSION = 6000;

function parsePngDimensions(buf: Buffer): { width: number; height: number } | null {
  if (buf.length < 24) return null;
  // Signature: 89 50 4E 47 0D 0A 1A 0A, followed by IHDR chunk at byte 12
  if (buf.subarray(12, 16).toString('ascii') !== 'IHDR') return null;
  const width = buf.readUInt32BE(16);
  const height = buf.readUInt32BE(20);
  return { width, height };
}

function parseJpegDimensions(buf: Buffer): { width: number; height: number } | null {
  if (buf.length < 4 || buf[0] !== 0xff || buf[1] !== 0xd8) return null;
  let offset = 2;
  while (offset + 4 < buf.length) {
    if (buf[offset] !== 0xff) {
      offset += 1;
      continue;
    }
    while (offset < buf.length && buf[offset] === 0xff) {
      offset += 1;
    }
    if (offset >= buf.length) break;
    const marker = buf[offset];
    offset += 1;

    // Standalone markers without length
    if (marker === 0xd8 || marker === 0xd9 || (marker >= 0xd0 && marker <= 0xd7)) {
      continue;
    }
    if (offset + 2 > buf.length) break;
    const segmentLength = buf.readUInt16BE(offset);
    if (segmentLength < 2 || offset + segmentLength > buf.length) break;

    // Start Of Frame markers (SOF0..SOF3, SOF5..SOF7, SOF9..SOF11, SOF13..SOF15)
    const isSof =
      (marker >= 0xc0 && marker <= 0xc3) ||
      (marker >= 0xc5 && marker <= 0xc7) ||
      (marker >= 0xc9 && marker <= 0xcb) ||
      (marker >= 0xcd && marker <= 0xcf);
    if (isSof && offset + 7 < buf.length) {
      const height = buf.readUInt16BE(offset + 3);
      const width = buf.readUInt16BE(offset + 5);
      return { width, height };
    }
    offset += segmentLength;
  }
  return null;
}

function parseWebpDimensions(buf: Buffer): { width: number; height: number } | null {
  if (buf.length < 30) return null;
  const chunkHeader = buf.subarray(12, 16).toString('ascii');
  if (chunkHeader === 'VP8 ' && buf.length >= 30) {
    // Lossy VP8 bitstream
    const width = buf.readUInt16LE(26) & 0x3fff;
    const height = buf.readUInt16LE(28) & 0x3fff;
    return { width, height };
  }
  if (chunkHeader === 'VP8L' && buf.length >= 25) {
    const bits = buf.readUInt32LE(21);
    const width = (bits & 0x3fff) + 1;
    const height = ((bits >> 14) & 0x3fff) + 1;
    return { width, height };
  }
  if (chunkHeader === 'VP8X' && buf.length >= 30) {
    const width = 1 + (buf[24] | (buf[25] << 8) | (buf[26] << 16));
    const height = 1 + (buf[27] | (buf[28] << 8) | (buf[29] << 16));
    return { width, height };
  }
  return null;
}

export function validateDermoscopicImageBuffer(
  buffer: Buffer,
  maxBytes: number
): ValidatedImageMetadata {
  if (!buffer || buffer.length === 0) {
    throw new ImageValidationError('EMPTY_FILE', 'Uploaded file is empty.');
  }
  if (buffer.length > maxBytes) {
    const maxMb = (maxBytes / (1024 * 1024)).toFixed(1);
    throw new ImageValidationError(
      'FILE_TOO_LARGE',
      `File exceeds the maximum permitted size of ${maxMb} MB.`
    );
  }

  let format: 'JPEG' | 'PNG' | 'WEBP' | null = null;
  let mimeType: 'image/jpeg' | 'image/png' | 'image/webp' | null = null;
  let dims: { width: number; height: number } | null = null;

  // Verify true file magic bytes rather than trusting extension or HTTP Content-Type
  if (
    buffer.length >= 8 &&
    buffer[0] === 0x89 &&
    buffer[1] === 0x50 &&
    buffer[2] === 0x4e &&
    buffer[3] === 0x47 &&
    buffer[4] === 0x0d &&
    buffer[5] === 0x0a &&
    buffer[6] === 0x1a &&
    buffer[7] === 0x0a
  ) {
    format = 'PNG';
    mimeType = 'image/png';
    dims = parsePngDimensions(buffer);
  } else if (buffer.length >= 3 && buffer[0] === 0xff && buffer[1] === 0xd8 && buffer[2] === 0xff) {
    format = 'JPEG';
    mimeType = 'image/jpeg';
    dims = parseJpegDimensions(buffer);
  } else if (
    buffer.length >= 12 &&
    buffer.subarray(0, 4).toString('ascii') === 'RIFF' &&
    buffer.subarray(8, 12).toString('ascii') === 'WEBP'
  ) {
    format = 'WEBP';
    mimeType = 'image/webp';
    dims = parseWebpDimensions(buffer);
  }

  if (!format || !mimeType) {
    throw new ImageValidationError(
      'UNSUPPORTED_FORMAT',
      'Unsupported file signature. Upload a valid JPEG, PNG, or WEBP dermoscopic image.'
    );
  }

  if (!dims || dims.width <= 0 || dims.height <= 0) {
    throw new ImageValidationError(
      'CORRUPTED_IMAGE',
      'Image header could not be safely decoded. File may be truncated or corrupted.'
    );
  }

  if (dims.width < MIN_DIMENSION || dims.height < MIN_DIMENSION) {
    throw new ImageValidationError(
      'RESOLUTION_TOO_LOW',
      `Image resolution (${dims.width}×${dims.height} px) is below the minimum ${MIN_DIMENSION}×${MIN_DIMENSION} px required for dermoscopic preprocessing.`
    );
  }

  if (dims.width > MAX_DIMENSION || dims.height > MAX_DIMENSION) {
    throw new ImageValidationError(
      'RESOLUTION_TOO_HIGH',
      `Image resolution (${dims.width}×${dims.height} px) exceeds the maximum ${MAX_DIMENSION}×${MAX_DIMENSION} px safety limit.`
    );
  }

  const sha256 = crypto.createHash('sha256').update(buffer).digest('hex');

  return {
    format,
    mimeType,
    width: dims.width,
    height: dims.height,
    sizeBytes: buffer.length,
    sha256,
  };
}
