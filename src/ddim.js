/**
 * Pure JavaScript DDIM scheduler, seeded Gaussian RNG, canvas renderer,
 * and numerical alignment utilities matching the PyTorch training/sampling setup:
 *   - Linear beta schedule: T = 1000, beta_start = 1e-4, beta_end = 0.02
 *   - Data range: [-1, 1]
 *   - Timestep convention: 0-indexed [0, T - 1]
 *   - Deterministic DDIM: eta = 0.0, clip_x0 = true
 */

export const TIMESTEPS = 1000;
export const BETA_START = 1e-4;
export const BETA_END = 0.02;
export const IMAGE_SIZE = 28;
export const IMAGE_PIXELS = IMAGE_SIZE * IMAGE_SIZE;

/**
 * Round-half-to-even to match torch.round() exactly.
 */
function roundToEven(value) {
  const floor = Math.floor(value);
  const diff = value - floor;
  if (diff > 0.5) return floor + 1;
  if (diff < 0.5) return floor;
  return floor % 2 === 0 ? floor : floor + 1;
}

/**
 * Precompute float32 linear beta schedule and cumulative alpha_bar_t.
 */
export function createLinearSchedule(
  timesteps = TIMESTEPS,
  betaStart = BETA_START,
  betaEnd = BETA_END
) {
  const betas = new Float32Array(timesteps);
  const alphas = new Float32Array(timesteps);
  const alphasCumprod = new Float32Array(timesteps);

  let prod = 1.0;
  for (let i = 0; i < timesteps; i++) {
    const beta = Math.fround(
      betaStart + ((betaEnd - betaStart) * i) / (timesteps - 1)
    );
    const alpha = Math.fround(1.0 - beta);
    prod = Math.fround(prod * alpha);
    betas[i] = beta;
    alphas[i] = alpha;
    alphasCumprod[i] = prod;
  }

  return { timesteps, betaStart, betaEnd, betas, alphas, alphasCumprod };
}

/**
 * Construct descending 0-indexed DDIM timestep sequence matching:
 *   reversed(torch.linspace(0, T - 1, num_steps).round().long().tolist())
 */
export function makeDdimTimesteps(numSteps, timesteps = TIMESTEPS) {
  if (numSteps < 1 || numSteps > timesteps) {
    throw new Error(`numSteps must be in [1, ${timesteps}], got ${numSteps}`);
  }
  if (numSteps === timesteps) {
    const seq = new Array(timesteps);
    for (let i = 0; i < timesteps; i++) {
      seq[i] = timesteps - 1 - i;
    }
    return seq;
  }
  const asc = new Array(numSteps);
  for (let i = 0; i < numSteps; i++) {
    const raw = ((timesteps - 1) * i) / (numSteps - 1);
    asc[i] = roundToEven(raw);
  }
  return asc.reverse();
}

/**
 * Deterministic PRNG (Mulberry32) for reproducible browser-side seeds.
 */
export function createMulberry32(seed) {
  let state = seed >>> 0;
  return function nextUniform() {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Generate standard normal N(0, 1) float32 tensor using Box-Muller transform.
 */
export function generateSeededGaussianNoise(length, seed) {
  const rand = createMulberry32(seed);
  const out = new Float32Array(length);
  for (let i = 0; i < length; i += 2) {
    let u1 = rand();
    while (u1 <= 1e-12) u1 = rand();
    const u2 = rand();
    const mag = Math.sqrt(-2.0 * Math.log(u1));
    const theta = 2.0 * Math.PI * u2;
    out[i] = Math.fround(mag * Math.cos(theta));
    if (i + 1 < length) {
      out[i + 1] = Math.fround(mag * Math.sin(theta));
    }
  }
  return out;
}

/**
 * Deterministic DDIM sampling loop (eta = 0.0, clip_x0 = true).
 *
 * @param {object} params
 * @param {function(Float32Array, number, number|null, number): Promise<Float32Array>} params.predictNoise
 * @param {Float32Array} params.xT - Initial noise of length batchSize * 784
 * @param {number} params.batchSize
 * @param {number[]} params.timesteps - Descending 0-indexed timesteps
 * @param {object} params.schedule - Output from createLinearSchedule()
 * @param {number|null} [params.label=null] - Digit 0..9 for conditional mode, null for unconditional
 * @param {boolean} [params.clipX0=true]
 * @param {function(object): void} [params.onProgress]
 * @returns {Promise<{ x0: Float32Array, stepTimingsMs: number[], totalMs: number }>}
 */
export async function runDdimSampling({
  predictNoise,
  xT,
  batchSize = 1,
  timesteps,
  schedule,
  label = null,
  clipX0 = true,
  onProgress = null,
}) {
  const { alphasCumprod } = schedule;
  const totalLen = xT.length;
  let x = new Float32Array(xT);
  const stepTimingsMs = [];
  const tStartAll = performance.now();

  for (let stepIdx = 0; stepIdx < timesteps.length; stepIdx++) {
    const tCurr = timesteps[stepIdx];
    const tPrev = stepIdx + 1 < timesteps.length ? timesteps[stepIdx + 1] : -1;

    const tStepStart = performance.now();
    const predNoise = await predictNoise(x, tCurr, label, batchSize);
    const tStepEnd = performance.now();
    stepTimingsMs.push(tStepEnd - tStepStart);

    const abCurr = alphasCumprod[tCurr];
    const abPrev = tPrev >= 0 ? alphasCumprod[tPrev] : 1.0;

    const sqrtAbCurr = Math.sqrt(abCurr);
    const sqrtOneMinusAbCurr = Math.sqrt(1.0 - abCurr);
    const sqrtAbPrev = Math.sqrt(abPrev);
    const sqrtOneMinusAbPrev = Math.sqrt(Math.max(1.0 - abPrev, 0.0));

    const xNext = new Float32Array(totalLen);
    const predX0Preview = new Float32Array(totalLen);

    for (let i = 0; i < totalLen; i++) {
      let predX0 = (x[i] - sqrtOneMinusAbCurr * predNoise[i]) / sqrtAbCurr;
      if (clipX0) {
        if (predX0 > 1.0) predX0 = 1.0;
        else if (predX0 < -1.0) predX0 = -1.0;
      }
      predX0Preview[i] = predX0;

      if (tPrev < 0) {
        xNext[i] = predX0;
      } else {
        xNext[i] = sqrtAbPrev * predX0 + sqrtOneMinusAbPrev * predNoise[i];
      }
    }

    x = xNext;

    if (onProgress) {
      onProgress({
        step: stepIdx + 1,
        totalSteps: timesteps.length,
        tCurr,
        tPrev,
        stepMs: tStepEnd - tStepStart,
        currentX: x,
        predX0: predX0Preview,
      });
    }
  }

  return {
    x0: x,
    stepTimingsMs,
    totalMs: performance.now() - tStartAll,
  };
}

/**
 * Convert a [-1, 1] float32 image (784 elements) into uint8 grayscale [0, 255].
 */
export function tensorToUint8(tensor, offset = 0) {
  const out = new Uint8Array(IMAGE_PIXELS);
  for (let i = 0; i < IMAGE_PIXELS; i++) {
    let v = tensor[offset + i];
    if (v > 1.0) v = 1.0;
    else if (v < -1.0) v = -1.0;
    out[i] = Math.round((v + 1.0) * 0.5 * 255.0);
  }
  return out;
}

/**
 * Render a 28x28 [-1, 1] tensor onto a Canvas (28x28 native buffer; CSS scales it).
 */
export function renderTensorToCanvas(canvas, tensor, offset = 0) {
  canvas.width = IMAGE_SIZE;
  canvas.height = IMAGE_SIZE;
  const ctx = canvas.getContext("2d");
  const imgData = ctx.createImageData(IMAGE_SIZE, IMAGE_SIZE);
  const gray = tensorToUint8(tensor, offset);

  for (let i = 0; i < IMAGE_PIXELS; i++) {
    const g = gray[i];
    const p = i * 4;
    imgData.data[p] = g;
    imgData.data[p + 1] = g;
    imgData.data[p + 2] = g;
    imgData.data[p + 3] = 255;
  }
  ctx.putImageData(imgData, 0, 0);
}

/**
 * Render amplified absolute difference heatmap between two 28x28 tensors.
 */
export function renderDiffHeatmapToCanvas(canvas, refTensor, predTensor, gain = 2000) {
  canvas.width = IMAGE_SIZE;
  canvas.height = IMAGE_SIZE;
  const ctx = canvas.getContext("2d");
  const imgData = ctx.createImageData(IMAGE_SIZE, IMAGE_SIZE);

  for (let i = 0; i < IMAGE_PIXELS; i++) {
    const diff = Math.abs(refTensor[i] - predTensor[i]);
    const scaled = Math.min(255, Math.round(diff * gain * 255));
    const p = i * 4;
    // Dark navy -> warm orange/red heatmap
    imgData.data[p] = Math.min(255, 18 + scaled);
    imgData.data[p + 1] = Math.min(255, 24 + Math.round(scaled * 0.45));
    imgData.data[p + 2] = Math.max(0, 48 - Math.round(scaled * 0.2));
    imgData.data[p + 3] = 255;
  }
  ctx.putImageData(imgData, 0, 0);
}

/**
 * Compute MAE, MaxAE, RMSE and 8-bit pixel diff statistics between two Float32Arrays.
 */
export function computeAlignmentMetrics(ref, pred, includePixelDiff = false) {
  if (ref.length !== pred.length) {
    throw new Error(`Length mismatch: ref=${ref.length}, pred=${pred.length}`);
  }
  let sumAbs = 0;
  let maxAbs = 0;
  let sumSq = 0;

  for (let i = 0; i < ref.length; i++) {
    const d = Math.abs(ref[i] - pred[i]);
    sumAbs += d;
    if (d > maxAbs) maxAbs = d;
    sumSq += d * d;
  }

  const metrics = {
    mae: sumAbs / ref.length,
    maxAbsErr: maxAbs,
    rmse: Math.sqrt(sumSq / ref.length),
  };

  if (includePixelDiff && ref.length === IMAGE_PIXELS) {
    const refU8 = tensorToUint8(ref);
    const predU8 = tensorToUint8(pred);
    let maxPix = 0;
    let sumPix = 0;
    let exact = 0;
    for (let i = 0; i < IMAGE_PIXELS; i++) {
      const pd = Math.abs(refU8[i] - predU8[i]);
      if (pd > maxPix) maxPix = pd;
      sumPix += pd;
      if (pd === 0) exact++;
    }
    metrics.maxPixelDiffU8 = maxPix;
    metrics.meanPixelDiffU8 = sumPix / IMAGE_PIXELS;
    metrics.exactMatchPixels = exact;
    metrics.totalPixels = IMAGE_PIXELS;
  }

  return metrics;
}

