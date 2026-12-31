/**
 * Pure JavaScript Latent DDIM (eta=0, clip_x0=false) + CFG scheduler,
 * seeded Gaussian RNG, and RGB [3, 32, 32] Canvas renderer for CIFAR-10 Task 8.
 */

export const TIMESTEPS = 1000;
export const DEFAULT_T_MAX = 979;
export const X0_CLAMP_LIMIT = 5.0;
export const BETA_START = 1e-4;
export const BETA_END = 0.02;
export const LATENT_C = 4;
export const LATENT_H = 16;
export const LATENT_W = 16;
export const LATENT_ELEMS = LATENT_C * LATENT_H * LATENT_W; // 1024
export const IMG_SIZE = 32;
export const NULL_CLASS_ID = 10;

export const CIFAR10_CLASSES = [
  { id: 0, zh: "飞机", en: "airplane" },
  { id: 1, zh: "汽车", en: "automobile" },
  { id: 2, zh: "鸟", en: "bird" },
  { id: 3, zh: "猫", en: "cat" },
  { id: 4, zh: "鹿", en: "deer" },
  { id: 5, zh: "狗", en: "dog" },
  { id: 6, zh: "青蛙", en: "frog" },
  { id: 7, zh: "马", en: "horse" },
  { id: 8, zh: "船", en: "ship" },
  { id: 9, zh: "卡车", en: "truck" },
];

function roundToEven(value) {
  const floor = Math.floor(value);
  const diff = value - floor;
  if (diff > 0.5) return floor + 1;
  if (diff < 0.5) return floor;
  return floor % 2 === 0 ? floor : floor + 1;
}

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

export function createCosineSchedule(timesteps = TIMESTEPS, s = 0.008) {
  const steps = timesteps + 1;
  const f = new Float64Array(steps);
  for (let i = 0; i < steps; i++) {
    const val = Math.cos(((i / timesteps + s) / (1.0 + s)) * Math.PI * 0.5);
    f[i] = val * val;
  }
  const betas = new Float32Array(timesteps);
  const alphas = new Float32Array(timesteps);
  const alphasCumprod = new Float32Array(timesteps);

  let prod = 1.0;
  for (let i = 0; i < timesteps; i++) {
    const rawBeta = 1.0 - f[i + 1] / f[i];
    const beta = Math.fround(Math.min(0.999, Math.max(1e-5, rawBeta)));
    const alpha = Math.fround(1.0 - beta);
    prod = Math.fround(prod * alpha);
    betas[i] = beta;
    alphas[i] = alpha;
    alphasCumprod[i] = prod;
  }
  return { timesteps, schedule: "cosine", s, betas, alphas, alphasCumprod };
}

export function makeDdimTimesteps(numSteps, tMax = DEFAULT_T_MAX) {
  if (numSteps < 1 || numSteps > tMax + 1) {
    throw new Error(`numSteps must be in [1, ${tMax + 1}], got ${numSteps}`);
  }
  if (numSteps === 1) {
    return [tMax];
  }
  if (numSteps === tMax + 1) {
    const seq = new Array(tMax + 1);
    for (let i = 0; i <= tMax; i++) seq[i] = tMax - i;
    return seq;
  }
  const asc = new Array(numSteps);
  for (let i = 0; i < numSteps; i++) {
    asc[i] = roundToEven((tMax * i) / (numSteps - 1));
  }
  return asc.reverse();
}

export function createMulberry32(seed) {
  let state = seed >>> 0;
  return function nextUniform() {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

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
 * Deterministic Latent DDIM sampling loop with Classifier-Free Guidance:
 *   eps_cfg = eps_uncond + s * (eps_cond - eps_uncond)
 *   clip_x0 = false (latent space)
 */
export async function runLatentCfgDdim({
  runner,
  xT,
  timesteps,
  schedule,
  classId,
  cfgScale,
  x0Clamp = X0_CLAMP_LIMIT,
  onStep = null,
}) {
  let x = new Float32Array(xT);
  const totalSteps = timesteps.length;

  for (let idx = 0; idx < totalSteps; idx++) {
    const t = timesteps[idx];
    const prevT = idx + 1 < totalSteps ? timesteps[idx + 1] : -1;

    let eps;
    if (cfgScale === 0) {
      eps = await runner.predictNoiseSingle(x, t, NULL_CLASS_ID);
    } else if (cfgScale === 1) {
      eps = await runner.predictNoiseSingle(x, t, classId);
    } else {
      const { epsCond, epsUncond } = await runner.predictNoiseCfgPair(
        x,
        t,
        classId,
        NULL_CLASS_ID
      );
      eps = new Float32Array(LATENT_ELEMS);
      for (let i = 0; i < LATENT_ELEMS; i++) {
        eps[i] = epsUncond[i] + cfgScale * (epsCond[i] - epsUncond[i]);
      }
    }

    const alphaBarT = schedule.alphasCumprod[t];
    const sqrtAlphaBarT = Math.sqrt(alphaBarT);
    const sqrtOneMinusAlphaBarT = Math.sqrt(1.0 - alphaBarT);

    const alphaBarPrev = prevT >= 0 ? schedule.alphasCumprod[prevT] : 1.0;
    const sqrtAlphaBarPrev = Math.sqrt(alphaBarPrev);
    const dirCoef = Math.sqrt(Math.max(1.0 - alphaBarPrev, 0.0));

    const xNext = new Float32Array(LATENT_ELEMS);
    for (let i = 0; i < LATENT_ELEMS; i++) {
      let x0Pred = (x[i] - sqrtOneMinusAlphaBarT * eps[i]) / sqrtAlphaBarT;
      if (x0Clamp !== null && x0Clamp !== undefined) {
        x0Pred = Math.max(-x0Clamp, Math.min(x0Clamp, x0Pred));
      }
      xNext[i] = sqrtAlphaBarPrev * x0Pred + dirCoef * eps[i];
    }
    x = xNext;

    if (onStep) {
      await onStep({ stepIndex: idx, totalSteps, t, prevT });
    }
  }
  return x;
}

/**
 * Render CHW RGB float32 tensor in [-1, 1] (length 3*32*32) to a Canvas.
 */
export function renderRgbTensorToCanvas(chwData, canvas) {
  canvas.width = IMG_SIZE;
  canvas.height = IMG_SIZE;
  const ctx = canvas.getContext("2d");
  const imgData = ctx.createImageData(IMG_SIZE, IMG_SIZE);
  const pixels = imgData.data;
  const hw = IMG_SIZE * IMG_SIZE;

  for (let i = 0; i < hw; i++) {
    const r = Math.min(255, Math.max(0, Math.round(((chwData[i] + 1.0) * 0.5) * 255.0)));
    const g = Math.min(255, Math.max(0, Math.round(((chwData[hw + i] + 1.0) * 0.5) * 255.0)));
    const b = Math.min(255, Math.max(0, Math.round(((chwData[2 * hw + i] + 1.0) * 0.5) * 255.0)));
    const p = i * 4;
    pixels[p] = r;
    pixels[p + 1] = g;
    pixels[p + 2] = b;
    pixels[p + 3] = 255;
  }
  ctx.putImageData(imgData, 0, 0);
}

export function computeErrorStats(actual, reference) {
  let sumAbs = 0.0;
  let maxAbs = 0.0;
  let sumSq = 0.0;
  for (let i = 0; i < actual.length; i++) {
    const d = Math.abs(actual[i] - reference[i]);
    sumAbs += d;
    if (d > maxAbs) maxAbs = d;
    sumSq += d * d;
  }
  return {
    mae: sumAbs / actual.length,
    maxAe: maxAbs,
    rmse: Math.sqrt(sumSq / actual.length),
  };
}
