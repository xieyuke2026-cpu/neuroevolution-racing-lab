'use strict';

/* 神经进化赛车实验室 v1.0.0
   纯静态、无依赖。核心模拟与 UI 分离，Node 测试可直接 require 本文件。 */
const APP_VERSION = '1.0.0';
const STORAGE_PREFIX = 'neuro-racing-lab:v1:';
const TAU = Math.PI * 2;
const clamp = (value, min, max) => Math.max(min, Math.min(max, value));
const lerp = (a, b, t) => a + (b - a) * t;
const hypot = Math.hypot;
const isFiniteNumber = value => typeof value === 'number' && Number.isFinite(value);

function normalizeAngle(angle) {
  while (angle > Math.PI) angle -= TAU;
  while (angle < -Math.PI) angle += TAU;
  return angle;
}
function angleDifference(a, b) { return normalizeAngle(a - b); }
function seededRandom(seed) {
  let state = (Number(seed) >>> 0) || 1;
  return function random() {
    state += 0x6D2B79F5;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function gaussian(random) {
  let u = 0, v = 0;
  while (u === 0) u = random();
  while (v === 0) v = random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(TAU * v);
}
function deepClone(value) { return JSON.parse(JSON.stringify(value)); }

const DEFAULT_SETTINGS = Object.freeze({
  population: 40,
  sensorCount: 7,
  sensorFov: 150,
  sensorRange: 190,
  hiddenLayers: 2,
  hiddenNeurons: 10,
  mutationRate: 0.16,
  mutationStrength: 0.28,
  eliteCount: 4,
  generationSeconds: 26,
  checkpointSense: false,
  preset: 'balanced',
  weights: Object.freeze({
    progress: 1.0,
    lap: 260,
    speed: 0.55,
    clean: 0.35,
    drift: 7,
    collision: 90,
    reverse: 2.4,
    stuck: 18
  })
});

const PRESETS = Object.freeze({
  balanced: {
    label: '均衡竞速',
    note: '距离为主，兼顾速度与干净过弯。',
    weights: { progress: 1.0, lap: 260, speed: 0.55, clean: 0.35, drift: 7, collision: 90, reverse: 2.4, stuck: 18 }
  },
  drift: {
    label: '漂移训练',
    note: '奖励有速度的受控横滑；冰面赛道效果最明显。',
    weights: { progress: 0.82, lap: 180, speed: 0.35, clean: 0.08, drift: 34, collision: 70, reverse: 2.2, stuck: 16 }
  },
  speed: {
    label: '极速圈速',
    note: '强奖励圈速与平均速度，容忍更激进的走线。',
    weights: { progress: 1.15, lap: 520, speed: 1.35, clean: 0.12, drift: 3, collision: 65, reverse: 3.2, stuck: 24 }
  },
  steady: {
    label: '稳健完赛',
    note: '重罚撞墙与卡住，优先学会完整跑完。',
    weights: { progress: 0.95, lap: 340, speed: 0.28, clean: 1.15, drift: 2, collision: 190, reverse: 2.8, stuck: 30 }
  }
});

const BUILTIN_TRACKS = Object.freeze([
  {
    id: 'garden', name: '扭曲花园', width: 90, grip: 1.0, builtin: true,
    description: '连续左右弯，适合默认训练。',
    points: [[150,330],[255,155],[470,105],[650,190],[735,350],[655,505],[470,565],[300,520],[170,455]]
  },
  {
    id: 'ice', name: '寒冰溜冰场', width: 106, grip: 0.42, builtin: true,
    description: '低抓地宽弯，专练漂移。',
    points: [[145,350],[245,145],[520,105],[725,205],[760,405],[610,555],[350,575],[175,500]]
  },
  {
    id: 'oval', name: '极速椭圆', width: 100, grip: 1.08, builtin: true,
    description: '高速长弯，适合极速圈速。',
    points: [[150,340],[260,150],[560,115],[755,250],[735,455],[520,570],[255,545],[145,455]]
  },
  {
    id: 'hairpin', name: '发夹山路', width: 90, grip: 0.92, builtin: true,
    description: '窄路与急弯，考验传感器和刹车。',
    points: [[150,470],[205,270],[360,155],[565,165],[690,285],[650,430],[700,530],[470,590],[255,555]]
  }
]);

function catmullRom(p0, p1, p2, p3, t) {
  const t2 = t * t, t3 = t2 * t;
  return [
    0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3),
    0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3)
  ];
}

function buildTrack(trackDef) {
  const points = trackDef.points.map(p => [Number(p[0]), Number(p[1])]);
  const samplesPerSegment = 18;
  const center = [];
  for (let i = 0; i < points.length; i++) {
    const p0 = points[(i - 1 + points.length) % points.length];
    const p1 = points[i];
    const p2 = points[(i + 1) % points.length];
    const p3 = points[(i + 2) % points.length];
    for (let j = 0; j < samplesPerSegment; j++) {
      center.push(catmullRom(p0, p1, p2, p3, j / samplesPerSegment));
    }
  }
  const samples = [];
  let length = 0;
  for (let i = 0; i < center.length; i++) {
    const prev = center[(i - 1 + center.length) % center.length];
    const next = center[(i + 1) % center.length];
    const tangentAngle = Math.atan2(next[1] - prev[1], next[0] - prev[0]);
    if (i > 0) length += hypot(center[i][0] - center[i - 1][0], center[i][1] - center[i - 1][1]);
    samples.push({
      x: center[i][0], y: center[i][1], angle: tangentAngle,
      nx: -Math.sin(tangentAngle), ny: Math.cos(tangentAngle),
      distance: length
    });
  }
  const closing = hypot(center[0][0] - center[center.length - 1][0], center[0][1] - center[center.length - 1][1]);
  const totalLength = length + closing;
  const half = trackDef.width / 2;
  const inner = samples.map(s => [s.x + s.nx * half, s.y + s.ny * half]);
  const outer = samples.map(s => [s.x - s.nx * half, s.y - s.ny * half]);
  const boundarySegments = [];
  const stride = 3;
  for (const ring of [inner, outer]) {
    for (let i = 0; i < ring.length; i += stride) {
      const a = ring[i];
      const b = ring[(i + stride) % ring.length];
      boundarySegments.push({ x1: a[0], y1: a[1], x2: b[0], y2: b[1] });
    }
  }
  const all = inner.concat(outer);
  const bounds = {
    minX: Math.min(...all.map(p => p[0])), maxX: Math.max(...all.map(p => p[0])),
    minY: Math.min(...all.map(p => p[1])), maxY: Math.max(...all.map(p => p[1]))
  };
  return {
    ...deepClone(trackDef), points, samples, inner, outer, boundarySegments,
    length: totalLength, bounds
  };
}

function segmentsIntersect(a, b, c, d) {
  const orient = (p, q, r) => (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
  const o1 = orient(a, b, c), o2 = orient(a, b, d), o3 = orient(c, d, a), o4 = orient(c, d, b);
  return (o1 === 0 || o2 === 0 || o3 === 0 || o4 === 0)
    ? false
    : (o1 > 0) !== (o2 > 0) && (o3 > 0) !== (o4 > 0);
}

function validateTrackDefinition(track) {
  const errors = [];
  if (!track || typeof track !== 'object') return { ok: false, errors: ['赛道不是有效对象。'] };
  if (!Array.isArray(track.points) || track.points.length < 5 || track.points.length > 40) {
    errors.push('控制点数量必须在 5 到 40 之间。');
  } else {
    track.points.forEach((point, index) => {
      if (!Array.isArray(point) || point.length !== 2 || !point.every(isFiniteNumber)) {
        errors.push(`第 ${index + 1} 个控制点坐标无效。`);
      } else if (point[0] < -200 || point[0] > 1200 || point[1] < -200 || point[1] > 900) {
        errors.push(`第 ${index + 1} 个控制点超出编辑范围。`);
      }
    });
    for (let i = 0; i < track.points.length; i++) {
      const a = track.points[i], b = track.points[(i + 1) % track.points.length];
      if (Array.isArray(a) && Array.isArray(b) && hypot(b[0] - a[0], b[1] - a[1]) < 42) {
        errors.push('相邻控制点太近，容易形成尖弯。');
        break;
      }
    }
  }
  if (!isFiniteNumber(track.width) || track.width < 56 || track.width > 170) errors.push('赛道宽度必须在 56 到 170 之间。');
  if (!isFiniteNumber(track.grip) || track.grip < 0.2 || track.grip > 1.4) errors.push('路面抓地必须在 0.20 到 1.40 之间。');
  if (errors.length) return { ok: false, errors };

  const built = buildTrack(track);
  const ring = built.samples.filter((_, index) => index % 4 === 0).map(s => [s.x, s.y]);
  for (let i = 0; i < ring.length; i++) {
    const a = ring[i], b = ring[(i + 1) % ring.length];
    for (let j = i + 2; j < ring.length; j++) {
      if (i === 0 && j === ring.length - 1) continue;
      const c = ring[j], d = ring[(j + 1) % ring.length];
      if (segmentsIntersect(a, b, c, d)) {
        return { ok: false, errors: ['赛道中心线自交，请把控制点拉开。'] };
      }
    }
  }
  let maxTurn = 0;
  for (let i = 0; i < built.samples.length; i += 6) {
    const a = built.samples[i].angle;
    const b = built.samples[(i + 12) % built.samples.length].angle;
    maxTurn = Math.max(maxTurn, Math.abs(angleDifference(b, a)));
  }
  if (maxTurn > 2.45) errors.push('存在过尖的弯道，车辆很难通过。');
  if (built.length < 650) errors.push('赛道太短。');
  return { ok: errors.length === 0, errors, length: built.length };
}

function inputCount(settings) {
  return settings.sensorCount + 3 + (settings.checkpointSense ? 2 : 0);
}
function layerSizes(settings) {
  return [inputCount(settings), ...Array.from({ length: settings.hiddenLayers }, () => settings.hiddenNeurons), 3];
}

function randomBrain(settings, random) {
  const sizes = layerSizes(settings);
  const layers = [];
  for (let layer = 1; layer < sizes.length; layer++) {
    const fanIn = sizes[layer - 1];
    const scale = Math.sqrt(2 / Math.max(1, fanIn)) * 1.02;
    const weights = [];
    for (let neuron = 0; neuron < sizes[layer]; neuron++) {
      const row = [];
      for (let input = 0; input < fanIn; input++) row.push(gaussian(random) * scale);
      weights.push(row);
    }
    const biases = Array.from({ length: sizes[layer] }, () => gaussian(random) * 0.08);
    if (layer === sizes.length - 1) {
      biases[0] = gaussian(random) * 0.04;      // 转向
      biases[1] = 0.68 + gaussian(random) * 0.16; // 油门先验，避免全员原地不动
      biases[2] = -1.25 + gaussian(random) * 0.1; // 手刹默认关
    }
    layers.push({ weights, biases });
  }
  return { architecture: sizes, layers, origin: 'random' };
}

function cloneBrain(brain) { return deepClone(brain); }

function forwardBrain(brain, inputs) {
  let activations = inputs.slice();
  const allActivations = [activations.slice()];
  for (const layer of brain.layers) {
    const next = [];
    for (let neuron = 0; neuron < layer.weights.length; neuron++) {
      let sum = layer.biases[neuron];
      const row = layer.weights[neuron];
      for (let i = 0; i < row.length; i++) sum += row[i] * (activations[i] || 0);
      next.push(Math.tanh(sum));
    }
    activations = next;
    allActivations.push(activations.slice());
  }
  return { outputs: activations, activations: allActivations };
}

function mutateBrain(brain, settings, random, strengthScale = 1) {
  const child = cloneBrain(brain);
  const rate = clamp(settings.mutationRate, 0, 0.9);
  const strength = settings.mutationStrength * strengthScale;
  for (const layer of child.layers) {
    for (let n = 0; n < layer.weights.length; n++) {
      for (let i = 0; i < layer.weights[n].length; i++) {
        const roll = random();
        if (roll < rate) layer.weights[n][i] += gaussian(random) * strength;
        else if (roll < rate + 0.006) layer.weights[n][i] = gaussian(random) * 1.15; // 大变异
        layer.weights[n][i] = clamp(layer.weights[n][i], -4.5, 4.5);
      }
      if (random() < rate) layer.biases[n] += gaussian(random) * strength * 0.72;
      layer.biases[n] = clamp(layer.biases[n], -4.5, 4.5);
    }
  }
  child.origin = 'mutated';
  return child;
}

function crossoverBrains(a, b, random) {
  const child = cloneBrain(a);
  for (let layerIndex = 0; layerIndex < child.layers.length; layerIndex++) {
    const layer = child.layers[layerIndex];
    const other = b.layers[layerIndex];
    if (!other) continue;
    for (let n = 0; n < layer.weights.length; n++) {
      for (let i = 0; i < layer.weights[n].length; i++) {
        if (other.weights[n] && isFiniteNumber(other.weights[n][i]) && random() < 0.5) {
          layer.weights[n][i] = other.weights[n][i];
        }
      }
      if (isFiniteNumber(other.biases[n]) && random() < 0.5) layer.biases[n] = other.biases[n];
    }
  }
  child.origin = 'crossover';
  return child;
}

function migrateBrain(brain, settings, random) {
  const fresh = randomBrain(settings, random);
  if (!brain || !Array.isArray(brain.layers)) return fresh;
  const oldSizes = brain.architecture || [];
  const newSizes = fresh.architecture;
  // 输出层语义固定，隐藏层按位置尽量保留；输入层按传感器在中间对齐。
  for (let layerIndex = 0; layerIndex < fresh.layers.length; layerIndex++) {
    const oldLayer = brain.layers[Math.min(layerIndex, brain.layers.length - 1)];
    if (!oldLayer) continue;
    const isOutput = layerIndex === fresh.layers.length - 1;
    const oldIsOutput = Math.min(layerIndex, brain.layers.length - 1) === brain.layers.length - 1;
    if (isOutput !== oldIsOutput && brain.layers.length !== fresh.layers.length) continue;
    for (let n = 0; n < fresh.layers[layerIndex].weights.length; n++) {
      const oldNeuron = Math.min(n, oldLayer.weights.length - 1);
      if (oldNeuron < 0) continue;
      const oldRow = oldLayer.weights[oldNeuron] || [];
      const newRow = fresh.layers[layerIndex].weights[n];
      const offset = layerIndex === 0 ? Math.floor((newRow.length - oldRow.length) / 2) : 0;
      for (let i = 0; i < oldRow.length; i++) {
        const target = i + offset;
        if (target >= 0 && target < newRow.length && isFiniteNumber(oldRow[i])) newRow[target] = oldRow[i];
      }
      if (isFiniteNumber(oldLayer.biases[oldNeuron])) fresh.layers[layerIndex].biases[n] = oldLayer.biases[oldNeuron];
    }
  }
  fresh.origin = 'migrated';
  return fresh;
}

function createDemoBrain(settings) {
  const sizes = layerSizes(settings);
  const layers = sizes.slice(1).map((size, layerIndex) => ({
    weights: Array.from({ length: size }, () => Array.from({ length: sizes[layerIndex] }, () => 0)),
    biases: Array.from({ length: size }, () => 0)
  }));
  const sensorCount = settings.sensorCount;
  const center = (sensorCount - 1) / 2;
  const first = layers[0];
  // 隐藏层前几个神经元分别提取：左近、右近、正前方近、速度、横滑。
  const features = Math.min(first.weights.length, 6);
  for (let sensor = 0; sensor < sensorCount; sensor++) {
    const side = center === 0 ? 0 : (sensor - center) / center; // -1 左，+1 右
    if (features > 0 && side < 0) first.weights[0][sensor] = -side * 0.62;
    if (features > 1 && side > 0) first.weights[1][sensor] = side * 0.62;
    if (features > 2) first.weights[2][sensor] = Math.max(0, 1 - Math.abs(side)) * 0.72;
  }
  if (features > 3) first.weights[3][sensorCount] = 1.5;       // 速度
  if (features > 4) first.weights[4][sensorCount + 1] = 1.4;   // 横滑
  if (features > 5 && settings.checkpointSense) {
    first.weights[5][sensorCount + 3] = 1.8;                   // 检查点 sin
  }
  if (features > 0) first.biases[0] = -0.62;
  if (features > 1) first.biases[1] = -0.62;
  if (features > 2) first.biases[2] = -0.48;
  for (let layerIndex = 1; layerIndex < layers.length - 1; layerIndex++) {
    const layer = layers[layerIndex];
    for (let n = 0; n < Math.min(layer.weights.length, layers[layerIndex - 1].weights.length); n++) {
      layer.weights[n][n] = 0.92;
    }
  }
  const output = layers[layers.length - 1];
  const feature = index => Math.min(index, output.weights[0].length - 1);
  // 左边近 -> 右转；右边近 -> 左转；前方近 -> 收油/刹车。
  output.weights[0][feature(0)] = 3.1;
  output.weights[0][feature(1)] = -3.1;
  if (settings.checkpointSense && output.weights[0].length > 5) output.weights[0][feature(5)] = 1.5;
  output.weights[1][feature(2)] = -1.85;
  output.weights[1][feature(3)] = -0.58;
  output.biases[1] = 1.78;
  output.weights[2][feature(4)] = 0.25;
  output.biases[2] = -1.8;
  return { architecture: sizes, layers, origin: 'demo-handcrafted' };
}

function validateBrain(brain, settings) {
  const errors = [];
  if (!brain || typeof brain !== 'object') return { ok: false, errors: ['大脑不是有效对象。'] };
  if (!Array.isArray(brain.architecture) || brain.architecture.length < 3 || brain.architecture.length > 5) {
    errors.push('大脑 architecture 必须包含输入、1-3 个隐藏层和输出。');
  } else if (!brain.architecture.every(n => Number.isInteger(n) && n > 0 && n <= 64)) {
    errors.push('大脑每层神经元数量无效。');
  }
  if (!Array.isArray(brain.layers)) errors.push('大脑缺少 layers。');
  if (errors.length) return { ok: false, errors };
  if (brain.layers.length !== brain.architecture.length - 1) errors.push('大脑 layers 数量与 architecture 不一致。');
  brain.layers.forEach((layer, layerIndex) => {
    const expectedNeurons = brain.architecture[layerIndex + 1];
    const expectedInputs = brain.architecture[layerIndex];
    if (!layer || !Array.isArray(layer.weights) || !Array.isArray(layer.biases)) {
      errors.push(`第 ${layerIndex + 1} 层结构无效。`);
      return;
    }
    if (layer.weights.length !== expectedNeurons || layer.biases.length !== expectedNeurons) {
      errors.push(`第 ${layerIndex + 1} 层神经元数量不一致。`);
    }
    layer.weights.forEach((row, neuron) => {
      if (!Array.isArray(row) || row.length !== expectedInputs || !row.every(isFiniteNumber)) {
        errors.push(`第 ${layerIndex + 1} 层第 ${neuron + 1} 个神经元权重无效。`);
      }
    });
    if (!layer.biases.every(isFiniteNumber)) errors.push(`第 ${layerIndex + 1} 层偏置无效。`);
  });
  if (settings && JSON.stringify(brain.architecture) !== JSON.stringify(layerSizes(settings))) {
    errors.push(`大脑架构 ${brain.architecture.join('-')} 与当前设置 ${layerSizes(settings).join('-')} 不一致，可先改参数或选择迁移。`);
  }
  return { ok: errors.length === 0, errors };
}

function validateSettings(input) {
  const errors = [];
  if (!input || typeof input !== 'object') return { ok: false, errors: ['设置不是有效对象。'] };
  const ranges = {
    population: [8, 90], sensorCount: [3, 11], sensorFov: [50, 220], sensorRange: [80, 320],
    hiddenLayers: [1, 3], hiddenNeurons: [3, 24], mutationRate: [0, 0.7],
    mutationStrength: [0.02, 1], eliteCount: [1, 12], generationSeconds: [10, 90]
  };
  for (const [key, [min, max]] of Object.entries(ranges)) {
    if (!isFiniteNumber(input[key]) || input[key] < min || input[key] > max) {
      errors.push(`${key} 必须在 ${min} 到 ${max} 之间。`);
    }
  }
  if (!input.weights || typeof input.weights !== 'object') errors.push('缺少适应度 weights。');
  else {
    for (const key of Object.keys(DEFAULT_SETTINGS.weights)) {
      if (!isFiniteNumber(input.weights[key]) || Math.abs(input.weights[key]) > 2000) {
        errors.push(`权重 ${key} 无效。`);
      }
    }
  }
  return { ok: errors.length === 0, errors };
}

function normalizeSettings(input) {
  const merged = {
    ...deepClone(DEFAULT_SETTINGS),
    ...(input || {}),
    weights: { ...DEFAULT_SETTINGS.weights, ...((input && input.weights) || {}) }
  };
  merged.population = Math.round(clamp(merged.population, 8, 90));
  merged.sensorCount = Math.round(clamp(merged.sensorCount, 3, 11));
  merged.sensorFov = clamp(merged.sensorFov, 50, 220);
  merged.sensorRange = clamp(merged.sensorRange, 80, 320);
  merged.hiddenLayers = Math.round(clamp(merged.hiddenLayers, 1, 3));
  merged.hiddenNeurons = Math.round(clamp(merged.hiddenNeurons, 3, 24));
  merged.mutationRate = clamp(merged.mutationRate, 0, 0.7);
  merged.mutationStrength = clamp(merged.mutationStrength, 0.02, 1);
  merged.eliteCount = Math.round(clamp(merged.eliteCount, 1, Math.min(12, merged.population)));
  merged.generationSeconds = clamp(merged.generationSeconds, 10, 90);
  merged.checkpointSense = Boolean(merged.checkpointSense);
  if (!PRESETS[merged.preset]) merged.preset = 'balanced';
  return merged;
}

class RacingSimulation {
  constructor({ track, settings, seed = 20261219, brains = null } = {}) {
    this.track = track && track.samples ? track : buildTrack(track || BUILTIN_TRACKS[0]);
    this.settings = normalizeSettings(settings || DEFAULT_SETTINGS);
    this.random = seededRandom(seed);
    this.generation = 1;
    this.time = 0;
    this.history = [];
    this.hallOfFame = [];
    this.bestEver = null;
    this.stagnation = 0;
    this.lastBestFitness = -Infinity;
    this.seedBrains = brains;
    this.spawnPopulation(brains);
  }

  spawnPopulation(brains = null) {
    this.time = 0;
    this.cars = [];
    const start = this.track.samples[0];
    for (let i = 0; i < this.settings.population; i++) {
      const brain = brains && brains[i]
        ? cloneBrain(brains[i])
        : brains && brains.length
          ? mutateBrain(brains[i % brains.length], this.settings, this.random, i < brains.length ? 0.25 : 1)
          : randomBrain(this.settings, this.random);
      const lanePattern = [0, -1, 1, -2, 2];
      const lane = lanePattern[i % lanePattern.length] * Math.min(16, this.track.width * 0.15);
      const back = Math.floor(i / 5) * 17;
      const sampleIndex = (this.track.samples.length - Math.round(back / Math.max(1, this.track.length / this.track.samples.length))) % this.track.samples.length;
      const sample = this.track.samples[sampleIndex] || start;
      this.cars.push({
        id: i,
        brain,
        x: sample.x + sample.nx * lane,
        y: sample.y + sample.ny * lane,
        angle: sample.angle,
        vx: Math.cos(sample.angle) * 24,
        vy: Math.sin(sample.angle) * 24,
        steering: 0,
        throttle: 0,
        handbrake: 0,
        alive: true,
        deathReason: '',
        age: 0,
        progress: -back,
        maxProgress: -back,
        sampleIndex,
        laps: 0,
        lapStart: 0,
        lastLapTime: null,
        bestLapTime: null,
        distanceDriven: 0,
        speedSum: 0,
        speedSamples: 0,
        driftTime: 0,
        cleanTime: 0,
        reverseTime: 0,
        stuckTime: 0,
        collisionCount: 0,
        sensors: [],
        sensorDistances: [],
        inputs: [],
        outputs: [0, 0, -1],
        activations: [],
        fitness: 0,
        fitnessParts: {},
        trail: []
      });
    }
    this.updateChampion();
  }

  resetEvolution(seedBrains = null) {
    this.generation = 1;
    this.history = [];
    this.hallOfFame = [];
    this.bestEver = null;
    this.stagnation = 0;
    this.lastBestFitness = -Infinity;
    this.spawnPopulation(seedBrains);
  }

  setTrack(trackDef) {
    this.track = buildTrack(trackDef);
    this.resetEvolution(this.bestEver ? [this.bestEver.brain] : null);
  }

  nearestSample(car) {
    const samples = this.track.samples;
    const n = samples.length;
    let bestIndex = car.sampleIndex || 0;
    let bestDistance = Infinity;
    const window = 52;
    for (let offset = -window; offset <= window; offset++) {
      const index = (car.sampleIndex + offset + n) % n;
      const sample = samples[index];
      const distance = (car.x - sample.x) ** 2 + (car.y - sample.y) ** 2;
      if (distance < bestDistance) { bestDistance = distance; bestIndex = index; }
    }
    // 偶尔全局校正，避免编辑赛道或高速时局部窗口跟丢。
    if (car.age === 0 || Math.sqrt(bestDistance) > this.track.width) {
      for (let i = 0; i < n; i += 2) {
        const sample = samples[i];
        const distance = (car.x - sample.x) ** 2 + (car.y - sample.y) ** 2;
        if (distance < bestDistance) { bestDistance = distance; bestIndex = i; }
      }
    }
    return { index: bestIndex, distance: Math.sqrt(bestDistance), sample: samples[bestIndex] };
  }

  rayDistance(x, y, angle, maxDistance) {
    const dx = Math.cos(angle), dy = Math.sin(angle);
    let best = maxDistance;
    for (const segment of this.track.boundarySegments) {
      const sx = segment.x2 - segment.x1;
      const sy = segment.y2 - segment.y1;
      const denominator = dx * sy - dy * sx;
      if (Math.abs(denominator) < 1e-9) continue;
      const qx = segment.x1 - x;
      const qy = segment.y1 - y;
      const t = (qx * sy - qy * sx) / denominator;
      const u = (qx * dy - qy * dx) / denominator;
      if (t >= 0 && t < best && u >= 0 && u <= 1) best = t;
    }
    return best;
  }

  sense(car) {
    const count = this.settings.sensorCount;
    const fov = this.settings.sensorFov * Math.PI / 180;
    const distances = [];
    const readings = [];
    for (let i = 0; i < count; i++) {
      const ratio = count === 1 ? 0 : i / (count - 1) - 0.5;
      const angle = car.angle + ratio * fov;
      const distance = this.rayDistance(car.x, car.y, angle, this.settings.sensorRange);
      distances.push(distance);
      readings.push(clamp(1 - distance / this.settings.sensorRange, 0, 1));
    }
    car.sensorDistances = distances;
    car.sensors = readings;
    const forwardX = Math.cos(car.angle), forwardY = Math.sin(car.angle);
    const rightX = -forwardY, rightY = forwardX;
    const forwardSpeed = car.vx * forwardX + car.vy * forwardY;
    const lateralSpeed = car.vx * rightX + car.vy * rightY;
    const inputs = readings.concat([
      clamp(forwardSpeed / 230, -1, 1),
      clamp(lateralSpeed / 150, -1, 1),
      clamp(car.steering, -1, 1)
    ]);
    if (this.settings.checkpointSense) {
      const targetIndex = (car.sampleIndex + 34) % this.track.samples.length;
      const target = this.track.samples[targetIndex];
      const targetAngle = Math.atan2(target.y - car.y, target.x - car.x);
      const relative = angleDifference(targetAngle, car.angle);
      inputs.push(Math.sin(relative), Math.cos(relative));
    }
    car.inputs = inputs;
    car.forwardSpeed = forwardSpeed;
    car.lateralSpeed = lateralSpeed;
    return inputs;
  }

  computeFitness(car) {
    const weights = this.settings.weights;
    const averageSpeed = car.speedSamples ? car.speedSum / car.speedSamples : 0;
    const lapBonus = car.laps * weights.lap;
    const lapTimeBonus = car.bestLapTime
      ? Math.max(0, (55 - car.bestLapTime)) * Math.max(0, weights.lap) * 0.012
      : 0;
    const parts = {
      progress: Math.max(-80, car.maxProgress) * weights.progress,
      lap: lapBonus + lapTimeBonus,
      speed: averageSpeed * weights.speed,
      clean: car.cleanTime * weights.clean * 8,
      drift: car.driftTime * weights.drift,
      collision: -car.collisionCount * weights.collision,
      reverse: -car.reverseTime * weights.reverse * 12,
      stuck: -car.stuckTime * weights.stuck
    };
    car.fitnessParts = parts;
    car.fitness = Object.values(parts).reduce((sum, value) => sum + value, 0);
    return car.fitness;
  }

  stepCar(car, dt, manualInput = null) {
    if (!car.alive) return;
    car.age += dt;
    const inputs = this.sense(car);
    let outputs;
    if (manualInput) {
      outputs = [manualInput.steering, manualInput.throttle, manualInput.handbrake ? 1 : -1];
      car.activations = [inputs, outputs];
    } else {
      const result = forwardBrain(car.brain, inputs);
      outputs = result.outputs;
      car.activations = result.activations;
    }
    car.outputs = outputs;
    car.steering = clamp(outputs[0], -1, 1);
    car.throttle = clamp(outputs[1], -1, 1);
    car.handbrake = clamp((outputs[2] + 1) / 2, 0, 1);

    const grip = this.track.grip;
    const forwardX = Math.cos(car.angle), forwardY = Math.sin(car.angle);
    const rightX = -forwardY, rightY = forwardX;
    let forwardSpeed = car.vx * forwardX + car.vy * forwardY;
    let lateralSpeed = car.vx * rightX + car.vy * rightY;

    const maxForward = 218;
    const engine = car.throttle >= 0
      ? car.throttle * 162 * (1 - clamp(forwardSpeed / maxForward, 0, 1) * 0.72)
      : car.throttle * (forwardSpeed > 8 ? 230 : 82);
    forwardSpeed += engine * dt;
    forwardSpeed -= forwardSpeed * (0.22 + car.handbrake * 0.34) * dt;
    if (car.handbrake > 0.55 && forwardSpeed > 0) forwardSpeed -= 42 * car.handbrake * dt;
    forwardSpeed = clamp(forwardSpeed, -72, maxForward);

    const speedFactor = clamp(Math.abs(forwardSpeed) / 72, 0, 1.35);
    const steerAuthority = (0.62 + grip * 0.48) * (1 - car.handbrake * 0.12);
    const yawRate = car.steering * 2.55 * speedFactor * steerAuthority * Math.sign(forwardSpeed || 1);
    car.angle = normalizeAngle(car.angle + yawRate * dt);

    // 转向后重新分解速度；横向速度按抓地衰减，手刹/冰面衰减更慢，于是形成漂移。
    const newForwardX = Math.cos(car.angle), newForwardY = Math.sin(car.angle);
    const newRightX = -newForwardY, newRightY = newForwardX;
    const velocityX = forwardX * forwardSpeed + rightX * lateralSpeed;
    const velocityY = forwardY * forwardSpeed + rightY * lateralSpeed;
    forwardSpeed = velocityX * newForwardX + velocityY * newForwardY;
    lateralSpeed = velocityX * newRightX + velocityY * newRightY;
    const lateralGrip = Math.max(0.45, (7.8 * grip) * (1 - car.handbrake * 0.78));
    lateralSpeed *= Math.exp(-lateralGrip * dt);
    car.vx = newForwardX * forwardSpeed + newRightX * lateralSpeed;
    car.vy = newForwardY * forwardSpeed + newRightY * lateralSpeed;
    car.x += car.vx * dt;
    car.y += car.vy * dt;
    car.forwardSpeed = forwardSpeed;
    car.lateralSpeed = lateralSpeed;
    car.speed = hypot(car.vx, car.vy);
    car.slipAngle = Math.atan2(Math.abs(lateralSpeed), Math.max(1, Math.abs(forwardSpeed)));

    const previousIndex = car.sampleIndex;
    const nearest = this.nearestSample(car);
    car.sampleIndex = nearest.index;
    car.centerDistance = nearest.distance;
    const n = this.track.samples.length;
    let deltaIndex = nearest.index - previousIndex;
    if (deltaIndex > n / 2) deltaIndex -= n;
    if (deltaIndex < -n / 2) deltaIndex += n;
    const metersPerSample = this.track.length / n;
    car.progress += deltaIndex * metersPerSample;
    car.maxProgress = Math.max(car.maxProgress, car.progress);
    const completedLaps = Math.floor(Math.max(0, car.progress) / this.track.length);
    if (completedLaps > car.laps) {
      car.laps = completedLaps;
      car.lastLapTime = this.time - car.lapStart;
      car.bestLapTime = car.bestLapTime === null ? car.lastLapTime : Math.min(car.bestLapTime, car.lastLapTime);
      car.lapStart = this.time;
    }

    car.distanceDriven += car.speed * dt;
    car.speedSum += Math.max(0, forwardSpeed);
    car.speedSamples += 1;
    const drifting = car.speed > 72 && car.slipAngle > 0.21 && forwardSpeed > 35;
    car.drifting = drifting;
    if (drifting) {
      car.driftTime += dt * clamp(car.slipAngle / 0.55, 0.45, 1.6);
      if (!manualInput || true) {
        car.trail.push({ x: car.x, y: car.y, age: 0 });
        if (car.trail.length > 90) car.trail.shift();
      }
    }
    if (forwardSpeed < -8) car.reverseTime += dt;
    if (car.age > 2.2 && car.speed < 13) car.stuckTime += dt;
    else car.stuckTime = Math.max(0, car.stuckTime - dt * 0.35);
    if (nearest.distance < this.track.width * 0.36 && forwardSpeed > 20) car.cleanTime += dt;

    const collisionLimit = this.track.width / 2 - 9;
    if (nearest.distance > collisionLimit) {
      car.alive = false;
      car.deathReason = '撞墙';
      car.collisionCount += 1;
      car.vx = 0; car.vy = 0;
    } else if (car.reverseTime > 3.2) {
      car.alive = false;
      car.deathReason = '逆行淘汰';
    } else if (car.stuckTime > 3.4) {
      car.alive = false;
      car.deathReason = '卡住淘汰';
    }
    this.computeFitness(car);
  }

  step(dt = 1 / 60, manualInput = null) {
    this.time += dt;
    for (const car of this.cars) {
      this.stepCar(car, dt, manualInput && car.id === 0 ? manualInput : null);
      for (const point of car.trail) point.age += dt;
      car.trail = car.trail.filter(point => point.age < 2.4);
    }
    this.updateChampion();
    return this.isGenerationFinished();
  }

  aliveCars() { return this.cars.filter(car => car.alive); }
  isGenerationFinished() {
    return this.aliveCars().length === 0 || this.time >= this.settings.generationSeconds;
  }

  rankedCars() {
    return this.cars.slice().sort((a, b) => b.fitness - a.fitness);
  }

  updateChampion() {
    const ranked = this.rankedCars();
    this.champion = ranked[0] || null;
    return this.champion;
  }

  tournament(ranked) {
    let best = null;
    const pool = Math.max(3, Math.min(7, Math.round(ranked.length * 0.18)));
    for (let i = 0; i < pool; i++) {
      const candidate = ranked[Math.floor(Math.pow(this.random(), 1.7) * ranked.length)];
      if (!best || candidate.fitness > best.fitness) best = candidate;
    }
    return best;
  }

  finishGeneration() {
    for (const car of this.cars) this.computeFitness(car);
    const ranked = this.rankedCars();
    const best = ranked[0];
    const meanFitness = ranked.reduce((sum, car) => sum + car.fitness, 0) / Math.max(1, ranked.length);
    const record = {
      generation: this.generation,
      bestFitness: best ? best.fitness : 0,
      meanFitness,
      bestProgress: best ? best.maxProgress : 0,
      bestLaps: best ? best.laps : 0,
      bestLapTime: best ? best.bestLapTime : null,
      bestDriftTime: Math.max(0, ...ranked.map(car => car.driftTime || 0)),
      aliveAtEnd: this.aliveCars().length
    };
    this.history.push(record);
    if (this.history.length > 240) this.history.shift();

    if (best && (!this.bestEver || best.fitness > this.bestEver.fitness)) {
      this.bestEver = {
        brain: cloneBrain(best.brain), fitness: best.fitness,
        progress: best.maxProgress, laps: best.laps, bestLapTime: best.bestLapTime,
        generation: this.generation
      };
    }
    if (best) {
      this.hallOfFame.push({ brain: cloneBrain(best.brain), fitness: best.fitness, generation: this.generation });
      this.hallOfFame.sort((a, b) => b.fitness - a.fitness);
      this.hallOfFame = this.hallOfFame.slice(0, 8);
    }
    if (record.bestFitness <= this.lastBestFitness + 1) this.stagnation += 1;
    else this.stagnation = 0;
    this.lastBestFitness = Math.max(this.lastBestFitness, record.bestFitness);

    const nextBrains = [];
    const eliteCount = Math.min(this.settings.eliteCount, ranked.length);
    for (let i = 0; i < eliteCount; i++) nextBrains.push(cloneBrain(ranked[i].brain));
    // 停滞时回注名人堂并加入随机移民，避免种群锁死在局部最优。
    if (this.stagnation >= 4 && this.hallOfFame.length) {
      nextBrains.push(cloneBrain(this.hallOfFame[0].brain));
    }
    while (nextBrains.length < this.settings.population) {
      const index = nextBrains.length;
      if (this.stagnation >= 4 && index > this.settings.population * 0.82) {
        nextBrains.push(randomBrain(this.settings, this.random));
        continue;
      }
      const parentA = this.tournament(ranked);
      const parentB = this.tournament(ranked);
      let child = parentA && parentB && this.random() < 0.72
        ? crossoverBrains(parentA.brain, parentB.brain, this.random)
        : cloneBrain((parentA || best).brain);
      const strengthScale = this.stagnation >= 4 ? 1.65 : 1;
      child = mutateBrain(child, this.settings, this.random, strengthScale);
      nextBrains.push(child);
    }
    this.generation += 1;
    this.spawnPopulation(nextBrains.slice(0, this.settings.population));
    return record;
  }

  runGeneration(maxSteps = 60 * 95) {
    let steps = 0;
    while (!this.isGenerationFinished() && steps < maxSteps) {
      this.step(1 / 60);
      steps += 1;
    }
    return this.finishGeneration();
  }
}

const CONTROL_DEFS = {
  evolution: [
    ['population', '种群数量', 8, 90, 1, value => `${Math.round(value)} 辆`],
    ['mutationRate', '变异率', 0, 0.7, 0.01, value => `${Math.round(value * 100)}%`],
    ['mutationStrength', '变异强度', 0.02, 1, 0.01, value => value.toFixed(2)],
    ['eliteCount', '精英保留', 1, 12, 1, value => `${Math.round(value)} 个`],
    ['generationSeconds', '单代最长时长', 10, 90, 1, value => `${Math.round(value)} 秒`]
  ],
  network: [
    ['sensorCount', '传感器数量', 3, 11, 1, value => `${Math.round(value)} 条`],
    ['sensorFov', '传感器视场', 50, 220, 2, value => `${Math.round(value)}°`],
    ['sensorRange', '传感器射程', 80, 320, 5, value => `${Math.round(value)} m`],
    ['hiddenLayers', '隐藏层', 1, 3, 1, value => `${Math.round(value)} 层`],
    ['hiddenNeurons', '每层神经元', 3, 24, 1, value => `${Math.round(value)} 个`]
  ],
  fitness: [
    ['progress', '前进距离权重', 0, 2.5, 0.05],
    ['lap', '每圈奖励', 0, 900, 10],
    ['speed', '平均速度权重', 0, 2.5, 0.05],
    ['clean', '干净驾驶权重', 0, 2.5, 0.05],
    ['drift', '漂移权重', 0, 60, 1],
    ['collision', '撞墙惩罚', 0, 400, 5],
    ['reverse', '逆行惩罚', 0, 8, 0.1],
    ['stuck', '卡住惩罚', 0, 80, 1]
  ]
};
const ARCHITECTURE_KEYS = new Set(['sensorCount', 'hiddenLayers', 'hiddenNeurons', 'checkpointSense']);
const FITNESS_LABELS = {
  progress: '前进距离', lap: '圈数 / 圈速', speed: '平均速度', clean: '干净驾驶',
  drift: '漂移', collision: '撞墙惩罚', reverse: '逆行惩罚', stuck: '卡住惩罚'
};

function storageGet(key, fallback) {
  try {
    const raw = localStorage.getItem(STORAGE_PREFIX + key);
    return raw ? JSON.parse(raw) : fallback;
  } catch (_) { return fallback; }
}
function storageSet(key, value) {
  try { localStorage.setItem(STORAGE_PREFIX + key, JSON.stringify(value)); return true; }
  catch (_) { return false; }
}
function formatMeters(value) {
  if (!isFiniteNumber(value)) return '—';
  return Math.abs(value) >= 1000 ? `${(value / 1000).toFixed(2)} km` : `${Math.round(value)} m`;
}
function formatTime(seconds) {
  if (!isFiniteNumber(seconds)) return '—';
  const minutes = Math.floor(seconds / 60);
  const rest = seconds - minutes * 60;
  return minutes ? `${minutes}:${rest.toFixed(2).padStart(5, '0')}` : `${rest.toFixed(2)} 秒`;
}
function downloadText(filename, text) {
  const blob = new Blob([text], { type: 'application/json;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function initApp() {
  const $ = id => document.getElementById(id);
  const canvas = $('simCanvas');
  const ctx = canvas.getContext('2d');
  const networkCanvas = $('networkCanvas');
  const historyCanvas = $('historyCanvas');
  $('versionLabel').textContent = `v${APP_VERSION}`;

  let settings = normalizeSettings(storageGet('settings', DEFAULT_SETTINGS));
  let savedTracks = storageGet('tracks', []);
  if (!Array.isArray(savedTracks)) savedTracks = [];
  let savedBrains = storageGet('brains', []);
  if (!Array.isArray(savedBrains)) savedBrains = [];
  let savedExperiments = storageGet('experiments', []);
  if (!Array.isArray(savedExperiments)) savedExperiments = [];
  let currentTrackDef = deepClone(BUILTIN_TRACKS[0]);
  let sim = new RacingSimulation({ track: currentTrackDef, settings, seed: Date.now() % 2147483647 });
  let running = false;
  let manualMode = false;
  let lastFrame = performance.now();
  let accumulator = 0;
  let view = { scale: 1, offsetX: 0, offsetY: 0, width: 0, height: 0, dpr: 1 };
  let editor = null;
  let pendingArchitecture = null;
  let championLabel = '随机种群';
  const manualKeys = new Set();
  const manualTouch = new Set();

  function allTracks() { return BUILTIN_TRACKS.concat(savedTracks); }
  function setMessage(id, text, isError = false) {
    const element = $(id);
    element.textContent = text || '';
    element.classList.toggle('error', Boolean(isError));
  }
  function persistSettings() { storageSet('settings', settings); }
  function persistCollections() {
    storageSet('tracks', savedTracks);
    storageSet('brains', savedBrains);
    storageSet('experiments', savedExperiments);
  }

  function createControls(containerId, defs, group) {
    const container = $(containerId);
    container.innerHTML = '';
    for (const [key, label, min, max, step, formatter] of defs) {
      const wrapper = document.createElement('label');
      wrapper.className = 'control';
      const title = document.createElement('span');
      title.innerHTML = `<span>${label}</span><output id="out-${group}-${key}"></output>`;
      const input = document.createElement('input');
      input.type = 'range';
      input.min = min; input.max = max; input.step = step;
      input.dataset.group = group;
      input.dataset.key = key;
      input.setAttribute('aria-label', label);
      input.addEventListener('input', () => {
        const value = Number(input.value);
        if (group === 'fitness') {
          settings.weights[key] = value;
          settings.preset = 'custom';
          $('presetSelect').value = 'balanced';
          $('presetNote').textContent = '自定义权重';
          sim.settings = normalizeSettings(settings);
          persistSettings();
          syncControlOutputs();
        } else if (ARCHITECTURE_KEYS.has(key)) {
          pendingArchitecture = { ...settings, [key]: value, weights: { ...settings.weights } };
          syncControlOutputs(pendingArchitecture);
          const dialog = $('architectureDialog');
          if (typeof dialog.showModal === 'function' && !dialog.open) dialog.showModal();
          else applyArchitecture('migrate');
        } else {
          settings[key] = value;
          settings = normalizeSettings(settings);
          sim.settings = normalizeSettings(settings);
          if (key === 'population') {
            const brains = sim.rankedCars().map(car => car.brain);
            sim.spawnPopulation(brains);
          }
          persistSettings();
          syncControlOutputs();
        }
      });
      wrapper.append(title, input);
      container.appendChild(wrapper);
      input._formatter = formatter || (value => Number(value).toFixed(step < 0.1 ? 2 : 0));
    }
  }

  function syncControlOutputs(source = settings) {
    document.querySelectorAll('input[data-group]').forEach(input => {
      const { group, key } = input.dataset;
      const value = group === 'fitness' ? source.weights[key] : source[key];
      input.value = value;
      const output = $(`out-${group}-${key}`);
      if (output) output.textContent = input._formatter ? input._formatter(value) : value;
    });
    $('checkpointSense').checked = Boolean(source.checkpointSense);
    $('trackWidth').value = editor ? editor.track.width : currentTrackDef.width;
    $('trackGrip').value = editor ? editor.track.grip : currentTrackDef.grip;
    $('trackWidthOut').textContent = `${Math.round(Number($('trackWidth').value))} m`;
    $('trackGripOut').textContent = Number($('trackGrip').value).toFixed(2);
  }

  function applyArchitecture(mode) {
    if (!pendingArchitecture) return;
    const oldBrains = sim.rankedCars().map(car => car.brain);
    settings = normalizeSettings(pendingArchitecture);
    pendingArchitecture = null;
    const random = seededRandom(Date.now() % 2147483647);
    const brains = mode === 'migrate'
      ? oldBrains.map(brain => migrateBrain(brain, settings, random))
      : null;
    sim = new RacingSimulation({ track: currentTrackDef, settings, seed: Date.now() % 2147483647, brains });
    championLabel = mode === 'migrate' ? '迁移后的大脑' : '随机种群';
    persistSettings();
    syncControlOutputs();
    updateAllPanels();
  }

  function refreshTrackSelectors() {
    const select = $('trackSelect');
    select.innerHTML = '';
    for (const track of allTracks()) {
      const option = document.createElement('option');
      option.value = track.id;
      option.textContent = track.name;
      select.appendChild(option);
    }
    select.value = currentTrackDef.id;
    const list = $('trackList');
    list.innerHTML = '';
    for (const track of allTracks()) {
      const built = buildTrack(track);
      const card = document.createElement('div');
      card.className = `track-card${track.id === currentTrackDef.id ? ' active' : ''}`;
      const text = document.createElement('div');
      text.innerHTML = `<strong></strong><span>${track.description || '自定义赛道'} · ${formatMeters(built.length)} · 抓地 ${track.grip.toFixed(2)}</span>`;
      text.querySelector('strong').textContent = track.name;
      const button = document.createElement('button');
      button.className = 'button small';
      button.type = 'button';
      button.textContent = track.id === currentTrackDef.id ? '使用中' : '切换';
      button.disabled = track.id === currentTrackDef.id;
      button.addEventListener('click', () => selectTrack(track));
      card.append(text, button);
      list.appendChild(card);
    }
    $('trackMeta').textContent = `${currentTrackDef.name} · ${formatMeters(sim.track.length)}`;
    $('trackName').value = currentTrackDef.builtin ? `${currentTrackDef.name} 改` : currentTrackDef.name;
    syncControlOutputs();
  }

  function selectTrack(trackDef) {
    const validation = validateTrackDefinition(trackDef);
    if (!validation.ok) {
      setMessage('trackMessage', validation.errors.join(' '), true);
      return;
    }
    currentTrackDef = deepClone(trackDef);
    cancelEditor(false);
    sim.setTrack(currentTrackDef);
    running = false;
    manualMode = false;
    updateTransport();
    refreshTrackSelectors();
    updateAllPanels();
    setMessage('trackMessage', `已切换到「${currentTrackDef.name}」，进化已重新开始。`);
  }

  function renderSaveLists() {
    const brainList = $('brainList');
    brainList.innerHTML = savedBrains.length ? '' : '<div class="empty">还没有保存的大脑</div>';
    savedBrains.forEach((item, index) => {
      const card = document.createElement('div');
      card.className = 'save-card';
      const text = document.createElement('div');
      text.innerHTML = `<strong></strong><span>${item.architecture.join('-')} · 适应度 ${Math.round(item.fitness || 0)} · ${item.trackName || '未知赛道'}</span>`;
      text.querySelector('strong').textContent = item.name;
      const actions = document.createElement('div');
      actions.className = 'save-actions';
      const load = document.createElement('button');
      load.className = 'button small primary'; load.type = 'button'; load.textContent = '载入';
      load.addEventListener('click', () => loadBrain(item));
      const remove = document.createElement('button');
      remove.className = 'button small'; remove.type = 'button'; remove.textContent = '删除';
      remove.addEventListener('click', () => {
        savedBrains.splice(index, 1); persistCollections(); renderSaveLists();
      });
      actions.append(load, remove);
      card.append(text, actions);
      brainList.appendChild(card);
    });

    const experimentList = $('experimentList');
    experimentList.innerHTML = savedExperiments.length ? '' : '<div class="empty">还没有保存的实验</div>';
    savedExperiments.forEach((item, index) => {
      const card = document.createElement('div');
      card.className = 'save-card';
      const text = document.createElement('div');
      text.innerHTML = `<strong></strong><span>${item.trackName || '未知赛道'} · 种群 ${item.settings.population} · 传感器 ${item.settings.sensorCount}</span>`;
      text.querySelector('strong').textContent = item.name;
      const actions = document.createElement('div');
      actions.className = 'save-actions';
      const load = document.createElement('button');
      load.className = 'button small primary'; load.type = 'button'; load.textContent = '载入';
      load.addEventListener('click', () => loadExperiment(item));
      const remove = document.createElement('button');
      remove.className = 'button small'; remove.type = 'button'; remove.textContent = '删除';
      remove.addEventListener('click', () => {
        savedExperiments.splice(index, 1); persistCollections(); renderSaveLists();
      });
      actions.append(load, remove);
      card.append(text, actions);
      experimentList.appendChild(card);
    });
  }

  function loadBrain(item) {
    const validation = validateBrain(item.brain);
    if (!validation.ok) {
      setMessage('saveMessage', validation.errors.join(' '), true);
      return;
    }
    if (JSON.stringify(item.brain.architecture) !== JSON.stringify(layerSizes(settings))) {
      const random = seededRandom(Date.now() % 2147483647);
      const migrated = migrateBrain(item.brain, settings, random);
      sim.resetEvolution([migrated]);
      championLabel = `${item.name}（已迁移）`;
      setMessage('saveMessage', `「${item.name}」架构不同，已迁移权重并作为种子载入。`);
    } else {
      sim.resetEvolution([item.brain]);
      championLabel = item.name;
      setMessage('saveMessage', `已载入「${item.name}」作为种群种子。`);
    }
    running = false; manualMode = false; updateTransport(); updateAllPanels();
  }

  function loadExperiment(item) {
    const validation = validateSettings(item.settings);
    if (!validation.ok) {
      setMessage('saveMessage', validation.errors.join(' '), true);
      return;
    }
    settings = normalizeSettings(item.settings);
    const track = allTracks().find(candidate => candidate.id === item.trackId) || currentTrackDef;
    currentTrackDef = deepClone(track);
    sim = new RacingSimulation({ track: currentTrackDef, settings, seed: Date.now() % 2147483647 });
    $('presetSelect').value = PRESETS[settings.preset] ? settings.preset : 'balanced';
    $('presetNote').textContent = PRESETS[settings.preset] ? PRESETS[settings.preset].label : '自定义权重';
    championLabel = '随机种群';
    running = false; manualMode = false;
    persistSettings(); refreshTrackSelectors(); syncControlOutputs(); updateTransport(); updateAllPanels();
    setMessage('saveMessage', `已载入实验「${item.name}」。`);
  }

  function updateTransport() {
    $('startPauseBtn').textContent = running ? '暂停训练' : '开始训练';
    $('manualBtn').setAttribute('aria-pressed', String(manualMode));
    $('manualControls').hidden = !manualMode;
    $('stageHint').textContent = manualMode
      ? '手动驾驶中：方向键 / WASD 或触控按钮驾驶，Shift 或手刹按钮漂移。'
      : running
        ? '训练中：白色描边是当前冠军，蓝线是传感器，淡色轨迹来自漂移。'
        : '默认种群会从随机大脑开始。点“开始训练”，观察冠军如何一代代变快。';
  }

  function resizeCanvas() {
    const wrap = $('canvasWrap');
    const rect = wrap.getBoundingClientRect();
    const dpr = clamp(window.devicePixelRatio || 1, 1, 2);
    view.width = Math.max(320, rect.width);
    view.height = Math.max(320, rect.height);
    view.dpr = dpr;
    canvas.width = Math.round(view.width * dpr);
    canvas.height = Math.round(view.height * dpr);
    draw();
    drawNetwork();
    drawHistory();
  }

  function computeView() {
    const bounds = sim.track.bounds;
    const pad = 34;
    if ($('cameraSelect').value === 'follow' && sim.champion && !editor) {
      const scale = clamp(Math.min(view.width, view.height) / 430, 0.72, 1.55);
      view.scale = scale;
      view.offsetX = view.width / 2 - sim.champion.x * scale;
      view.offsetY = view.height / 2 - sim.champion.y * scale;
    } else {
      const scale = Math.min(
        (view.width - pad * 2) / Math.max(1, bounds.maxX - bounds.minX),
        (view.height - pad * 2) / Math.max(1, bounds.maxY - bounds.minY)
      );
      view.scale = scale;
      view.offsetX = (view.width - (bounds.maxX + bounds.minX) * scale) / 2;
      view.offsetY = (view.height - (bounds.maxY + bounds.minY) * scale) / 2;
    }
  }
  const toScreen = point => [point[0] * view.scale + view.offsetX, point[1] * view.scale + view.offsetY];
  const toWorld = (x, y) => [(x - view.offsetX) / view.scale, (y - view.offsetY) / view.scale];

  function pathFromPoints(points) {
    points.forEach((point, index) => {
      const [x, y] = toScreen(point);
      if (index === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.closePath();
  }

  function drawCar(car, isChampion) {
    const [x, y] = toScreen([car.x, car.y]);
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(car.angle);
    const scale = clamp(view.scale, 0.55, 1.25);
    ctx.scale(scale, scale);
    ctx.globalAlpha = car.alive ? 1 : 0.28;
    ctx.shadowColor = isChampion ? 'rgba(94,224,210,.9)' : 'rgba(0,0,0,.45)';
    ctx.shadowBlur = isChampion ? 16 : 5;
    ctx.fillStyle = isChampion ? '#5ee0d2' : manualMode && car.id === 0 ? '#ffc857' : '#4da3ff';
    ctx.strokeStyle = isChampion ? '#ffffff' : 'rgba(220,238,255,.85)';
    ctx.lineWidth = isChampion ? 2.4 : 1.2;
    ctx.beginPath();
    ctx.moveTo(15, 0); ctx.lineTo(7, -8); ctx.lineTo(-12, -7); ctx.lineTo(-15, 0); ctx.lineTo(-12, 7); ctx.lineTo(7, 8);
    ctx.closePath(); ctx.fill(); ctx.stroke();
    ctx.shadowBlur = 0;
    ctx.fillStyle = 'rgba(5,18,34,.82)';
    ctx.fillRect(-4, -5, 9, 10);
    ctx.fillStyle = '#fff';
    ctx.fillRect(11, -6, 3, 3); ctx.fillRect(11, 3, 3, 3);
    ctx.restore();
  }

  function draw() {
    if (!view.width) return;
    computeView();
    ctx.setTransform(view.dpr, 0, 0, view.dpr, 0, 0);
    const gradient = ctx.createRadialGradient(view.width * 0.5, view.height * 0.42, 60, view.width * 0.5, view.height * 0.5, Math.max(view.width, view.height));
    gradient.addColorStop(0, '#10213c');
    gradient.addColorStop(1, '#060d19');
    ctx.fillStyle = gradient;
    ctx.fillRect(0, 0, view.width, view.height);

    ctx.strokeStyle = 'rgba(105,145,200,.09)';
    ctx.lineWidth = 1;
    const grid = 46;
    for (let x = (view.offsetX % grid); x < view.width; x += grid) {
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, view.height); ctx.stroke();
    }
    for (let y = (view.offsetY % grid); y < view.height; y += grid) {
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(view.width, y); ctx.stroke();
    }

    const track = editor ? editor.built : sim.track;
    ctx.beginPath(); pathFromPoints(track.outer); pathFromPoints(track.inner);
    ctx.fillStyle = track.grip < 0.6 ? '#203650' : '#1b2c46';
    ctx.fill('evenodd');
    ctx.beginPath(); pathFromPoints(track.outer);
    ctx.strokeStyle = 'rgba(238,246,255,.88)'; ctx.lineWidth = 3; ctx.stroke();
    ctx.beginPath(); pathFromPoints(track.inner);
    ctx.strokeStyle = 'rgba(94,224,210,.72)'; ctx.lineWidth = 2.4; ctx.stroke();
    ctx.beginPath();
    track.samples.forEach((sample, index) => {
      const [x, y] = toScreen([sample.x, sample.y]);
      if (index === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.closePath();
    ctx.setLineDash([8, 10]);
    ctx.strokeStyle = 'rgba(180,205,240,.28)'; ctx.lineWidth = 1.4; ctx.stroke();
    ctx.setLineDash([]);

    const start = track.samples[0];
    const half = track.width / 2;
    const [sx1, sy1] = toScreen([start.x + start.nx * half, start.y + start.ny * half]);
    const [sx2, sy2] = toScreen([start.x - start.nx * half, start.y - start.ny * half]);
    ctx.beginPath(); ctx.moveTo(sx1, sy1); ctx.lineTo(sx2, sy2);
    ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 5; ctx.stroke();
    ctx.beginPath(); ctx.moveTo(sx1, sy1); ctx.lineTo(sx2, sy2);
    ctx.strokeStyle = '#0b1220'; ctx.setLineDash([7, 7]); ctx.lineWidth = 5; ctx.stroke(); ctx.setLineDash([]);

    if ($('showTrails').checked) {
      for (const car of sim.cars) {
        if (car.trail.length < 2) continue;
        ctx.beginPath();
        car.trail.forEach((point, index) => {
          const [x, y] = toScreen([point.x, point.y]);
          if (index === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.strokeStyle = car === sim.champion ? 'rgba(94,224,210,.72)' : 'rgba(120,170,230,.28)';
        ctx.lineWidth = car === sim.champion ? 3 : 2;
        ctx.stroke();
      }
    }

    if ($('showSensors').checked && sim.champion && sim.champion.alive) {
      const car = sim.champion;
      const fov = settings.sensorFov * Math.PI / 180;
      car.sensorDistances.forEach((distance, index) => {
        const ratio = car.sensorDistances.length === 1 ? 0 : index / (car.sensorDistances.length - 1) - 0.5;
        const angle = car.angle + ratio * fov;
        const [x1, y1] = toScreen([car.x, car.y]);
        const [x2, y2] = toScreen([car.x + Math.cos(angle) * distance, car.y + Math.sin(angle) * distance]);
        ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2);
        ctx.strokeStyle = distance < 42 ? 'rgba(255,113,134,.9)' : 'rgba(94,224,210,.52)';
        ctx.lineWidth = 1.5; ctx.stroke();
        ctx.beginPath(); ctx.arc(x2, y2, 3, 0, TAU); ctx.fillStyle = '#dff8ff'; ctx.fill();
      });
    }

    const ordered = sim.cars.slice().sort((a, b) => (a === sim.champion) - (b === sim.champion));
    for (const car of ordered) drawCar(car, car === sim.champion);

    if (editor) {
      editor.track.points.forEach((point, index) => {
        const [x, y] = toScreen(point);
        ctx.beginPath(); ctx.arc(x, y, index === editor.selected ? 13 : 10, 0, TAU);
        ctx.fillStyle = index === editor.selected ? '#ffc857' : '#4da3ff';
        ctx.fill(); ctx.strokeStyle = '#fff'; ctx.lineWidth = 2.5; ctx.stroke();
        ctx.fillStyle = '#07111f'; ctx.font = '700 11px sans-serif';
        ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
        ctx.fillText(String(index + 1), x, y + 0.5);
      });
    }
  }

  function setupHiDpiCanvas(element, fallbackHeight) {
    const rect = element.getBoundingClientRect();
    const width = Math.max(280, rect.width || element.clientWidth || 340);
    const height = Math.max(120, rect.height || fallbackHeight);
    const dpr = clamp(window.devicePixelRatio || 1, 1, 2);
    if (element.width !== Math.round(width * dpr) || element.height !== Math.round(height * dpr)) {
      element.width = Math.round(width * dpr);
      element.height = Math.round(height * dpr);
    }
    const context = element.getContext('2d');
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { context, width, height };
  }

  function drawNetwork() {
    const { context, width, height } = setupHiDpiCanvas(networkCanvas, 270);
    context.clearRect(0, 0, width, height);
    const car = sim.champion;
    if (!car || !car.activations.length) {
      context.fillStyle = '#9db0ca'; context.font = '14px sans-serif';
      context.fillText('开始训练后显示冠军网络。', 16, 30);
      return;
    }
    const layers = car.activations;
    const positions = layers.map((layer, layerIndex) => {
      const x = 34 + layerIndex * ((width - 68) / Math.max(1, layers.length - 1));
      return layer.map((value, index) => {
        const y = layer.length === 1 ? height / 2 : 24 + index * ((height - 48) / (layer.length - 1));
        return { x, y, value };
      });
    });
    for (let layerIndex = 0; layerIndex < layers.length - 1; layerIndex++) {
      const weights = car.brain.layers[layerIndex].weights;
      positions[layerIndex + 1].forEach((target, neuron) => {
        positions[layerIndex].forEach((source, input) => {
          const weight = weights[neuron][input];
          const strength = clamp(Math.abs(weight) / 2.4, 0.04, 0.72);
          context.beginPath(); context.moveTo(source.x, source.y); context.lineTo(target.x, target.y);
          context.strokeStyle = weight >= 0 ? `rgba(77,163,255,${strength})` : `rgba(255,113,134,${strength})`;
          context.lineWidth = 0.6 + strength * 2.2;
          context.stroke();
        });
      });
    }
    const labels = ['输入', ...Array.from({ length: layers.length - 2 }, (_, i) => `隐藏 ${i + 1}`), '输出'];
    positions.forEach((layer, layerIndex) => {
      context.fillStyle = '#7186a5'; context.font = '11px sans-serif'; context.textAlign = 'center';
      context.fillText(labels[layerIndex], layer[0].x, 13);
      layer.forEach(node => {
        const intensity = clamp(Math.abs(node.value), 0, 1);
        context.beginPath(); context.arc(node.x, node.y, 7 + intensity * 4, 0, TAU);
        context.fillStyle = node.value >= 0
          ? `rgba(94,224,210,${0.25 + intensity * 0.75})`
          : `rgba(255,113,134,${0.25 + intensity * 0.75})`;
        context.fill(); context.strokeStyle = 'rgba(255,255,255,.75)'; context.lineWidth = 1; context.stroke();
      });
    });
  }

  function drawHistory() {
    const { context, width, height } = setupHiDpiCanvas(historyCanvas, 150);
    context.clearRect(0, 0, width, height);
    context.strokeStyle = 'rgba(120,155,205,.22)';
    context.strokeRect(34.5, 12.5, width - 48, height - 42);
    if (!sim.history.length) {
      context.fillStyle = '#9db0ca'; context.font = '13px sans-serif';
      context.fillText('完成第一代后出现曲线。', 44, 38);
      return;
    }
    const values = sim.history.flatMap(item => [item.bestFitness, item.meanFitness]);
    let min = Math.min(...values), max = Math.max(...values);
    if (max - min < 1) { max += 1; min -= 1; }
    const plot = (key, color, lineWidth) => {
      context.beginPath();
      sim.history.forEach((item, index) => {
        const x = 34 + (sim.history.length === 1 ? 0 : index / (sim.history.length - 1)) * (width - 48);
        const y = 12 + (1 - (item[key] - min) / (max - min)) * (height - 42);
        if (index === 0) context.moveTo(x, y); else context.lineTo(x, y);
      });
      context.strokeStyle = color; context.lineWidth = lineWidth; context.stroke();
    };
    plot('meanFitness', 'rgba(157,176,202,.72)', 1.6);
    plot('bestFitness', '#4da3ff', 2.6);
    context.fillStyle = '#7186a5'; context.font = '11px sans-serif';
    context.fillText(`第 ${sim.history[0].generation} 代`, 34, height - 12);
    context.textAlign = 'right';
    context.fillText(`第 ${sim.history[sim.history.length - 1].generation} 代`, width - 14, height - 12);
    context.textAlign = 'left';
    context.fillText(Math.round(max).toLocaleString(), 2, 22);
    context.fillText(Math.round(min).toLocaleString(), 2, height - 30);
  }

  function updatePanels() {
    const champion = sim.champion;
    const ranked = sim.rankedCars();
    const meanFitness = ranked.length ? ranked.reduce((sum, car) => sum + car.fitness, 0) / ranked.length : 0;
    $('statGeneration').textContent = sim.generation;
    $('statAlive').textContent = `${sim.aliveCars().length} / ${sim.cars.length}`;
    $('statBest').textContent = champion ? `${formatMeters(champion.maxProgress)}${champion.laps ? ` · ${champion.laps} 圈` : ''}` : '—';
    $('statHistoryBest').textContent = sim.bestEver ? formatMeters(sim.bestEver.progress) : '—';
    $('statSpeed').textContent = champion ? `${Math.round((champion.speed || 0) * 0.36)} km/h` : '—';
    $('statLap').textContent = sim.bestEver && sim.bestEver.bestLapTime ? formatTime(sim.bestEver.bestLapTime) : champion && champion.bestLapTime ? formatTime(champion.bestLapTime) : '—';
    $('statMeanFitness').textContent = Math.round(meanFitness).toLocaleString();
    $('statStatus').textContent = editor ? '编辑赛道' : manualMode ? '手动驾驶' : running ? `训练 ${sim.time.toFixed(1)}s` : '待命';
    $('championMeta').textContent = champion
      ? `${championLabel} · 第 ${sim.generation} 代 · 适应度 ${Math.round(champion.fitness).toLocaleString()}`
      : '暂无冠军';
    if (champion) {
      $('outSteer').textContent = champion.outputs[0].toFixed(2);
      $('outThrottle').textContent = champion.outputs[1].toFixed(2);
      $('outHandbrake').textContent = champion.handbrake.toFixed(2);
      $('outSlip').textContent = `${Math.round((champion.slipAngle || 0) * 180 / Math.PI)}°`;
      const readout = $('sensorReadout');
      readout.innerHTML = '';
      champion.sensorDistances.forEach((distance, index) => {
        const row = document.createElement('div');
        row.className = 'meter-row';
        const percent = clamp(distance / settings.sensorRange * 100, 0, 100);
        row.innerHTML = `<span>传感器 ${index + 1}</span><span class="meter"><i style="width:${percent}%"></i></span><output>${Math.round(distance)} m</output>`;
        readout.appendChild(row);
      });
      const breakdown = $('fitnessBreakdown');
      breakdown.innerHTML = '';
      for (const [key, value] of Object.entries(champion.fitnessParts)) {
        const row = document.createElement('div');
        row.className = `breakdown-row${value < 0 ? ' negative' : ''}`;
        row.innerHTML = `<span>${FITNESS_LABELS[key] || key}</span><strong>${value >= 0 ? '+' : ''}${Math.round(value).toLocaleString()}</strong>`;
        breakdown.appendChild(row);
      }
    }
  }
  function updateAllPanels() { updatePanels(); draw(); drawNetwork(); drawHistory(); }

  function manualInput() {
    const has = name => manualKeys.has(name) || manualTouch.has(name);
    return {
      steering: (has('right') ? 1 : 0) - (has('left') ? 1 : 0),
      throttle: has('gas') ? 1 : has('brake') ? -1 : 0,
      handbrake: has('handbrake')
    };
  }

  function advance(seconds) {
    const step = 1 / 60;
    let remaining = seconds;
    while (remaining > 0) {
      const dt = Math.min(step, remaining);
      const finished = sim.step(dt, manualMode ? manualInput() : null);
      remaining -= dt;
      if (finished && !manualMode) {
        sim.finishGeneration();
        accumulator = 0;
        break;
      }
      if (manualMode && sim.cars[0] && !sim.cars[0].alive) {
        sim.spawnPopulation(sim.cars.map(car => car.brain));
        break;
      }
    }
  }

  function frame(now) {
    const elapsed = clamp((now - lastFrame) / 1000, 0, 0.08);
    lastFrame = now;
    if (running && !editor) {
      accumulator += elapsed * Number($('simSpeedSelect').value || 1);
      const maxAdvance = manualMode ? 0.12 : 0.55;
      advance(Math.min(accumulator, maxAdvance));
      accumulator = 0;
      updatePanels();
      drawNetwork();
    }
    draw();
    requestAnimationFrame(frame);
  }

  function startEditor() {
    editor = {
      track: deepClone(currentTrackDef),
      built: buildTrack(currentTrackDef),
      selected: 0,
      dragging: false
    };
    editor.track.id = currentTrackDef.builtin ? `custom-${Date.now()}` : currentTrackDef.id;
    editor.track.builtin = false;
    editor.track.description = '自定义赛道';
    running = false;
    $('editorBar').hidden = false;
    document.querySelector('[data-tab="track"]').click();
    syncControlOutputs();
    updateTransport(); updateAllPanels();
    setMessage('trackMessage', '编辑中：拖动控制点，完成后点“应用”或“保存赛道”。');
  }
  function refreshEditor() {
    if (!editor) return;
    editor.built = buildTrack(editor.track);
    syncControlOutputs();
    draw();
  }
  function cancelEditor(announce = true) {
    if (!editor) return;
    editor = null;
    $('editorBar').hidden = true;
    syncControlOutputs();
    updateAllPanels();
    if (announce) setMessage('trackMessage', '已取消编辑，赛道未改变。');
  }
  function applyEditor(save = false) {
    if (!editor) return false;
    const name = $('trackName').value.trim() || editor.track.name || '自定义赛道';
    editor.track.name = name;
    const validation = validateTrackDefinition(editor.track);
    if (!validation.ok) {
      setMessage('trackMessage', validation.errors.join(' '), true);
      return false;
    }
    currentTrackDef = deepClone(editor.track);
    if (save) {
      const existing = savedTracks.findIndex(track => track.id === currentTrackDef.id);
      if (existing >= 0) savedTracks[existing] = deepClone(currentTrackDef);
      else savedTracks.push(deepClone(currentTrackDef));
      persistCollections();
    }
    editor = null;
    $('editorBar').hidden = true;
    sim.setTrack(currentTrackDef);
    running = false; manualMode = false;
    refreshTrackSelectors(); updateTransport(); updateAllPanels();
    setMessage('trackMessage', save ? `赛道「${name}」已保存到本机。` : `已应用赛道「${name}」。`);
    return true;
  }

  function canvasPoint(event) {
    const rect = canvas.getBoundingClientRect();
    return [event.clientX - rect.left, event.clientY - rect.top];
  }
  canvas.addEventListener('pointerdown', event => {
    if (!editor) return;
    event.preventDefault();
    canvas.setPointerCapture(event.pointerId);
    const [x, y] = canvasPoint(event);
    let bestIndex = -1, bestDistance = 34;
    editor.track.points.forEach((point, index) => {
      const [px, py] = toScreen(point);
      const distance = hypot(x - px, y - py);
      if (distance < bestDistance) { bestDistance = distance; bestIndex = index; }
    });
    if (bestIndex >= 0) {
      editor.selected = bestIndex;
      editor.dragging = true;
      draw();
    }
  });
  canvas.addEventListener('pointermove', event => {
    if (!editor || !editor.dragging) return;
    event.preventDefault();
    const [x, y] = canvasPoint(event);
    const [wx, wy] = toWorld(x, y);
    editor.track.points[editor.selected] = [clamp(wx, 20, 880), clamp(wy, 20, 650)];
    refreshEditor();
  });
  const stopDragging = event => {
    if (editor) editor.dragging = false;
    if (event && event.pointerId !== undefined && canvas.hasPointerCapture(event.pointerId)) {
      canvas.releasePointerCapture(event.pointerId);
    }
  };
  canvas.addEventListener('pointerup', stopDragging);
  canvas.addEventListener('pointercancel', stopDragging);
  canvas.addEventListener('dblclick', event => {
    if (!editor) return;
    const [x, y] = canvasPoint(event);
    const world = toWorld(x, y);
    editor.track.points.splice(editor.selected + 1, 0, [clamp(world[0], 20, 880), clamp(world[1], 20, 650)]);
    editor.selected += 1;
    refreshEditor();
  });
  canvas.addEventListener('touchmove', event => { if (editor) event.preventDefault(); }, { passive: false });

  document.querySelectorAll('[data-tab]').forEach(button => {
    button.addEventListener('click', () => {
      document.querySelectorAll('[data-tab]').forEach(item => item.setAttribute('aria-selected', String(item === button)));
      document.querySelectorAll('[data-page]').forEach(page => page.classList.toggle('active', page.dataset.page === button.dataset.tab));
      requestAnimationFrame(() => { drawNetwork(); drawHistory(); });
    });
  });

  $('startPauseBtn').addEventListener('click', () => {
    running = !running;
    updateTransport(); updatePanels();
  });
  $('stepGenBtn').addEventListener('click', () => {
    running = false; manualMode = false;
    const record = sim.runGeneration();
    championLabel = `第 ${record.generation} 代冠军后代`;
    updateTransport(); updateAllPanels();
  });
  $('restartBtn').addEventListener('click', () => {
    sim = new RacingSimulation({ track: currentTrackDef, settings, seed: Date.now() % 2147483647 });
    championLabel = '随机种群';
    running = false; manualMode = false;
    updateTransport(); updateAllPanels();
  });
  $('manualBtn').addEventListener('click', () => {
    manualMode = !manualMode;
    if (manualMode) {
      running = true;
      sim.spawnPopulation(sim.cars.map(car => car.brain));
    }
    updateTransport(); updateAllPanels();
  });
  $('demoBrainBtn').addEventListener('click', () => {
    const demo = createDemoBrain(settings);
    sim.resetEvolution([demo]);
    championLabel = '演示脑（手工权重）';
    running = true; manualMode = false;
    updateTransport(); updateAllPanels();
    setMessage('saveMessage', '已载入演示脑：这是手工权重，不是进化成果。');
  });
  $('trackSelect').addEventListener('change', event => {
    const track = allTracks().find(item => item.id === event.target.value);
    if (track) selectTrack(track);
  });
  $('presetSelect').addEventListener('change', event => {
    const preset = PRESETS[event.target.value];
    if (!preset) return;
    settings.preset = event.target.value;
    settings.weights = { ...preset.weights };
    sim.settings = normalizeSettings(settings);
    $('presetNote').textContent = preset.label;
    if (event.target.value === 'drift' && currentTrackDef.id !== 'ice') {
      const ice = BUILTIN_TRACKS.find(track => track.id === 'ice');
      if (ice) selectTrack(ice);
    }
    persistSettings(); syncControlOutputs(); updatePanels();
  });
  $('checkpointSense').addEventListener('change', event => {
    pendingArchitecture = { ...settings, checkpointSense: event.target.checked, weights: { ...settings.weights } };
    const dialog = $('architectureDialog');
    if (typeof dialog.showModal === 'function' && !dialog.open) dialog.showModal();
    else applyArchitecture('migrate');
  });
  $('architectureMigrateBtn').addEventListener('click', () => applyArchitecture('migrate'));
  $('architectureResetBtn').addEventListener('click', () => applyArchitecture('reset'));
  $('architectureDialog').addEventListener('cancel', () => {
    pendingArchitecture = null;
    syncControlOutputs();
  });
  $('cameraSelect').addEventListener('change', draw);
  $('showSensors').addEventListener('change', draw);
  $('showTrails').addEventListener('change', draw);

  $('trackWidth').addEventListener('input', event => {
    const value = Number(event.target.value);
    if (!editor) startEditor();
    editor.track.width = value;
    refreshEditor();
  });
  $('trackGrip').addEventListener('input', event => {
    const value = Number(event.target.value);
    if (!editor) startEditor();
    editor.track.grip = value;
    refreshEditor();
  });
  $('editTrackBtn').addEventListener('click', startEditor);
  $('validateTrackBtn').addEventListener('click', () => {
    const target = editor ? editor.track : currentTrackDef;
    const validation = validateTrackDefinition(target);
    setMessage('trackMessage', validation.ok ? `校验通过：长度 ${formatMeters(validation.length)}，可以应用。` : validation.errors.join(' '), !validation.ok);
  });
  $('editorAddBtn').addEventListener('click', () => {
    if (!editor) return;
    const a = editor.track.points[editor.selected];
    const b = editor.track.points[(editor.selected + 1) % editor.track.points.length];
    editor.track.points.splice(editor.selected + 1, 0, [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]);
    editor.selected += 1;
    refreshEditor();
  });
  $('editorDeleteBtn').addEventListener('click', () => {
    if (!editor) return;
    if (editor.track.points.length <= 5) {
      setMessage('trackMessage', '至少保留 5 个控制点。', true);
      return;
    }
    editor.track.points.splice(editor.selected, 1);
    editor.selected = Math.max(0, editor.selected - 1);
    refreshEditor();
  });
  $('editorApplyBtn').addEventListener('click', () => applyEditor(false));
  $('editorCancelBtn').addEventListener('click', () => cancelEditor(true));
  $('saveTrackBtn').addEventListener('click', () => {
    if (!editor) startEditor();
    applyEditor(true);
  });
  $('exportTrackBtn').addEventListener('click', () => {
    const track = editor ? { ...editor.track, name: $('trackName').value.trim() || editor.track.name } : currentTrackDef;
    const payload = { type: 'neuro-racing-track', version: APP_VERSION, track };
    $('jsonBox').value = JSON.stringify(payload, null, 2);
    document.querySelector('[data-tab="save"]').click();
    setMessage('saveMessage', '赛道 JSON 已放入文本框，可复制或下载。');
  });

  $('saveBrainBtn').addEventListener('click', () => {
    const champion = sim.bestEver
      ? { brain: sim.bestEver.brain, fitness: sim.bestEver.fitness }
      : sim.champion;
    if (!champion) return;
    const name = $('saveName').value.trim() || `冠军脑 ${new Date().toLocaleString('zh-CN')}`;
    savedBrains.unshift({
      id: `brain-${Date.now()}`, name, brain: cloneBrain(champion.brain),
      architecture: champion.brain.architecture, fitness: champion.fitness,
      trackName: currentTrackDef.name, savedAt: new Date().toISOString()
    });
    savedBrains = savedBrains.slice(0, 40);
    persistCollections(); renderSaveLists();
    setMessage('saveMessage', `已保存大脑「${name}」到本机浏览器。`);
  });
  $('saveExperimentBtn').addEventListener('click', () => {
    const name = $('saveName').value.trim() || `实验 ${new Date().toLocaleString('zh-CN')}`;
    savedExperiments.unshift({
      id: `experiment-${Date.now()}`, name, settings: deepClone(settings),
      trackId: currentTrackDef.id, trackName: currentTrackDef.name,
      savedAt: new Date().toISOString()
    });
    savedExperiments = savedExperiments.slice(0, 40);
    persistCollections(); renderSaveLists();
    setMessage('saveMessage', `已保存实验「${name}」。`);
  });
  $('exportBrainBtn').addEventListener('click', () => {
    const champion = sim.bestEver
      ? { brain: sim.bestEver.brain, fitness: sim.bestEver.fitness }
      : sim.champion;
    if (!champion) return;
    $('jsonBox').value = JSON.stringify({
      type: 'neuro-racing-brain', version: APP_VERSION,
      name: $('saveName').value.trim() || championLabel,
      brain: champion.brain, fitness: champion.fitness, trackName: currentTrackDef.name
    }, null, 2);
    setMessage('saveMessage', '冠军大脑 JSON 已放入文本框。');
  });
  $('downloadJsonBtn').addEventListener('click', () => {
    const text = $('jsonBox').value.trim();
    if (!text) { setMessage('saveMessage', '文本框里还没有 JSON。', true); return; }
    try { JSON.parse(text); } catch (error) {
      setMessage('saveMessage', `JSON 格式错误：${error.message}`, true); return;
    }
    downloadText('neuro-racing-lab.json', text);
  });
  function importJsonText(text) {
    let payload;
    try { payload = JSON.parse(text); } catch (error) {
      setMessage('saveMessage', `JSON 格式错误：${error.message}`, true);
      return;
    }
    if (payload.type === 'neuro-racing-brain' || payload.brain) {
      const brain = payload.brain || payload;
      const validation = validateBrain(brain);
      if (!validation.ok) { setMessage('saveMessage', validation.errors.join(' '), true); return; }
      loadBrain({ name: payload.name || '导入大脑', brain });
      return;
    }
    if (payload.type === 'neuro-racing-track' || payload.track) {
      const track = payload.track || payload;
      const validation = validateTrackDefinition(track);
      if (!validation.ok) { setMessage('saveMessage', validation.errors.join(' '), true); return; }
      track.id = track.id && !BUILTIN_TRACKS.some(item => item.id === track.id) ? track.id : `custom-${Date.now()}`;
      track.builtin = false;
      const existing = savedTracks.findIndex(item => item.id === track.id);
      if (existing >= 0) savedTracks[existing] = deepClone(track); else savedTracks.push(deepClone(track));
      persistCollections();
      selectTrack(track);
      setMessage('saveMessage', `已导入并切换到赛道「${track.name || '自定义赛道'}」。`);
      return;
    }
    if (payload.type === 'neuro-racing-experiment' || payload.settings) {
      loadExperiment({
        name: payload.name || '导入实验', settings: payload.settings,
        trackId: payload.trackId, trackName: payload.trackName
      });
      return;
    }
    setMessage('saveMessage', '无法识别这个 JSON：需要大脑、赛道或实验格式。', true);
  }
  $('importJsonBtn').addEventListener('click', () => importJsonText($('jsonBox').value));
  $('importFile').addEventListener('change', async event => {
    const file = event.target.files && event.target.files[0];
    if (!file) return;
    const text = await file.text();
    $('jsonBox').value = text;
    importJsonText(text);
    event.target.value = '';
  });

  document.querySelectorAll('[data-manual]').forEach(button => {
    const name = button.dataset.manual;
    const press = event => {
      event.preventDefault();
      manualTouch.add(name);
      button.classList.add('active');
      button.setPointerCapture(event.pointerId);
    };
    const release = event => {
      event.preventDefault();
      manualTouch.delete(name);
      button.classList.remove('active');
    };
    button.addEventListener('pointerdown', press);
    button.addEventListener('pointerup', release);
    button.addEventListener('pointercancel', release);
    button.addEventListener('lostpointercapture', release);
  });

  const keyMap = {
    ArrowLeft: 'left', KeyA: 'left', ArrowRight: 'right', KeyD: 'right',
    ArrowUp: 'gas', KeyW: 'gas', ArrowDown: 'brake', KeyS: 'brake',
    ShiftLeft: 'handbrake', ShiftRight: 'handbrake'
  };
  window.addEventListener('keydown', event => {
    if (event.target.matches('input, textarea, select')) return;
    if (event.code === 'Space') {
      event.preventDefault();
      running = !running; updateTransport(); updatePanels();
      return;
    }
    if (event.code === 'KeyM') { $('manualBtn').click(); return; }
    const action = keyMap[event.code];
    if (action) {
      manualKeys.add(action);
      if (manualMode) event.preventDefault();
    }
  });
  window.addEventListener('keyup', event => {
    const action = keyMap[event.code];
    if (action) manualKeys.delete(action);
  });
  window.addEventListener('blur', () => { manualKeys.clear(); manualTouch.clear(); });
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
      lastFrame = performance.now();
      accumulator = 0;
      manualKeys.clear(); manualTouch.clear();
    }
  });
  let resizeTimer = 0;
  window.addEventListener('resize', () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(resizeCanvas, 80);
  });
  window.addEventListener('orientationchange', () => setTimeout(resizeCanvas, 160));

  createControls('evolutionControls', CONTROL_DEFS.evolution, 'evolution');
  createControls('networkControls', CONTROL_DEFS.network, 'network');
  createControls('fitnessControls', CONTROL_DEFS.fitness, 'fitness');
  $('presetSelect').value = PRESETS[settings.preset] ? settings.preset : 'balanced';
  $('presetNote').textContent = PRESETS[settings.preset] ? PRESETS[settings.preset].label : '自定义权重';
  refreshTrackSelectors();
  renderSaveLists();
  syncControlOutputs();
  updateTransport();
  resizeCanvas();
  updateAllPanels();
  requestAnimationFrame(frame);
}

if (typeof document !== 'undefined') {
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', initApp);
  else initApp();
}
if (typeof module !== 'undefined' && module.exports) {
  module.exports = {
    APP_VERSION, DEFAULT_SETTINGS, PRESETS, BUILTIN_TRACKS,
    buildTrack, validateTrackDefinition, validateBrain, validateSettings,
    normalizeSettings, layerSizes, randomBrain, createDemoBrain,
    migrateBrain, mutateBrain, crossoverBrains, forwardBrain,
    RacingSimulation, seededRandom
  };
}
