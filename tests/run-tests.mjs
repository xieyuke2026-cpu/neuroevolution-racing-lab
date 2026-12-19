import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const core = require('../app.js');
const {
  APP_VERSION, DEFAULT_SETTINGS, PRESETS, BUILTIN_TRACKS,
  buildTrack, validateTrackDefinition, validateBrain, validateSettings,
  normalizeSettings, createDemoBrain, RacingSimulation
} = core;

assert.equal(APP_VERSION, '1.0.0');
assert.equal(BUILTIN_TRACKS.length, 4);
for (const track of BUILTIN_TRACKS) {
  const validation = validateTrackDefinition(track);
  assert.equal(validation.ok, true, `${track.name}: ${validation.errors.join(' ')}`);
  assert.ok(buildTrack(track).length > 1000, `${track.name} length`);
}

const settings = normalizeSettings(DEFAULT_SETTINGS);
assert.equal(validateSettings(settings).ok, true);
assert.equal(validateSettings({ ...settings, population: 999 }).ok, false);

const demo = createDemoBrain(settings);
assert.equal(validateBrain(demo, settings).ok, true);
assert.equal(validateBrain({ architecture: [1, 2, 3], layers: [] }).ok, false);
assert.equal(validateTrackDefinition({
  name: 'bad', width: 100, grip: 1,
  points: [[100,100],[700,100],[100,500],[700,500],[400,300]]
}).ok, false, 'self-intersecting / sharp track rejected');

function runEvolution(seed, generations = 6, overrides = {}, track = BUILTIN_TRACKS[0]) {
  const sim = new RacingSimulation({
    track,
    settings: normalizeSettings({ ...settings, ...overrides }),
    seed
  });
  const records = [];
  for (let i = 0; i < generations; i++) records.push(sim.runGeneration());
  return { sim, records };
}

const evolutionResults = [];
for (const seed of [11, 67, 2026, 31415, 987654]) {
  const { records } = runEvolution(seed, 6);
  evolutionResults.push({ seed, first: records[0].bestProgress, best: Math.max(...records.map(r => r.bestProgress)), laps: Math.max(...records.map(r => r.bestLaps)) });
  assert.ok(records[0].bestProgress > 120, `seed ${seed} first generation should move: ${records[0].bestProgress}`);
  assert.ok(Math.max(...records.map(r => r.bestProgress)) > 650, `seed ${seed} should visibly learn within 6 generations`);
}
console.log('default evolution', evolutionResults);

const driftSettings = normalizeSettings({
  ...settings,
  preset: 'drift',
  weights: PRESETS.drift.weights
});
const driftSim = new RacingSimulation({ track: BUILTIN_TRACKS[1], settings: driftSettings, seed: 4242 });
for (let generation = 0; generation < 6; generation++) driftSim.runGeneration();
const bestDriftTime = Math.max(...driftSim.history.map(r => r.bestDriftTime || 0));
console.log('drift preset', {
  generation: driftSim.generation,
  history: driftSim.history.map(r => Math.round(r.bestProgress)),
  bestDriftTime: Number(bestDriftTime.toFixed(2))
});
assert.ok(Math.max(...driftSim.history.map(r => r.bestProgress)) > 420, 'drift preset should progress on ice');
assert.ok(bestDriftTime > 0.8, 'drift preset should produce measurable drifting on ice');

for (const track of BUILTIN_TRACKS) {
  const sim = new RacingSimulation({ track, settings, seed: 777, brains: [demo] });
  let steps = 0;
  while (sim.cars[0].alive && sim.cars[0].laps < 1 && steps < 60 * 75) {
    sim.step(1 / 60);
    steps += 1;
  }
  console.log('demo brain', track.name, {
    progress: Math.round(sim.cars[0].maxProgress),
    trackLength: Math.round(sim.track.length),
    laps: sim.cars[0].laps,
    alive: sim.cars[0].alive,
    deathReason: sim.cars[0].deathReason
  });
  assert.ok(sim.cars[0].maxProgress > sim.track.length * 0.72, `demo brain should make major progress on ${track.name}`);
}

console.log('ALL TESTS PASSED');
