// Run with node; executes extracted maintained functions, no WebGL/browser.
const fs = require('fs');
const vm = require('vm');
const assert = require('assert/strict');
const path = require('path');
const source = fs.readFileSync(path.join(__dirname, '../../webdemo/app.js'), 'utf8');
function actual(name) {
  const begin = source.indexOf(`function ${name}(`);
  assert(begin >= 0);
  return source.slice(begin, source.indexOf('\n}', begin) + 2);
}
let now = 10000, cleanups = 0;
class Spark {
  constructor() { this.lodIds = new Map(); this.pager = {}; }
  async cleanupLodTrees(worker) {
    assert.equal(worker, 'actual-worker'); cleanups++;
    for (const [key, record] of this.lodIds) if (record.lastTouched <= now - 3000) this.lodIds.delete(key);
    return 'original-cleanup-result';
  }
}
const context = { SparkRenderer: Spark, renderer: {}, LOD_SPLAT_COUNT: 1500000,
  performance: { now: () => now }, paneState: { compare: false },
  paneA: { runIndex: 0, recon: 'model' }, paneB: { runIndex: 1, recon: 'model' }, runs: [] };
vm.createContext(context);
vm.runInContext(['pagerCompatible','splatLodStorages','installActiveLodLease','makeSpark']
  .map(actual).join('\n') + '\nthis.make = makeSpark;', context);
const spark = context.make(), other = context.make(), scene = {};
const packed = {}, ext = {}, paged = { pager: spark.pager };
const mesh = { parent: scene, visible: true, userData: { splatReady: true },
  packedSplats: { lodSplats: packed }, extSplats: { lodSplats: ext }, paged };
context.runs.push({ spark, scene, splatMeshes: new Map([['model', mesh]]) });
async function expired() {
  for (const storage of [packed, ext, paged]) spark.lodIds.set(storage, { lastTouched: 0 });
  return spark.cleanupLodTrees('actual-worker');
}
(async () => {
  assert.equal(await expired(), 'original-cleanup-result');
  assert.equal(spark.lodIds.size, 3); // active, correctly owned PLY/ext/paged survives
  assert.equal(spark.activeLodLease.expiredActivePrevented, 3);
  const idle = {}; spark.lodIds.set(idle, { lastTouched: 0 });
  await spark.cleanupLodTrees('actual-worker'); assert(!spark.lodIds.has(idle));
  for (const invalidate of [
    () => { mesh.visible = false; },
    () => { mesh.userData.splatReady = false; },
    () => { mesh.parent = {}; },
    () => { context.runs[0].spark = other; },
    () => { paged.pager = other.pager; },
  ]) {
    mesh.visible = true; mesh.userData.splatReady = true; mesh.parent = scene;
    context.runs[0].spark = spark; paged.pager = spark.pager;
    invalidate(); await expired(); assert.equal(spark.lodIds.size, 0);
  }
  // Once pane selection changes, no indefinite active lease is retained.
  mesh.visible = true; mesh.parent = scene; mesh.userData.splatReady = true;
  context.runs[0].spark = spark; paged.pager = spark.pager;
  await expired(); context.paneA.recon = 'none'; now += 4000;
  await spark.cleanupLodTrees('actual-worker'); assert.equal(spark.lodIds.size, 0);
  assert.equal(spark.activeLodLease.cleanupCalls, cleanups);
  console.log('Active LOD lease contracts passed; original cleanup and ownership preserved');
})().catch((error) => { console.error(error); process.exitCode = 1; });
