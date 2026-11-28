// Tests the pure helpers embedded in dashboard/evaluations.html
// (between `// <pure-helpers>` and `// </pure-helpers>`).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const here = path.dirname(fileURLToPath(import.meta.url));
const html = readFileSync(path.join(here, '..', 'dashboard', 'evaluations.html'), 'utf8');
const block = html.match(/\/\/ <pure-helpers>([\s\S]*?)\/\/ <\/pure-helpers>/);
assert.ok(block, 'pure-helpers block not found in evaluations.html');
const H = new Function(block[1] + '\nreturn { groupFolderFiles, planFolder, cellClass, decisionOf, filterBatches, isBusy, adviceQuery };')();

test('adviceQuery builds the scope query string', () => {
  assert.equal(H.adviceQuery('', ''), '');
  assert.equal(H.adviceQuery('hausa', ''), '?set=hausa');
  assert.equal(H.adviceQuery('', 'phone_gsm'), '?channel=phone_gsm');
  assert.equal(H.adviceQuery('a b', 'x&y'), '?set=a%20b&channel=x%26y');
});

const f = (rel, size = 10) => ({ name: rel.split('/').pop(), webkitRelativePath: rel, size });

test('groups audio by parent folder and labels from the prefix', () => {
  const groups = H.groupFolderFiles([
    f('stress_set/fake_hausa__whatsapp/a__whatsapp__fam-1.ogg'),
    f('stress_set/fake_hausa__whatsapp/b__whatsapp__fam-2.OGG'),
    f('stress_set/real_podcast__clean/c.wav'),
    f('stress_set/manifest.csv'),
    f('stress_set/real_podcast__clean/README.txt'),
  ]);
  assert.deepEqual(groups.map(g => [g.folder, g.files.length, g.label, g.reason]), [
    ['fake_hausa__whatsapp', 2, 1, null],
    ['real_podcast__clean', 1, 0, null],
  ]);
});

test('folders without a real_/fake_ prefix get a reason and no label', () => {
  const [g] = H.groupFolderFiles([f('bias_audit_fakes/hausa/x.wav')]);
  assert.equal(g.folder, 'hausa');
  assert.equal(g.label, null);
  assert.match(g.reason, /real_|fake_/);
  const [bad] = H.groupFolderFiles([f('s/fake_Bad Name/x.wav')]);
  assert.equal(bad.label, null);
  const [long] = H.groupFolderFiles([f('s/fake_' + 'a'.repeat(80) + '/x.wav')]);
  assert.equal(long.label, null);
});

test('planFolder skips scored, reuses uploading, creates otherwise', () => {
  const batches = [
    { batch_id: 'eb_1', source: 'fake_hausa__whatsapp', status: 'complete' },
    { batch_id: 'eb_2', source: 'real_podcast__clean', status: 'uploading' },
    { batch_id: 'eb_3', source: 'fake_igbo__replay', status: 'running' },
    { batch_id: 'eb_4', source: 'fake_arabic__mp3_low', status: 'error' },
  ];
  assert.deepEqual(H.planFolder('fake_hausa__whatsapp', batches), { action: 'skip', batch_id: 'eb_1' });
  assert.deepEqual(H.planFolder('fake_igbo__replay', batches), { action: 'skip', batch_id: 'eb_3' });
  assert.deepEqual(H.planFolder('real_podcast__clean', batches), { action: 'reuse', batch_id: 'eb_2' });
  assert.deepEqual(H.planFolder('fake_arabic__mp3_low', batches), { action: 'create' });
  assert.deepEqual(H.planFolder('fake_new__clean', batches), { action: 'create' });
});

test('decisionOf maps stored status and split to one decision', () => {
  const d = (curation_status, dataset_split) => H.decisionOf({ curation_status, dataset_split });
  assert.equal(d('approved_for_training', 'train'), 'train');
  assert.equal(d('approved_for_training', 'validation'), 'validation');
  assert.equal(d('holdout_only', 'holdout'), 'holdout');
  assert.equal(d('rejected', null), 'reject');
  assert.equal(d('needs_label_review', null), 'not_reviewed');
  assert.equal(d(undefined, undefined), 'not_reviewed');
});

test('filterBatches matches name or source, case-insensitive', () => {
  const batches = [
    { name: 'Stress 2026-11-28 · fake_hausa__whatsapp', source: 'fake_hausa__whatsapp' },
    { name: 'September ElevenLabs check', source: 'elevenlabs_v3' },
  ];
  assert.equal(H.filterBatches(batches, '').length, 2);
  assert.equal(H.filterBatches(batches, '  ').length, 2);
  assert.deepEqual(H.filterBatches(batches, 'HAUSA').map(b => b.source), ['fake_hausa__whatsapp']);
  assert.deepEqual(H.filterBatches(batches, 'elevenlabs').map(b => b.source), ['elevenlabs_v3']);
  assert.equal(H.filterBatches(batches, 'zzz').length, 0);
});

test('isBusy is true only while scoring', () => {
  assert.equal(H.isBusy('queued'), true);
  assert.equal(H.isBusy('running'), true);
  assert.equal(H.isBusy('uploading'), false);
  assert.equal(H.isBusy('complete'), false);
});

test('cellClass', () => {
  assert.equal(H.cellClass(undefined), 'empty');
  assert.equal(H.cellClass({ rate: null, n: 0, weak: false }), 'empty');
  assert.equal(H.cellClass({ rate: 0.5, n: 10, weak: true }), 'weak');
  assert.equal(H.cellClass({ rate: 0.95, n: 10, weak: false }), 'ok');
});
