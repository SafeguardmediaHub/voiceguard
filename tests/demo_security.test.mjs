import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const here = path.dirname(fileURLToPath(import.meta.url));
const html = readFileSync(path.join(here, '..', 'VoiceGuard_LiveDemo (2).html'), 'utf8');

test('C2PA result text never enters an HTML parser', () => {
  const source = html.match(/function renderExplainability\(r\) \{[\s\S]*?\n\}\n\nfunction formatTime/);
  assert.ok(source, 'renderExplainability function not found');
  const marker = '<img src=x onerror=alert(1)>';
  let parsedMarker = false;
  const nodes = new Map();

  function node() {
    return {
      style: {},
      children: [],
      _html: '',
      set innerHTML(value) {
        this._html = value;
        if (String(value).includes(marker)) parsedMarker = true;
      },
      get innerHTML() { return this._html; },
      replaceChildren(...children) { this.children = children; },
      appendChild(child) { this.children.push(child); },
      textContent: '',
    };
  }

  const document = {
    getElementById(id) {
      if (!nodes.has(id)) nodes.set(id, node());
      return nodes.get(id);
    },
    createElement: () => node(),
    createTextNode: value => ({textContent: value}),
  };
  const render = vm.runInNewContext(source[0].replace(/\n\nfunction formatTime$/, '') + '\nrenderExplainability', {document});
  render({
    confidence: 0.5,
    flagged_segments: [{start_sec: 0, end_sec: 1, verdict: marker}],
    c2pa: {has_credentials: true, lean: 'neutral', summary: marker, claim_generator: marker},
    audit_id: 'synthetic',
    sha256: 'synthetic',
  });

  assert.equal(parsedMarker, false);
  assert.equal(nodes.get('ex-c2pa').children.filter(child => child.textContent.includes(marker)).length, 2);
  assert.ok(nodes.get('ex-segments').children.some(child => child.textContent.includes(marker)));
});

test('C2PA panel uses current backend fields and treats unknown validity as unverified', () => {
  const source = html.match(/function renderC2PA\(c\) \{[\s\S]*?\n\}\n\nfunction renderExplainability/);
  assert.ok(source);
  const marker = '<img src=x onerror=alert(1)>';
  let parsedMarker = false;
  const nodes = new Map();
  const node = () => ({
    children: [], classList: {add() {}, remove() {}}, _html: '', textContent: '',
    set innerHTML(value) { this._html = value; if (String(value).includes(marker)) parsedMarker = true; },
    get innerHTML() { return this._html; },
    appendChild(child) { this.children.push(child); },
  });
  const document = {
    getElementById(id) { if (!nodes.has(id)) nodes.set(id, node()); return nodes.get(id); },
    createElement: () => node(),
    createTextNode: value => ({textContent: value}),
  };
  const render = vm.runInNewContext(source[0].replace(/\n\nfunction renderExplainability$/, '') + '\nrenderC2PA', {document});
  render({has_credentials: true, ai_generated: true, valid: null, summary: marker, signer: marker});
  assert.equal(parsedMarker, false);
  assert.equal(nodes.get('c2paTitle').textContent, 'C2PA content credentials present');
  assert.equal(nodes.get('c2paDetail').textContent, marker);
  assert.ok(nodes.get('c2paMeta').children.some(row => row.children.some(child => child.textContent === marker)));
});

test('demo does not persist bearer keys in browser storage', () => {
  assert.doesNotMatch(html, /\blocalStorage\b/);
  assert.doesNotMatch(html, /\bsessionStorage\b/);
});
