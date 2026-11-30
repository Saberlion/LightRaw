#!/usr/bin/env node
// Phone-space isolation gate (docs/HARMONYOS_PHONE_UI_P2.md §12.1).
//
// Shared files must not import the phone component space
// (src/components/phone/**) — the phone layout mounts through an explicit
// allowlist of mount points, and everything else stays unaware of it. This
// keeps upstream merges free of phone-branch conflicts.
//
// Usage: node scripts/check-phone-isolation.mjs [--report]

import { readdirSync, readFileSync, statSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const PHONE_DIR = path.join(ROOT, 'src', 'components', 'phone');

// Mount points are the ONLY shared files allowed to reference the phone space.
// Adding one is a design decision (P2 §12.1 rule 2) and must be justified in
// the PR description.
const MOUNT_POINTS = new Set([
  'src/App.tsx',
  'src/components/views/EditorView.tsx',
  'src/components/panel/Editor.tsx',
  'src/components/views/LibraryView.tsx',
]);

const reportOnly = process.argv.includes('--report');

const walk = (dir) => {
  const entries = [];
  for (const name of readdirSync(dir)) {
    const full = path.join(dir, name);
    const stat = statSync(full);
    if (stat.isDirectory()) {
      if (full === path.join(ROOT, 'node_modules')) continue;
      entries.push(...walk(full));
    } else if (/\.(ts|tsx)$/.test(name) && !/\.d\.ts$/.test(name)) {
      entries.push(full);
    }
  }
  return entries;
};

const rel = (file) => path.relative(ROOT, file).split(path.sep).join('/');
const isPhoneFile = (file) => !path.relative(path.join(ROOT, 'src', 'components', 'phone'), file).startsWith('..');

// Any import/export...from specifier that resolves inside the phone space.
// Relative paths are checked by resolution; bare "components/phone/..." (alias
// style) is caught textually as well.
const IMPORT_RE = /(?:import|export)[^'"`]*?from\s*['"`]([^'"`]+)['"`]/g;

const violations = [];
const files = walk(path.join(ROOT, 'src'));

for (const file of files) {
  const fileRel = rel(file);
  if (isPhoneFile(file)) continue; // phone space may import its own files
  const source = readFileSync(file, 'utf8');
  for (const match of source.matchAll(IMPORT_RE)) {
    const specifier = match[1];
    let resolved = null;
    if (specifier.startsWith('.')) {
      resolved = path.resolve(path.dirname(file), specifier);
    } else if (/^(components\/phone|@\/components\/phone)\b/.test(specifier)) {
      resolved = path.join(ROOT, 'src', specifier.replace(/^(@\/)?/, ''));
    }
    if (!resolved) continue;
    if (!path.relative(PHONE_DIR, resolved).startsWith('..')) {
      if (!MOUNT_POINTS.has(fileRel)) {
        violations.push(`${fileRel} imports phone space: "${specifier}"`);
      }
    }
  }
}

// Mount-point list is itself load-bearing: a whitelisted file that no longer
// exists is stale configuration.
const staleMounts = [...MOUNT_POINTS].filter((mount) => !statSync(path.join(ROOT, mount), { throwIfNoEntry: false }));

if (violations.length > 0 || staleMounts.length > 0) {
  console.error('check-phone-isolation: FAILED');
  for (const entry of staleMounts) console.error(`  stale mount point: ${entry}`);
  for (const entry of violations) console.error(`  ${entry}`);
  console.error(`\nShared files may only import components/phone through: ${[...MOUNT_POINTS].join(', ')}`);
  console.error('See docs/HARMONYOS_PHONE_UI_P2.md §12.1 (isolation rules).');
  process.exitCode = reportOnly ? 0 : 1;
} else {
  console.log(`check-phone-isolation: OK (${files.length} source files scanned, ${MOUNT_POINTS.size} mount points)`);
}
