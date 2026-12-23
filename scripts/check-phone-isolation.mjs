#!/usr/bin/env node
// Phone-space isolation gate (docs/porting/HARMONYOS_PHONE_UI_P2.md §12.1).
//
// Shared files must not import the phone component space
// (src/components/phone/**) — the phone layout mounts through an explicit
// allowlist of mount points, and everything else stays unaware of it. This
// keeps upstream merges free of phone-branch conflicts.
//
// Two checks, because an import-only check proved insufficient:
//
//  1. IMPORTS — every module-reference form that can pull phone code into a
//     shared file: static `import ... from`, side-effect `import '...'`,
//     dynamic `import('...')`, `export ... from`, and `import.meta.glob(...)`.
//     (The first version of this gate only matched `... from '...'`, so all
//     four other forms slipped through.)
//
//  2. PHONE STATE TOKENS — the P2 store/type surface (phoneInspector,
//     phoneSheet, phoneFilmstripOpen, phonePanelContentHeight). Reading or
//     writing those from a shared component IS phone logic leaking into shared
//     code even without an import, which is exactly how the mount host ended up
//     owning the inspector's collapse state and canvas-height maths. Only the
//     mount points and the files that legitimately own the state (store, type
//     declarations, the back-gesture chain, navigation resets) may mention
//     them.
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

// Files that OWN the phone UI state rather than render phone components: the
// store, its type declarations, the back-gesture chain (which must collapse the
// inspector before leaving the editor) and navigation (which resets the
// editor-scoped overlays). They may mention the tokens but still may not import
// phone components.
const STATE_OWNERS = new Set([
  'src/store/useUIStore.ts',
  'src/types/ui.ts',
  'src/hooks/useAndroidBackHandler.ts',
  'src/hooks/useAppNavigation.ts',
]);

const PHONE_STATE_TOKENS = ['phoneInspector', 'phoneSheet', 'phoneFilmstripOpen', 'phonePanelContentHeight'];

// Static / re-export: `import x from 'spec'`, `import 'spec'`, `export * from 'spec'`
const FROM_IMPORT_RE = /(?:\bimport|\bexport)[^'"`();]*?\bfrom\s*['"`]([^'"`]+)['"`]/g;
// Side-effect import: `import 'spec'` / `import "spec"`
const BARE_IMPORT_RE = /\bimport\s*['"`]([^'"`]+)['"`]/g;
// Dynamic import: `import('spec')` / `import("spec")`
const DYNAMIC_IMPORT_RE = /\bimport\s*\(\s*['"`]([^'"`]+)['"`]\s*\)/g;
// Vite glob: `import.meta.glob('./phone/**/*.tsx')`
const GLOB_RE = /\bimport\.meta\.glob(?:Eager)?\s*\(\s*['"`]([^'"`]+)['"`]/g;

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
const isPhoneFile = (file) => !path.relative(PHONE_DIR, file).startsWith('..');

/** True when the specifier points inside src/components/phone. */
const resolvesToPhoneSpace = (specifier, fromFile) => {
  let resolved = null;
  if (specifier.startsWith('.')) {
    resolved = path.resolve(path.dirname(fromFile), specifier);
  } else if (/^(@\/)?(src\/)?components\/phone\b/.test(specifier)) {
    // Alias style: '@/components/phone/...', 'src/components/phone/...',
    // 'components/phone/...'
    resolved = path.join(ROOT, 'src', specifier.replace(/^(@\/|src\/)/, ''));
  }
  if (!resolved) return false;
  // Globs resolve to a directory prefix; a pattern rooted in the phone space
  // counts even though it is not a single file.
  const relativeToPhone = path.relative(PHONE_DIR, resolved.replace(/[*?{}[\]]/g, ''));
  return !relativeToPhone.startsWith('..');
};

const violations = [];
const files = walk(path.join(ROOT, 'src'));

for (const file of files) {
  const fileRel = rel(file);
  if (isPhoneFile(file)) continue; // phone space may import its own files
  const source = readFileSync(file, 'utf8');
  const isMountPoint = MOUNT_POINTS.has(fileRel);

  // (1) module references into the phone space
  if (!isMountPoint) {
    for (const pattern of [FROM_IMPORT_RE, BARE_IMPORT_RE, DYNAMIC_IMPORT_RE, GLOB_RE]) {
      pattern.lastIndex = 0;
      for (const match of source.matchAll(pattern)) {
        if (resolvesToPhoneSpace(match[1], file)) {
          violations.push(`${fileRel} imports phone space: "${match[1]}"`);
        }
      }
    }
  }

  // (2) phone UI state referenced from shared code
  if (!isMountPoint && !STATE_OWNERS.has(fileRel)) {
    for (const token of PHONE_STATE_TOKENS) {
      const re = new RegExp(`\\b${token}\\b`);
      if (re.test(source)) {
        const line = source.split('\n').findIndex((entry) => re.test(entry)) + 1;
        violations.push(`${fileRel}:${line} references phone UI state "${token}" (phone logic in a shared file)`);
      }
    }
  }
}

// The allowlists are themselves load-bearing: a whitelisted file that no longer
// exists is stale configuration.
const staleMounts = [...MOUNT_POINTS, ...STATE_OWNERS].filter(
  (entry) => !statSync(path.join(ROOT, entry), { throwIfNoEntry: false }),
);

if (violations.length > 0 || staleMounts.length > 0) {
  console.error('check-phone-isolation: FAILED');
  for (const entry of staleMounts) console.error(`  stale allowlist entry: ${entry}`);
  for (const entry of violations) console.error(`  ${entry}`);
  console.error(
    `\nPhone layout code belongs in src/components/phone/**; shared files reach it\n` +
      `only through the ${MOUNT_POINTS.size} mount points (docs/porting/HARMONYOS_PHONE_UI_P2.md §12.1).`,
  );
  if (!reportOnly) process.exit(1);
} else {
  console.log(`check-phone-isolation: OK (${files.length} source files scanned, ${MOUNT_POINTS.size} mount points)`);
}
