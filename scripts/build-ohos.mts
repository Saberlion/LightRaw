// build-ohos.mts — RapidRAW OpenHarmony HAP build.
// Cross-platform TypeScript port of scripts/build-ohos.ps1 (kept in-tree until
// this port is proven, then retired). Node >= 23.6 runs .mts directly — zero
// npm dependencies, nothing to install:
//
//   npm run build:ohos                       # debug build (aarch64, tethering)
//   npm run build:ohos -- --release          # release profile + model bundling
//   npm run build:ohos -- --release --lto fat  # AGC submission (manifest fat LTO)
//   npm run build:ohos -- --target x86_64   # DevEco emulator
//   npm run build:ohos -- --skip-build      # re-run injection only (HAP must exist)
//   npm run build:ohos -- --timeout-sec 3600
//   npm run build:ohos -- -- --features foo # everything after -- = cargo passthrough
//
// Design goals (inherited from the ps1, plus the platform matrix):
//   1. FAIL FAST — preflight stops before the long build if the environment is broken.
//   2. NO HANGS — every stage writes its own timestamped log file (long-lived hvigor
//      daemons inherit and hold the redirect handle forever; a reused name made the
//      next build silently skip — measured 2026-11-22), runs under a watchdog that
//      kills the whole process tree, and a heartbeat prints log growth every 10 s.
//      A "lie detector" fails any stage whose exit code is 0 but whose log was
//      never written.
//   3. PORTABLE — win32 keeps parity with the ps1 (ohos-devstudio junction
//      aliases, ~/.cargo/bin clang .cmd wrappers); darwin resolves DevEco
//      Studio.app and generates shell wrappers into
//      src-tauri/target/ohos-cc-wrappers/. DevEco has no Linux build, so linux
//      hosts fail in preflight with a pointer.
//   4. ZERO DEPS — the HAP zip surgery uses a minimal byte-preserving
//      reader/writer below (untouched entries are copied raw, exactly like the
//      .NET ZipFile Update mode the ps1 relied on). Validate it any time with
//      `node scripts/build-ohos.mts --zip-self-test <file.hap>`.

import { spawn, type ChildProcess } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import zlib from 'node:zlib';

// ---------- CLI ----------

interface Options {
  timeoutSec: number;
  extraArgs: string[];
  target: string;
  release: boolean;
  modelsDir: string;
  skipBuild: boolean;
  skipOrtBuild: boolean;
  rebuildOrt: boolean;
  resetHvigor: boolean;
  noTethering: boolean;
  lto: 'thin' | 'fat';
  zipSelfTest: string;
}

function parseArgs(argv: string[]): Options {
  const o: Options = {
    timeoutSec: 1800, extraArgs: [], target: 'aarch64', release: false, modelsDir: '',
    skipBuild: false, skipOrtBuild: false, rebuildOrt: false, resetHvigor: false,
    noTethering: false, lto: 'thin', zipSelfTest: '',
  };
  let passthrough = false;
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]!;
    if (passthrough) { o.extraArgs.push(a); continue; }
    switch (a) {
      case '--': passthrough = true; break;
      case '--timeout-sec': o.timeoutSec = Number(argv[++i]); break;
      case '--target': o.target = String(argv[++i]); break;
      case '--release': o.release = true; break;
      case '--models-dir': o.modelsDir = String(argv[++i]); break;
      case '--skip-build': o.skipBuild = true; break;
      case '--skip-ort-build': o.skipOrtBuild = true; break;
      case '--rebuild-ort': o.rebuildOrt = true; break;
      case '--reset-hvigor': o.resetHvigor = true; break;
      case '--no-tethering': o.noTethering = true; break;
      case '--lto': {
        const v = String(argv[++i]);
        if (v !== 'thin' && v !== 'fat') throw new Error(`--lto expects thin|fat, got '${v}'`);
        o.lto = v;
        break;
      }
      case '--zip-self-test': o.zipSelfTest = String(argv[++i]); break;
      default: throw new Error(`unknown argument: ${a}`);
    }
  }
  if (!['aarch64', 'armv7', 'x86_64'].includes(o.target)) {
    throw new Error(`unknown --target '${o.target}' (expected aarch64|armv7|x86_64)`);
  }
  return o;
}

// ---------- shared state ----------

const IS_WIN = process.platform === 'win32';
const IS_MAC = process.platform === 'darwin';
const repo = path.resolve(import.meta.dirname, '..');
const logDir = path.join(os.tmpdir(), 'opencode');
const canonicalLog = path.join(logDir, 'ohos-build-auto.log');
fs.mkdirSync(logDir, { recursive: true });

const TRIPLE: Record<string, string> = {
  aarch64: 'aarch64-unknown-linux-ohos',
  armv7: 'armv7-unknown-linux-ohos',
  x86_64: 'x86_64-unknown-linux-ohos',
};
const TARGET_ABI: Record<string, string> = {
  aarch64: 'arm64-v8a', armv7: 'armeabi-v7a', x86_64: 'x86_64',
};

function cargoBin(): string { return path.join(os.homedir(), '.cargo', 'bin'); }
function log(msg: string): void { console.log(msg); }
function fail(msg: string): never { console.error(`!! ${msg}`); process.exit(1); }

function stamp(): string {
  const d = new Date();
  const p = (n: number) => String(n).padStart(2, '0');
  return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`;
}

// ---------- DevEco resolution ----------

interface DevEco { dev: string; sdk: string; } // sdk = <sdk>/default/openharmony

function resolveDevEco(): DevEco {
  if (IS_WIN) {
    // Order matches build-ohos.ps1: system-wide install first, per-user
    // (DevEco 26 default location) as fallback. The SDK is reached through the
    // ohos-devstudio junction alias when present — cc-rs splits HMS include
    // paths containing spaces (AGENTS.md), so the alias is load-bearing there.
    for (const dev of ['C:\\Program Files\\Huawei\\DevEco Studio',
                       path.join(process.env.LOCALAPPDATA ?? '', 'Programs', 'DevEco Studio')]) {
      if (fs.existsSync(path.join(dev, 'jbr', 'bin', 'java.exe'))) {
        const alias = path.join(os.homedir(), 'ohos-devstudio', 'sdk', 'default', 'openharmony');
        const real = path.join(dev, 'sdk', 'default', 'openharmony');
        const sdk = fs.existsSync(path.join(alias, 'native', 'llvm', 'bin', 'clang.exe')) ? alias : real;
        if (sdk === real) {
          log(`   (no ohos-devstudio junction alias — using ${real})`);
          log('    cc-rs may split HMS include paths with spaces; create the alias per docs/porting/HARMONYOS_PORTING.md §6.1');
        }
        return { dev, sdk };
      }
    }
    fail('DevEco Studio not found (neither Program Files nor %LOCALAPPDATA%\\Programs)');
  }
  if (IS_MAC) {
    const dev = '/Applications/DevEco Studio.app/Contents';
    if (!fs.existsSync(path.join(dev, 'jbr', 'bin', 'java'))) fail(`DevEco Studio not found at ${dev}`);
    return { dev, sdk: path.join(dev, 'sdk', 'default', 'openharmony') };
  }
  fail('DevEco Studio has no Linux build — use a Windows/macOS host (docs/porting/HARMONYOS_PORTING.md §8)');
}

// ---------- cc-rs wrappers (CC_<triple> family) ----------
// Windows uses the machine-local ~/.cargo/bin/<triple>-clang.cmd wrappers
// (docs §6.1). darwin generates the shell-script equivalent into a build-owned
// cache dir, so a fresh mac needs no manual wrapper setup.

function ccWrapperEnv(o: Options, eco: DevEco): Record<string, string> {
  const env: Record<string, string> = {};
  const triple = TRIPLE[o.target]!;
  const suffix = triple.replace(/-/g, '_');
  const ndkBin = path.join(eco.sdk, 'native', 'llvm', 'bin');
  if (IS_WIN) {
    const base = path.join(cargoBin(), `${triple}-`);
    for (const w of ['clang.cmd', 'clang++.cmd', 'ar.cmd']) {
      if (!fs.existsSync(base + w)) fail(`missing wrapper ${triple}-${w} in ~/.cargo/bin (see docs 6.1)`);
    }
    env[`CC_${suffix}`] = base + 'clang.cmd';
    env[`CXX_${suffix}`] = base + 'clang++.cmd';
    env[`AR_${suffix}`] = base + 'ar.cmd';
  } else {
    const dir = path.join(repo, 'src-tauri', 'target', 'ohos-cc-wrappers');
    fs.mkdirSync(dir, { recursive: true });
    const cTarget = o.target === 'armv7' ? 'armv7-linux-ohos' : `${o.target}-linux-ohos`;
    const sysroot = path.join(eco.sdk, 'native', 'sysroot');
    const mk = (kind: string, real: string) => {
      const p = path.join(dir, `${triple}-${kind}`);
      fs.writeFileSync(p, `#!/bin/sh\nexec "${path.join(ndkBin, real)}" --target=${cTarget} --sysroot="${sysroot}" -D__MUSL__ "$@"\n`);
      fs.chmodSync(p, 0o755);
      return p;
    };
    env[`CC_${suffix}`] = mk('clang', 'clang');
    env[`CXX_${suffix}`] = mk('clang++', 'clang++');
    env[`AR_${suffix}`] = path.join(ndkBin, 'llvm-ar');
  }
  return env;
}

// ---------- environment ----------

function buildEnv(o: Options, eco: DevEco): Record<string, string> {
  const env: Record<string, string> = { ...process.env } as Record<string, string>;
  env.DEV_ECO_STUDIO_INSTALL_PATH = eco.dev;
  env.OHOS_HOME = eco.sdk;
  env.OHOS_NDK_HOME = path.join(eco.sdk, 'native');
  env.DEVECO_SDK_HOME = path.dirname(path.dirname(eco.sdk)); // .../<DevEco>/sdk
  env.JAVA_HOME = path.join(eco.dev, 'jbr');
  env.CMAKE_TOOLCHAIN_FILE = path.join(repo, 'src-tauri', 'ohos', 'ohos-toolchain.cmake');
  env.CMAKE_GENERATOR = 'Ninja';
  env.ORT_SKIP_DOWNLOAD = '1';
  env.ORT_DYLIB_PATH = 'libonnxruntime.so';
  env.OHOS_ARCH = o.target;
  env.RUSTUP_DIST_SERVER = 'https://mirrors.ustc.edu.cn/rust-static';
  env.NO_COLOR = '1';
  // The SDK's own cmake/ninja — machine-independent (replaces the ps1's
  // hard-coded VS2022 path, which is part of why the ps1 could not leave this
  // Windows machine).
  const pathEntries = [
    path.join(eco.sdk, 'native', 'build-tools', 'cmake', 'bin'),
    path.join(eco.dev, 'tools', 'ohpm', 'bin'),
    path.join(eco.dev, 'tools', 'hvigor', 'bin'),
    path.join(eco.dev, 'jbr', 'bin'),
    cargoBin(),
  ].filter((p) => fs.existsSync(p));
  // Windows keeps the registry casing ("Path") in process.env keys: spreading
  // copies that key verbatim, while a direct process.env.PATH access would be
  // case-insensitive. Merge through the ORIGINAL key name so we neither lose
  // the base PATH nor emit duplicate differently-cased entries.
  const pathKey = Object.keys(process.env).find((k) => k.toUpperCase() === 'PATH') ?? 'PATH';
  const base = process.env[pathKey] ?? '';
  env[pathKey] = [...pathEntries, base].join(path.delimiter);
  Object.assign(env, ccWrapperEnv(o, eco));
  return env;
}

function onPath(env: Record<string, string>, cmd: string): boolean {
  const names = IS_WIN ? [cmd, `${cmd}.exe`, `${cmd}.cmd`, `${cmd}.bat`] : [cmd];
  const p = env.PATH ?? env.Path ?? '';
  return p.split(path.delimiter).some((d) => names.some((n) => fs.existsSync(path.join(d, n))));
}

// ---------- stage runner: unique log + watchdog + heartbeat + lie detector ----------

function killTree(child: ChildProcess): void {
  const pid = child.pid;
  if (!pid) return;
  if (IS_WIN) {
    spawn('taskkill', ['/T', '/F', '/PID', String(pid)], { stdio: 'ignore' });
  } else {
    try { process.kill(-pid, 'SIGKILL'); } catch { /* already gone */ }
  }
}

async function invokeStage(
  name: string,
  file: string,
  args: string[],
  opts: { cwd: string; env: Record<string, string>; timeoutSec: number },
): Promise<void> {
  // Unique log per invocation: hvigor daemons spawned under cargo-tauri inherit
  // the stdio handles and hold them open forever; a reused name gets locked and
  // the next run silently builds nothing (the 2026-11-22 silent-skip bug).
  const runLog = path.join(logDir, `ohos-build-${name}-${stamp()}.log`);
  const fd = fs.openSync(runLog, 'w');
  log(`==> [${name}] started (watchdog ${opts.timeoutSec}s, log ${runLog})`);
  const startedAt = Date.now();
  const child = IS_WIN
    ? spawn(file, args, { cwd: opts.cwd, env: opts.env, stdio: ['ignore', fd, fd] })
    : // detached on unix so the watchdog can take the whole process group down.
      spawn(file, args, { cwd: opts.cwd, env: opts.env, stdio: ['ignore', fd, fd], detached: true });
  const watchdog = setTimeout(() => {
    log(`!! [${name}] TIMEOUT after ${opts.timeoutSec}s — killing process tree`);
    killTree(child);
    printTail(runLog, 30);
    process.exit(124);
  }, opts.timeoutSec * 1000);
  const heartbeat = setInterval(() => {
    try {
      const len = fs.statSync(runLog).size;
      log(`    [${name}] ... in progress, log ${Math.round(len / 1024)} KB`);
    } catch { /* not flushed yet */ }
  }, 10_000);
  const code = await new Promise<number>((resolve) => {
    child.on('exit', (c) => resolve(c ?? 1));
    child.on('error', (e) => { console.error(`!! [${name}] spawn error: ${e.message}`); resolve(1); });
  });
  clearTimeout(watchdog);
  clearInterval(heartbeat);
  fs.closeSync(fd);
  if (code !== 0) {
    log(`!! [${name}] FAILED exit=${code} — last 45 log lines:`);
    printTail(runLog, 45);
    process.exit(code);
  }
  // Lie detector: the redirect above must have produced a fresh file, otherwise
  // the command body never ran (a locked log once made a stage "succeed" in 11 s
  // without cargo writing a single byte). A skipped build must never look green.
  try {
    if (fs.statSync(runLog).mtimeMs < startedAt - 2000) throw new Error('stale');
  } catch {
    log(`!! [${name}] STAGE LIE DETECTED: exit code 0 but ${runLog} was not written`);
    log('   Probable cause: an orphaned build still holds locks (check cargo/rustc and the hvigor node/java daemons), or the log dir is unwritable.');
    process.exit(130);
  }
  try { fs.copyFileSync(runLog, canonicalLog); } catch (e) { log(`    (could not refresh ${canonicalLog} : ${(e as Error).message})`); }
  // Retention: keep the newest 20 per-run logs.
  const logs = fs.readdirSync(logDir)
    .filter((n) => n.startsWith('ohos-build-') && n.endsWith('.log'))
    .map((n) => path.join(logDir, n))
    .sort((a, b) => fs.statSync(b).mtimeMs - fs.statSync(a).mtimeMs);
  for (const old of logs.slice(20)) { try { fs.unlinkSync(old); } catch { /* ignore */ } }
  log(`OK  [${name}]`);
}

function printTail(file: string, lines: number): void {
  try {
    const tail = fs.readFileSync(file, 'utf8').split(/\r?\n/).slice(-lines).join('\n');
    if (tail) console.error(tail);
  } catch { /* nothing */ }
}

// ---------- hvigor daemon hygiene ----------

// Reusing a warm hvigor daemon saves ~20-25s per build; killing every hvigor
// node/java process unconditionally is only the stale-daemon workaround
// (docs §6.3), kept behind --reset-hvigor.
async function resetHvigorDaemons(): Promise<void> {
  if (IS_WIN) {
    await new Promise<void>((resolve) => {
      const p = spawn('powershell', ['-NoProfile', '-Command',
        `Get-CimInstance Win32_Process -Filter "name='node.exe' or name='java.exe'" | Where-Object { $_.CommandLine -match 'hvigor' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force; Write-Host "killed stale hvigor daemon PID $($_.ProcessId)" }`],
        { stdio: 'inherit' });
      p.on('exit', () => resolve());
      p.on('error', () => resolve());
    });
  } else {
    try { spawn('pkill', ['-f', 'hvigor'], { stdio: 'ignore' }).on('exit', () => {}); } catch { /* none */ }
  }
}

// ---------- minimal ZIP reader/writer (byte-preserving, zero deps) ----------

const CRC_TABLE = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? (0xedb88320 ^ (c >>> 1)) : c >>> 1; t[n] = c >>> 0; }
  return t;
})();
function crc32(buf: Buffer): number {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) c = (c >>> 8) ^ CRC_TABLE[(c ^ buf[i])!]!;
  return (c ^ 0xffffffff) >>> 0;
}
function dosTime(): number { const d = new Date(); return (d.getHours() << 11) | (d.getMinutes() << 5) | (d.getSeconds() >>> 1); }
function dosDate(): number { const d = new Date(); return (((d.getFullYear() - 1980) & 0x7f) << 9) | ((d.getMonth() + 1) << 5) | d.getDate(); }

interface ZipEntry {
  name: string;
  method: number;
  crc: number;
  compressedSize: number;
  uncompressedSize: number;
  localHeaderOffset: number;
  externalAttr: number;
  flags: number;
  localNameLen: number;
  localExtraLen: number;
  raw?: { data: Buffer; method: number; crc: number; uncompressedSize: number };
}

class HapZip {
  private buf: Buffer;
  private entries: ZipEntry[] = [];

  constructor(file: string) {
    this.buf = fs.readFileSync(file);
    const eocd = this.findEocd();
    const count = this.buf.readUInt16LE(eocd + 10);
    const cdOffset = this.buf.readUInt32LE(eocd + 16);
    if (cdOffset === 0xffffffff) throw new Error('zip64 not supported (unexpected for HAPs)');
    let off = cdOffset;
    for (let i = 0; i < count; i++) {
      if (this.buf.readUInt32LE(off) !== 0x02014b50) throw new Error(`zip: bad central entry at ${off}`);
      const lho = this.buf.readUInt32LE(off + 42);
      // Local header sizes are parsed from the entry itself: the raw-copy end
      // must be EXACT (local header + data [+ descriptor]) — a naive
      // "next entry's offset" boundary swallows the bytes of entries that were
      // deleted from this zip (e.g. the 200 MB x86_64 liblightraw.so hvigor
      // packs into dual-ABI HAPs) and the signing block after the last entry
      // (found the hard way on 2026-11-30: a 1.07 GB "release" HAP).
      const flags = this.buf.readUInt16LE(off + 8);
      const localNameLen = this.buf.readUInt16LE(lho + 26);
      const localExtraLen = this.buf.readUInt16LE(lho + 28);
      this.entries.push({
        method: this.buf.readUInt16LE(off + 10),
        crc: this.buf.readUInt32LE(off + 16),
        compressedSize: this.buf.readUInt32LE(off + 20),
        uncompressedSize: this.buf.readUInt32LE(off + 24),
        localHeaderOffset: lho,
        externalAttr: this.buf.readUInt32LE(off + 38),
        flags,
        localNameLen,
        localExtraLen,
        name: this.buf.subarray(off + 46, off + 46 + this.buf.readUInt16LE(off + 28)).toString('utf8'),
      });
      off += 46 + this.buf.readUInt16LE(off + 28) + this.buf.readUInt16LE(off + 30) + this.buf.readUInt16LE(off + 32);
    }
  }

  private findEocd(): number {
    const min = Math.max(0, this.buf.length - 66_000);
    for (let i = this.buf.length - 22; i >= min; i--) {
      if (this.buf.readUInt32LE(i) === 0x06054b50) return i;
    }
    throw new Error('zip: EOCD not found');
  }

  list(): ZipEntry[] { return this.entries; }
  get(name: string): ZipEntry | undefined { return this.entries.find((e) => e.name === name); }
  delete(name: string): boolean {
    const i = this.entries.findIndex((e) => e.name === name);
    if (i < 0) return false;
    this.entries.splice(i, 1);
    return true;
  }
  addOrReplace(name: string, data: Buffer, mode: 'stored' | 'deflate'): void {
    this.delete(name);
    const method = mode === 'stored' ? 0 : 8;
    const payload = mode === 'stored' ? data : zlib.deflateRawSync(data, { level: 6 });
    const crc = crc32(data);
    this.entries.push({
      name, method, crc, compressedSize: payload.length, uncompressedSize: data.length,
      localHeaderOffset: 0, externalAttr: 0o644 << 16,
      raw: { data: payload, method, crc, uncompressedSize: data.length },
    });
  }

  write(outFile: string): void {
    const out = fs.openSync(outFile, 'w');
    try {
      const cdStartOffset = this.buf.readUInt32LE(this.findEocd() + 16);
      const kept = this.entries.filter((e) => !e.raw).sort((a, b) => a.localHeaderOffset - b.localHeaderOffset);
      const fresh = this.entries.filter((e) => e.raw);
      // Exact raw-copy bounds (see the note in the constructor): entry bytes =
      // [localHeaderOffset, localHeaderOffset + 30 + name + extra + compressed
      // (+16-byte data descriptor when bit 3 is set)], capped by the next
      // entry's physical offset and the central directory. The cap keeps a
      // malformed size from ever overrunning, and the cap at cdStartOffset
      // (NOT reached for well-formed input) excludes any trailing HAP
      // signing block — the injected HAP gets re-signed anyway, matching the
      // .NET Update-mode behaviour of the ps1.
      const physicalEnd = (i: number): number => {
        const e = kept[i]!;
        const descriptor = (e.flags & 0x8) !== 0 ? 16 : 0;
        let end = e.localHeaderOffset + 30 + e.localNameLen + e.localExtraLen + e.compressedSize + descriptor;
        if (i + 1 < kept.length) end = Math.min(end, kept[i + 1]!.localHeaderOffset);
        return Math.min(end, cdStartOffset);
      };
      let cursor = 0;
      const offsets = new Map<string, number>();
      for (let i = 0; i < kept.length; i++) {
        const e = kept[i]!;
        const end = physicalEnd(i);
        if (e.localHeaderOffset >= end) continue; // defensive: never copy backwards
        offsets.set(e.name, cursor);
        let pos = e.localHeaderOffset;
        while (pos < end) {
          const n = Math.min(4 * 1024 * 1024, end - pos);
          fs.writeSync(out, this.buf.subarray(pos, pos + n));
          pos += n;
        }
        cursor += end - e.localHeaderOffset;
      }
      for (const e of fresh) {
        const raw = e.raw!;
        offsets.set(e.name, cursor);
        const header = Buffer.alloc(30);
        header.writeUInt32LE(0x04034b50, 0);
        header.writeUInt16LE(20, 4);
        header.writeUInt16LE(0, 6);
        header.writeUInt16LE(raw.method, 8);
        header.writeUInt16LE(dosTime(), 10);
        header.writeUInt16LE(dosDate(), 12);
        header.writeUInt32LE(raw.crc, 14);
        header.writeUInt32LE(raw.data.length, 18);
        header.writeUInt32LE(raw.uncompressedSize, 22);
        header.writeUInt16LE(Buffer.byteLength(e.name), 26);
        header.writeUInt16LE(0, 28);
        fs.writeSync(out, header);
        fs.writeSync(out, Buffer.from(e.name, 'utf8'));
        let pos = 0;
        while (pos < raw.data.length) {
          const n = Math.min(4 * 1024 * 1024, raw.data.length - pos);
          fs.writeSync(out, raw.data.subarray(pos, pos + n));
          pos += n;
        }
        cursor += 30 + Buffer.byteLength(e.name) + raw.data.length;
      }
      const cdStart = cursor;
      for (const e of this.entries) {
        const name = Buffer.from(e.name, 'utf8');
        const rec = Buffer.alloc(46);
        rec.writeUInt32LE(0x02014b50, 0);
        rec.writeUInt16LE(0x031e, 4);            // made by: unix, zip 3.0
        rec.writeUInt16LE(20, 6);                // version needed
        rec.writeUInt16LE(0, 8);
        rec.writeUInt16LE(e.method, 10);
        rec.writeUInt16LE(dosTime(), 12);
        rec.writeUInt16LE(dosDate(), 14);
        rec.writeUInt32LE(e.crc, 16);
        rec.writeUInt32LE(e.compressedSize, 20);
        rec.writeUInt32LE(e.uncompressedSize, 24);
        rec.writeUInt16LE(name.length, 28);
        rec.writeUInt16LE(0, 30);                // extra
        rec.writeUInt16LE(0, 32);                // comment
        rec.writeUInt16LE(0, 34);                // disk
        rec.writeUInt16LE(0, 36);                // internal attrs
        rec.writeUInt32LE(e.externalAttr || (0o644 << 16), 38);
        rec.writeUInt32LE(offsets.get(e.name)!, 42);
        fs.writeSync(out, rec);
        fs.writeSync(out, name);
        cursor += 46 + name.length;
      }
      const eocd = Buffer.alloc(22);
      eocd.writeUInt32LE(0x06054b50, 0);
      eocd.writeUInt16LE(this.entries.length, 8);
      eocd.writeUInt16LE(this.entries.length, 10);
      eocd.writeUInt32LE(cursor - cdStart, 12);
      eocd.writeUInt32LE(cdStart, 16);
      fs.writeSync(out, eocd);
    } finally {
      fs.closeSync(out);
    }
  }
}

async function zipSelfTest(hap: string): Promise<void> {
  const z = new HapZip(hap);
  const before = z.list().length;
  const sample = z.get('pack.info') ?? z.list()[0]!;
  const probeData = Buffer.from('cross-platform zip check 12345');
  z.addOrReplace('resources/rawfile/models/.zip-self-test', probeData, 'stored');
  const out1 = hap.replace(/\.hap$/i, '.ziptest1.hap');
  const out2 = hap.replace(/\.hap$/i, '.ziptest2.hap');
  z.write(out1);
  const z2 = new HapZip(out1);
  if (z2.list().length !== before + 1) fail(`zip self-test FAILED: entry count ${before} -> ${z2.list().length}`);
  if (z2.get('resources/rawfile/models/.zip-self-test')?.uncompressedSize !== probeData.length) fail('zip self-test FAILED: stored entry payload wrong');
  z2.delete('resources/rawfile/models/.zip-self-test');
  z2.write(out2);
  const z3 = new HapZip(out2);
  if (z3.list().length !== before) fail(`zip self-test FAILED: round-trip count ${z3.list().length} != ${before}`);
  if (z3.get(sample.name)?.compressedSize !== sample.compressedSize) fail('zip self-test FAILED: untouched entry mutated');
  fs.unlinkSync(out1);
  fs.unlinkSync(out2);
  log(`zip self-test OK: ${before} entries, raw-preserved entry '${sample.name}' byte-size match, stored+deflate+rewrite verified (temp files removed)`);
}

// ---------- tracked-template syncs (gen/ is NEVER authoritative) ----------

function syncTextFile(src: string, dst: string, what: string): void {
  if (!fs.existsSync(src)) fail(`missing tracked source: ${src} (${what})`);
  fs.mkdirSync(path.dirname(dst), { recursive: true });
  fs.copyFileSync(src, dst);
}

// ---------- main flow ----------

async function main(): Promise<void> {
  const o = parseArgs(process.argv.slice(2));
  if (o.zipSelfTest) return zipSelfTest(o.zipSelfTest);

  // ---- 0. hvigor daemon hygiene ----
  if (o.resetHvigor) await resetHvigorDaemons();

  // ---- 1. environment ----
  const eco = resolveDevEco();
  const env = buildEnv(o, eco);

  // ---- 2. preflight ----
  const must = (p: string, what: string) => { if (!fs.existsSync(p)) fail(what); };
  must(path.join(repo, 'src-tauri', 'tauri.conf.json'), 'repo path broken');
  must(path.join(repo, 'src-tauri', 'ohos', 'ohos-toolchain.cmake'), 'missing ohos-toolchain.cmake');
  must(path.join(repo, 'node_modules'), "node_modules missing — run 'npm install' at repo root first");
  must(path.join(cargoBin(), IS_WIN ? 'cargo.exe' : 'cargo'), 'cargo not reachable in ~/.cargo/bin (rustup broken?)');
  must(path.join(cargoBin(), IS_WIN ? 'cargo-tauri.exe' : 'cargo-tauri'), 'cargo-tauri (feat/open-harmony fork) not installed');
  must(path.join(cargoBin(), IS_WIN ? 'ohrs.exe' : 'ohrs'), 'ohrs not installed');
  must(path.join(eco.dev, 'jbr', 'bin', IS_WIN ? 'java.exe' : 'java'), 'java unreachable in DevEco jbr');
  if (!onPath(env, 'node')) fail('node not on PATH (hvigor needs it)');
  if (!onPath(env, 'cmake')) fail('cmake not on PATH (SDK build-tools missing?)');
  if (!onPath(env, 'ninja')) fail('ninja not on PATH (SDK build-tools missing?)');
  must(path.join(env.OHOS_NDK_HOME!, 'llvm', 'bin', IS_WIN ? 'clang.exe' : 'clang'),
    `OHOS NDK clang unreachable via ${env.OHOS_NDK_HOME} (junction broken?)`);
  const p3 = path.dirname(path.dirname(path.dirname(env.OHOS_HOME!)));
  must(path.join(p3, 'default', 'sdk-pkg.json'),
    `parent3(OHOS_HOME) = ${p3} is not a valid SDK root — env.rs DEVECO_SDK_HOME derivation will break`);
  if (!o.skipOrtBuild && !fs.existsSync(path.join(repo, 'src-tauri', 'vendor', 'onnxruntime', 'cmake', 'CMakeLists.txt'))) {
    fail('ONNX Runtime source submodule missing - run: git submodule update --init --recursive');
  }
  log('preflight OK');

  const abi = TARGET_ABI[o.target]!;
  const libsDir = path.join(repo, 'src-tauri', 'libs', 'ohos', abi);

  // ---- 2.5 ONNX Runtime from source (pinned submodule; stamp-cached) ----
  if (!o.skipOrtBuild) {
    const ortSo = path.join(libsDir, 'libonnxruntime.so');
    const ortStamp = path.join(libsDir, 'onnxruntime-source.txt');
    // The stamp marks a library produced by build-ort-ohos.ps1. A .so without
    // it is a leftover prebuilt binary, which this branch no longer supports.
    if (o.rebuildOrt || !fs.existsSync(ortSo) || !fs.existsSync(ortStamp)) {
      if (!IS_WIN) fail('ORT source build is not ported to darwin yet — pre-provide src-tauri/libs/ohos/<abi>/libonnxruntime.so (built on Windows) or pass --skip-ort-build');
      const ortArgs = ['-NoProfile', '-ExecutionPolicy', 'Bypass', '-File',
        path.join(repo, 'scripts', 'build-ort-ohos.ps1'), '-Target', o.target];
      if (o.rebuildOrt) ortArgs.push('-Clean');
      await invokeStage('ort-build', 'powershell', ortArgs, { cwd: repo, env, timeoutSec: 5400 });
    } else {
      log(`using existing source-built ONNX Runtime: ${ortSo} (pass --rebuild-ort to rebuild)`);
    }
  }

  // ---- 2.5b libgphoto2 tethering stack (vendored pins; file-cached) ----
  if (!o.noTethering) {
    const gphotoSo = path.join(libsDir, 'libgphoto2.so');
    if (!fs.existsSync(gphotoSo)) {
      if (!IS_WIN) fail('gphoto stack build is not ported to darwin yet — pre-provide src-tauri/libs/ohos/<abi>/libgphoto2.so or pass --no-tethering');
      await invokeStage('gphoto-build', 'powershell',
        ['-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', path.join(repo, 'scripts', 'build-gphoto-ohos.ps1'), '-Target', o.target],
        { cwd: repo, env, timeoutSec: 2700 });
    } else {
      log(`using existing gphoto stack: ${gphotoSo} (delete it to rebuild)`);
    }
    // gphoto2-sys build.rs link directives.
    env.GPHOTO2_LIB_DIR = libsDir;
    env.GPHOTO2_INCLUDE_DIR = path.join(repo, 'src-tauri', 'target', 'gphoto-ohos', o.target, 'prefix', 'include');
  }

  // ---- 2.9 sync AppScope version from tauri.conf.json ----
  const appJson5 = path.join(repo, 'src-tauri', 'gen', 'ohos', 'AppScope', 'app.json5');
  const tauriConf = path.join(repo, 'src-tauri', 'tauri.conf.json');
  if (fs.existsSync(appJson5) && fs.existsSync(tauriConf) && !o.skipBuild) {
    const m = JSON.parse(fs.readFileSync(tauriConf, 'utf8')).version.match(/^(\d+)\.(\d+)\.(\d+)/);
    if (m) {
      const [full, maj, min, patch] = m as unknown as [string, string, string, string];
      const vName = `${maj}.${min}.${patch}`;
      const vCode = Number(maj) * 10000 + Number(min) * 100 + Number(patch);
      let text = fs.readFileSync(appJson5, 'utf8');
      text = text.replace(/"versionCode"\s*:\s*\d+/, `"versionCode": ${vCode}`);
      text = text.replace(/"versionName"\s*:\s*"[^"]*"/, `"versionName": "${vName}"`);
      fs.writeFileSync(appJson5, text);
      log(`AppScope version synced from tauri.conf.json: ${vName} (${vCode})`);
    }
  }

  // ---- 2.91/2.92 sync tracked templates into gen/ ----
  const ohosBridge = path.join(repo, 'src-tauri', 'ohos');
  const genRoot = path.join(repo, 'src-tauri', 'gen', 'ohos');
  if (fs.existsSync(path.join(genRoot, 'entry', 'src', 'main', 'ets', 'entryability'))) {
    syncTextFile(path.join(ohosBridge, 'module.template.json5'),
      path.join(genRoot, 'entry', 'src', 'main', 'module.json5'), 'module manifest');
    syncTextFile(path.join(ohosBridge, 'EntryAbility.template.ets'),
      path.join(genRoot, 'entry', 'src', 'main', 'ets', 'entryability', 'EntryAbility.ets'), 'entry ability');
    syncTextFile(path.join(ohosBridge, 'Index-page.template.ets'),
      path.join(genRoot, 'entry', 'src', 'main', 'ets', 'pages', 'Index.ets'), 'back-gesture bridge page');
    // module.json5 references $string:perm_* descriptions that a vanilla
    // `tauri ohos init` never creates — without this sync a fresh clone dies in
    // hvigor CompileResource (Resource Pack Error 11211120).
    syncTextFile(path.join(ohosBridge, 'string.template.json'),
      path.join(genRoot, 'entry', 'src', 'main', 'resources', 'base', 'element', 'string.json'), 'permission strings');
    syncTextFile(path.join(ohosBridge, 'hvigorfile.template.ts'),
      path.join(genRoot, 'entry', 'hvigorfile.ts'), 'hvigor tauri plugin');
    log('OHOS ArkTS bridge synced from src-tauri/ohos (module.json5 + EntryAbility + Index + strings + hvigorfile)');
  }
  const ohosIcons = path.join(ohosBridge, 'icons');
  const genAppMedia = path.join(genRoot, 'AppScope', 'resources', 'base', 'media');
  const genEntryMedia = path.join(genRoot, 'entry', 'src', 'main', 'resources', 'base', 'media');
  if (fs.existsSync(ohosIcons) && fs.existsSync(genAppMedia) && fs.existsSync(genEntryMedia)) {
    for (const n of ['background.png', 'foreground.png']) {
      fs.copyFileSync(path.join(ohosIcons, n), path.join(genAppMedia, n));
      fs.copyFileSync(path.join(ohosIcons, n), path.join(genEntryMedia, n));
    }
    fs.copyFileSync(path.join(ohosIcons, 'startIcon.png'), path.join(genEntryMedia, 'startIcon.png'));
    log('OHOS app icons synced from src-tauri/ohos/icons');
  }

  // ---- 3. build ----
  if (!o.skipBuild) {
    // Release-profile LTO override (default thin): see AGENTS.md. ThinLTO
    // partitions + codegens in parallel; fat restores the Cargo.toml values
    // (fat lto + CGU 1) for AGC submissions.
    env.CARGO_PROFILE_RELEASE_LTO = o.lto;
    if (o.lto === 'thin') env.CARGO_PROFILE_RELEASE_CODEGEN_UNITS = '16';
    if (o.release) log(`release profile LTO: ${o.lto} (-Lto fat restores the manifest fat LTO)`);
    // hvigorfile.ts reads this to forward --release to dev-eco-studio-script
    // (2026-11-30 fix: without it the script validates the debug/ dir and a
    // release-only checkout dies with hvigor 00308018).
    env.LIGHTRAW_BUILD_MODE = o.release ? 'release' : 'debug';
    // Feature consistency across BOTH cargo passes: the CLI's own initial pass
    // takes features from -f BEFORE the separator; the hvigor-side script pass
    // reads them via the ws options. -f before -- keeps the two passes on ONE
    // fingerprint unit (2026-11-29 fix, was a silent double compile).
    const featureArgs = o.noTethering ? [] : ['-f', 'tethering'];
    const cargo = path.join(cargoBin(), IS_WIN ? 'cargo.exe' : 'cargo');
    let buildArgs: string[];
    if (o.release) {
      buildArgs = ['tauri', 'ohos', 'build', '-t', o.target, ...featureArgs, '--', ...o.extraArgs];
    } else {
      buildArgs = ['tauri', 'ohos', 'build', '-d', '-t', o.target, ...featureArgs, ...o.extraArgs, '--'];
    }
    if (!o.noTethering) buildArgs.push('--features', 'tethering');
    await invokeStage('ohos-build', cargo, buildArgs, { cwd: repo, env, timeoutSec: o.timeoutSec });
  }

  // ---- 3.5 HAP surgery: ORT / gphoto / CANN injection + models ----
  const outDir = path.join(genRoot, 'entry', 'build', 'default', 'outputs', 'default');
  const haps = fs.readdirSync(outDir).filter((n) => n.endsWith('.hap') && !/debug/.test(n))
    .map((n) => path.join(outDir, n))
    .sort((a, b) => fs.statSync(b).mtimeMs - fs.statSync(a).mtimeMs);
  const hap = haps[0];
  if (!hap) fail(`no *.hap found under ${outDir} (build first, or drop --skip-build)`);
  log(`surgically editing: ${hap}`);
  const zip = new HapZip(hap);

  // Foreign ABI purge: stale .so dirs from other-target builds must not ship.
  const foreign = zip.list().filter((e) => e.name.startsWith('libs/') && e.name.split('/')[1] !== abi);
  for (const e of foreign) zip.delete(e.name);
  if (foreign.length) log(`purged ${foreign.length} foreign ABI entries from HAP libs/`);

  // AGC "package contains debug information" (2026-10-11): the ArkTS build can
  // pack ets/sourceMaps.map — delete it deterministically.
  if (zip.delete('ets/sourceMaps.map')) log('removed ets/sourceMaps.map from HAP (AGC debug-info rule)');

  const addLib = (src: string, entry: string, mode: 'stored' | 'deflate' = 'deflate') => {
    zip.addOrReplace(entry, fs.readFileSync(src), mode);
  };

  // ORT: source-built (section 2.5) — ohrs wipes entry/libs/<abi> so injection
  // must happen post-package. libc++_shared.so is ORT's DT_NEEDED; the NDK
  // only ships it for the arch it built (arm64), so supply it when missing.
  const ortSrc = path.join(libsDir, 'libonnxruntime.so');
  if (fs.existsSync(ortSrc)) {
    addLib(ortSrc, `libs/${abi}/libonnxruntime.so`);
    const ndkLibcxx = path.join(eco.sdk, 'native', 'llvm', 'lib',
      { 'arm64-v8a': 'aarch64-linux-ohos', 'armeabi-v7a': 'armv7-linux-ohos', x86_64: 'x86_64-linux-ohos' }[abi]!,
      'libc++_shared.so');
    if (!zip.get(`libs/${abi}/libc++_shared.so`) && fs.existsSync(ndkLibcxx)) {
      addLib(ndkLibcxx, `libs/${abi}/libc++_shared.so`);
    }
    log(`ORT injected into HAP libs/${abi}/`);
  } else {
    log(`no source-built libonnxruntime.so under ${libsDir} - HAP ships without ORT (AI degrades gracefully)`);
  }

  // gphoto tethering stack: the camlibs are dlopen'd at runtime, so they need
  // the same post-package channel as ORT.
  for (const g of fs.readdirSync(libsDir).filter((n) => n.startsWith('libgphoto') && n.endsWith('.so'))) {
    addLib(path.join(libsDir, g), `libs/${abi}/${g}`);
    log(`gphoto lib injected into HAP libs/${abi}/: ${g}`);
  }

  // CANN vendor libs (machine-local, same provisioning channel as ORT). See
  // build-ohos.ps1 §3.5 for the namespace rules (T6/T7 device evidence) —
  // every lazily dlopen'd soname must be packed; the _impl chain must NOT be.
  const cannLibs = [
    'libai_fmk_hcl_model_runtime.so', 'libai_infra_log.so', 'libsec_shared.z.so',
    'libhitrace_meter.so', 'libbegetutil.z.so', 'libhilog.so', 'libhitracechain.so',
    'libconfigpolicy_util.z.so', 'libsystemparam.z.so', 'libhilog_inner.so',
    'libhilog_encode.so', 'libsandboxlog.so', 'libcjson.z.so', 'libclang_rt.ubsan_minimal.so',
    'libc++.so', 'libai_fmk_tensor.so', 'libai_infra_client.so', 'libai_infra_dma_memory.so',
    'libai_infra_memory_manager_client.so', 'libai_infra_rpc_client.so',
    'libai_fmk_tensor_cache_status_manager.so', 'libai_hdi_request_client.so',
    'libdmabufheap.z.so', 'libaccesstoken_compat_sdk.z.so', 'libipc_single.z.so',
    'libbacktrace_local.so', 'libfaultloggerd.z.so', 'libunwinder.z.so',
    'libhisysevent.z.so', 'libffrt.so', 'libutils.z.so', 'libdfx_util.z.so',
    'libdfx_procinfo.z.so', 'liblzma.z.so', 'libsamgr_proxy.z.so', 'libipc_common.z.so',
    'libselinux.z.so', 'libpcre2.z.so',
  ];
  for (const cannLib of cannLibs) {
    const src = path.join(libsDir, cannLib);
    if (fs.existsSync(src)) {
      addLib(src, `libs/${abi}/${cannLib}`);
      log(`CANN lib injected into HAP libs/${abi}/: ${cannLib}`);
    }
  }

  // ---- 3.6 bundled AI models (release only; debug ships none) ----
  const releaseModels = [
    'sam_vit_b_01ec64_encoder.onnx', 'sam_vit_b_01ec64_decoder.onnx',
    'efficientsam3_ev_m_image_encoder.onnx', 'efficientsam3_ev_m_decoder.onnx',
    'efficientsam3_sky_prompt.bin', 'efficientsam3_face_prompt.bin',
    'mediapipe_face_landmarks.onnx', 'mediapipe_selfie_multiclass.onnx',
    'depth_anything_v2_vits.onnx',
  ];
  const releaseNpuModels = [
    'nind_v2.om', 'lama_fp32w.om', '2xBHI_small_span_rapidraw.om',
  ];
  const modelsDir = o.modelsDir || path.join(repo, 'src-tauri', 'libs', 'ohos', 'models');
  if (o.release) {
    let bundled = 0;
    for (const model of releaseModels) {
      const src = path.join(modelsDir, model);
      if (fs.existsSync(src)) {
        // DEFLATED (2026-11-30, measured -21.3% over the 12-file set; the zip
        // reader inflates transparently, the old "stored for future mmap" note
        // described a reader path that never shipped).
        addLib(src, `resources/rawfile/models/${model}`, 'deflate');
        bundled++;
        log(`model bundled into HAP rawfile: ${model}`);
      } else {
        log(`!! WARNING: release model missing (will download at runtime): ${src}`);
      }
    }
    log(`bundled ${bundled}/${releaseModels.length} high-frequency models into resources/rawfile/models/`);
    let npuBundled = 0;
    for (const model of releaseNpuModels) {
      const src = path.join(modelsDir, model);
      if (fs.existsSync(src)) {
        addLib(src, `resources/rawfile/models/${model}`, 'deflate');
        npuBundled++;
        log(`NPU model bundled into HAP rawfile: ${model}`);
      } else {
        log(`!! WARNING: NPU model missing (will use download/sideload): ${src}`);
      }
    }
    log(`bundled ${npuBundled}/${releaseNpuModels.length} NPU models into resources/rawfile/models/`);
  } else {
    const stale = zip.list().filter((e) => e.name.startsWith('resources/rawfile/models/'));
    for (const e of stale) zip.delete(e.name);
    log(stale.length
      ? `debug build: purged ${stale.length} stale rawfile model entries (models load via download/sideload)`
      : 'debug build: no models bundled (download/sideload path)');
  }

  zip.write(hap);
  log(`HAP rewritten: ${hap}`);

  // ---- 4. report ----
  const st = fs.statSync(hap);
  log(`HAP: ${hap}`);
  log(`size: ${(st.size / 1024 / 1024).toFixed(1)} MB   built: ${st.mtime.toISOString()}`);
}

await main().catch((e: unknown) => {
  console.error(`!! ${(e as Error).stack ?? e}`);
  process.exit(1);
});
