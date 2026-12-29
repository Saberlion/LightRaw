#!/usr/bin/env node
// GPU functional check over the debug build's WebView CDP socket (same mechanism as
// .omo/e2e-adaptation-2026-12-29/e2e-cdp.mjs): load the test photo, let the editor
// render it (which builds the GpuProcessor), then call apply_adjustments directly.
// In the no-GPU degraded path apply_adjustments rejects with
// "Superseded or worker failed"; with a working GPU it resolves to image bytes.
// usage: node gpu-check.mjs <hdc-target>
import { execFileSync } from 'node:child_process';
import { basename, join } from 'node:path';

const [target] = process.argv.slice(2);
if (!target) throw new Error('usage: node gpu-check.mjs <hdc-target>');
const imagePath = '/data/storage/el2/base/files/appdata/test_photo2.jpg';
const port = target === '3QC0124C03000184' ? 9323 : 9324;
const hdcPath = join(process.env.USERPROFILE, 'ohos-devstudio/sdk/default/openharmony/native/../toolchains/hdc.exe');
const hdc = (...args) => execFileSync(hdcPath, ['-t', target, ...args], { encoding: 'utf8', timeout: 60000 });

// The main process ends with the bundle name; `:gpu` / `:render` children do not.
const lines = hdc('shell', 'ps -ef').split('\n').filter((line) => /io\.github\.CyberTimon\.RapidRAW$/.test(line.trim()));
const pid = lines.map((line) => line.trim().split(/\s+/)[1]).find(Boolean);
if (!pid) throw new Error('LightRaw is not running');
hdc('fport', `tcp:${port}`, `localabstract:webview_devtools_remote_${pid}`);
let ws;
let nextId = 0;
const pending = new Map();
async function evaluate(expression) {
  const id = ++nextId;
  const reply = new Promise((resolve, reject) => pending.set(id, { resolve, reject }));
  ws.send(JSON.stringify({ id, method: 'Runtime.evaluate', params: { expression, awaitPromise: true, returnByValue: true } }));
  const msg = await reply;
  if (msg.error || msg.result?.exceptionDetails) throw new Error(JSON.stringify(msg.error ?? msg.result.exceptionDetails));
  return msg.result.result.value;
}
const invoke = async (name, args = {}) => {
  const started = Date.now();
  try {
    const value = await evaluate(`__TAURI_INTERNALS__.invoke(${JSON.stringify(name)}, ${JSON.stringify(args)})`);
    let size;
    if (value instanceof ArrayBuffer) size = value.byteLength;
    else if (ArrayBuffer.isView(value)) size = value.byteLength;
    else if (Array.isArray(value)) size = value.length;
    return { ok: true, callMs: Date.now() - started, size, sample: typeof value === 'object' ? undefined : value };
  } catch (error) {
    return { ok: false, callMs: Date.now() - started, error: String(error).slice(0, 300) };
  }
};
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

try {
  const pages = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
  const page = pages.find((item) => item.type === 'page' && item.webSocketDebuggerUrl);
  if (!page) throw new Error('no debuggable page');
  ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => { ws.onopen = resolve; ws.onerror = reject; });
  ws.onmessage = (event) => {
    const msg = JSON.parse(event.data);
    const waiter = pending.get(msg.id);
    if (waiter) { pending.delete(msg.id); waiter.resolve(msg); }
  };
  const result = {};
  const settings = await evaluate(`__TAURI_INTERNALS__.invoke('load_settings')`);
  if (process.argv[4] === 'waveform-on') {
    // persist the scopes panel so it is visible after the next launch
    await invoke('save_settings', { settings: { ...settings, autoDownloadModels: false, isWaveformVisible: true } });
    console.log(JSON.stringify({ target, pid, waveform: 'on' }));
    process.exit(0);
  }
  if (process.argv[4] === 'settings-print') {
    console.log(JSON.stringify({ target, pid, isWaveformVisible: settings.isWaveformVisible, keys: Object.keys(settings).length }));
    process.exit(0);
  }
  await invoke('save_settings', { settings: { ...settings, autoDownloadModels: false } });
  result.loadImage = await invoke('load_image', { path: imagePath });
  await sleep(6000);
  result.uiText = String(await evaluate('document.body.innerText')).replace(/\s+/g, ' ').slice(0, 200);
  const base = { jsAdjustments: {}, original: false, isInteractive: false, targetResolution: null, roi: null };
  result.adjustOriginal = await invoke('apply_adjustments', { ...base, original: true, requestAnalytics: true, computeWaveform: false, activeWaveformChannel: null });
  result.adjustEdited = await invoke('apply_adjustments', {
    ...base,
    jsAdjustments: { exposure: 0.5, contrast: 10, saturation: 10 },
    requestAnalytics: true,
    computeWaveform: true,
    activeWaveformChannel: 'luma',
  });
  result.cropPreview = await invoke('generate_uncropped_preview', { jsAdjustments: {} });
  console.log(JSON.stringify({ target, pid, result }, null, 2));
} finally {
  if (ws) ws.close();
  hdc('fport', 'rm', `tcp:${port}`, `localabstract:webview_devtools_remote_${pid}`);
}
