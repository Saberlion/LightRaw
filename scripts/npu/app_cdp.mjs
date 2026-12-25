#!/usr/bin/env node
// Evaluate a JavaScript expression inside the running LightRaw webview on an
// OHOS device through ArkWeb DevTools (hdc port forward + Chrome DevTools
// Protocol). This drives the app's own production path - for example
// `__TAURI_INTERNALS__.invoke('get_ohos_ai_npu_status')` - without touching
// the UI. Method: docs/porting/HARMONYOS_PORTING.md section 6.13.
//
// usage: node scripts/npu/app_cdp.mjs <hdc target> [expression]
//   no expression  -> list the debuggable pages and print the app's location
//   expression     -> evaluate it (promises are awaited) and print the result
// Needs Node >= 22 (global fetch / WebSocket).
import { execFileSync } from 'node:child_process';

const [target, expression] = process.argv.slice(2);
if (!target) {
  console.error('usage: node app_cdp.mjs <hdc target> [expression]');
  process.exit(64);
}
const hdc = (...args) =>
  execFileSync('hdc', ['-t', target, ...args], { encoding: 'utf8', timeout: 60000 });

function pidOfApp() {
  // `pidof` misses the process: its comm name is cut to 15 characters.
  const lines = hdc('shell', 'ps -ef').split('\n').filter((l) => /io\.github\.CyberTimon\.RapidRAW/.test(l));
  const pid = lines.map((l) => l.trim().split(/\s+/)[1]).find(Boolean);
  if (!pid) throw new Error('LightRaw is not running on the device');
  return pid;
}

async function main() {
  const pid = pidOfApp();
  hdc('fport', 'tcp:9222', `localabstract:webview_devtools_remote_${pid}`);
  try {
    const pages = await (await fetch('http://127.0.0.1:9222/json/list')).json();
    if (!expression) {
      for (const p of pages) console.log(`${p.type}  ${p.title}  ${p.url}`);
      return;
    }
    const page = pages.find((p) => p.type === 'page' && p.webSocketDebuggerUrl);
    if (!page) throw new Error('no debuggable page');
    const ws = new WebSocket(page.webSocketDebuggerUrl);
    await new Promise((ok, fail) => {
      ws.onopen = ok;
      ws.onerror = () => fail(new Error('websocket error'));
    });
    const reply = new Promise((ok) => {
      ws.onmessage = (m) => ok(JSON.parse(m.data));
    });
    ws.send(JSON.stringify({ id: 1, method: 'Runtime.evaluate', params: { expression, awaitPromise: true, returnByValue: true } }));
    const msg = await reply;
    ws.close();
    if (msg.error || msg.result?.exceptionDetails) {
      console.error(JSON.stringify(msg.error ?? msg.result.exceptionDetails, null, 2));
      process.exit(1);
    }
    console.log(JSON.stringify(msg.result.result.value, null, 2));
  } finally {
    hdc('fport', 'rm', 'tcp:9222', `localabstract:webview_devtools_remote_${pid}`);
  }
}

main().catch((e) => {
  console.error(String(e.message ?? e));
  process.exit(1);
});
