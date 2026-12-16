// Records the dashboard's privacy-budget explorer as PNG frames for the README GIF.
//
//   node scripts/record_dashboard.mjs <out-dir> [light|dark]
//
// Drives headless Chrome over the DevTools protocol: drags the noise slider,
// then sweeps the cursor across both charts so their tooltips show. Writes
// frames plus frames.json (cursor position and duration per frame), which
// scripts/frames_to_gif.py turns into the GIF. Needs Node 22+ and Chrome; set
// CHROME to point at another Chrome binary.
import { spawn } from "node:child_process";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const CHROME = process.env.CHROME || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const PAGE = resolve(fileURLToPath(new URL("..", import.meta.url)), "docs", "index.html");
const [outDir, theme = "light"] = process.argv.slice(2);
if (!outDir || !["light", "dark"].includes(theme)) {
  console.error("usage: node scripts/record_dashboard.mjs <out-dir> [light|dark]");
  process.exit(2);
}

function launchChrome(profile) {
  const proc = spawn(CHROME, [
    "--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`,
    "--hide-scrollbars", "--no-first-run", "--no-default-browser-check", "--mute-audio", "about:blank",
  ], { stdio: ["ignore", "ignore", "pipe"] });
  return new Promise((ok, fail) => {
    let err = "";
    proc.stderr.on("data", chunk => {
      err += chunk;
      const m = err.match(/DevTools listening on (ws:\/\/[^\s]+)/);
      if (m) ok({ proc, port: new URL(m[1]).port });
    });
    proc.on("exit", code => fail(new Error(`Chrome exited (${code}): ${err}`)));
  });
}

function connect(url) {
  const ws = new WebSocket(url);
  const pending = new Map(), listeners = new Set();
  let next = 0;
  ws.onmessage = ev => {
    const msg = JSON.parse(ev.data);
    if (msg.id && pending.has(msg.id)) {
      const { ok, fail } = pending.get(msg.id);
      pending.delete(msg.id);
      msg.error ? fail(new Error(msg.error.message)) : ok(msg.result);
    } else if (msg.method) for (const l of listeners) l(msg);
  };
  const send = (method, params = {}) => new Promise((ok, fail) => {
    const id = ++next;
    pending.set(id, { ok, fail });
    ws.send(JSON.stringify({ id, method, params }));
  });
  const once = method => new Promise(ok => {
    const l = msg => { if (msg.method === method) { listeners.delete(l); ok(msg.params); } };
    listeners.add(l);
  });
  return new Promise((ok, fail) => {
    ws.onopen = () => ok({ send, once, close: () => ws.close() });
    ws.onerror = fail;
  });
}

const ease = t => (t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2);

const profile = await mkdtemp(join(tmpdir(), "fedpriv-chrome-"));
const { proc, port } = await launchChrome(profile);
try {
  await mkdir(outDir, { recursive: true });
  const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
  const cdp = await connect(targets.find(t => t.type === "page").webSocketDebuggerUrl);
  const js = async expr => (await cdp.send("Runtime.evaluate",
    { expression: expr, returnByValue: true, awaitPromise: true })).result.value;

  await cdp.send("Page.enable");
  await cdp.send("Emulation.setDeviceMetricsOverride", { width: 1000, height: 1300, deviceScaleFactor: 1, mobile: false });
  await cdp.send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: theme }] });
  const loaded = cdp.once("Page.loadEventFired");
  await cdp.send("Page.navigate", { url: pathToFileURL(PAGE).href });
  await loaded;
  await js("document.fonts.ready.then(() => true)");

  const rect = sel => js(`(() => { const r = document.querySelector(${JSON.stringify(sel)}).getBoundingClientRect();
    return { x: r.left, y: r.top, w: r.width, h: r.height }; })()`);
  const card = await rect("section[aria-labelledby=explorer-h]");
  const pad = 14;
  const clip = { x: card.x - pad, y: card.y - pad, width: card.w + 2 * pad, height: card.h + 2 * pad, scale: 1 };
  if (clip.y + clip.height > 1300) throw new Error("explorer card does not fit the viewport");

  const slider = await rect("#sigma");
  const range = await js("[S[0].sigma, S[S.length - 1].sigma]");
  const thumb = 16;
  const sliderX = sigma => slider.x + thumb / 2
    + (Math.log(sigma / 0.3) / Math.log(100)) * (slider.w - thumb);
  const sliderY = slider.y + slider.h / 2;
  const plot = async sel => {
    const r = await rect(`${sel} svg`);
    return { x0: r.x + r.w * 0.12, x1: r.x + r.w * 0.97, y: r.y + r.h * 0.45 };
  };
  const rounds = await plot("#c-rounds");
  const utility = await plot("#c-utility");

  const frames = [];
  const cursor = { x: slider.x + slider.w * 0.7, y: sliderY + 70, down: false };
  const settle = () => js("new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => r(true))))");
  async function shot(ms) {
    await settle();
    const { data } = await cdp.send("Page.captureScreenshot", { format: "png", clip });
    const file = `f${String(frames.length).padStart(4, "0")}.png`;
    await writeFile(join(outDir, file), Buffer.from(data, "base64"));
    frames.push({ file, ms, x: cursor.x - clip.x, y: cursor.y - clip.y });
  }
  const mouse = (type, extra = {}) => cdp.send("Input.dispatchMouseEvent", {
    type, x: cursor.x, y: cursor.y, button: cursor.down || type !== "mouseMoved" ? "left" : "none",
    buttons: cursor.down ? 1 : 0, ...extra,
  });
  async function moveTo(x, y, steps, ms = 60) {
    const x0 = cursor.x, y0 = cursor.y;
    for (let i = 1; i <= steps; i++) {
      const t = ease(i / steps);
      cursor.x = x0 + (x - x0) * t;
      cursor.y = y0 + (y - y0) * t;
      await mouse("mouseMoved");
      await shot(ms);
    }
  }
  async function press() { cursor.down = true; await mouse("mousePressed", { clickCount: 1 }); }
  async function release() { cursor.down = false; await mouse("mouseReleased", { clickCount: 1 }); }

  const start = await js("sliderToSigma(+document.getElementById('sigma').value)");
  await shot(1100);
  await moveTo(sliderX(start), sliderY, 9);
  await shot(250);
  await press();
  await moveTo(sliderX(range[0] * 1.05), sliderY, 16);   // less noise: ε climbs, AUROC nears FedAvg
  await shot(700);
  await moveTo(sliderX(range[1] * 0.95), sliderY, 24);   // more noise: ε falls below 1, AUROC drops
  await shot(700);
  await moveTo(sliderX(start), sliderY, 14);             // back to ε ≈ 4
  await release();
  await shot(700);
  await moveTo(rounds.x0, rounds.y, 10);
  await moveTo(rounds.x1, rounds.y, 18);
  await shot(500);
  await moveTo(utility.x0, utility.y, 8);
  await moveTo(utility.x1, utility.y, 18);
  await shot(500);
  await moveTo(utility.x1 + 40, utility.y + 160, 6);
  await shot(1100);

  await writeFile(join(outDir, "frames.json"), JSON.stringify({ theme, frames }, null, 1));
  console.log(`${frames.length} frames → ${outDir}`);
  cdp.close();
} finally {
  const exited = new Promise(ok => proc.once("exit", ok));
  proc.kill();
  await exited;
  // Chrome's helper processes can still be writing to the profile; cleanup is best effort.
  await rm(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 }).catch(() => {});
}
