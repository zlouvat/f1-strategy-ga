// record.mjs -- render the 3D replay to an MP4, frame by frame.
//
// The replay page (docs/replay/) exposes window.REPLAY.renderAt(videoSeconds), which draws
// one frame as a pure function of the video time. This script opens the page in headless
// Microsoft Edge (or Chrome), calls renderAt for every frame, screenshots it, and pipes the
// frames into ffmpeg. Because each frame is rendered on its own, the video is smooth no
// matter how slow the software renderer is.
//
// Usage (from the project folder, with docs/ served on port 8766):
//   python -m http.server 8766 --directory docs
//   node tools/replay-recorder/record.mjs --race 2024_spanish_grand_prix --out docs/replay/video/2024_spanish_grand_prix.mp4
//   node tools/replay-recorder/record.mjs --race 2024_spanish_grand_prix --stills 3,30,90 --out output/stills
//
// Options: --fps 30, --ffmpeg <path> (default: the one bundled with the imageio-ffmpeg Python package),
//          --browser <path to msedge.exe or chrome.exe>, --base http://127.0.0.1:8766/replay/

import { spawn, execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import puppeteer from 'puppeteer-core';

const arg = (name, dflt) => { const i = process.argv.indexOf(`--${name}`); return i > 0 ? process.argv[i + 1] : dflt; };
const race = arg('race', '2024_spanish_grand_prix');
const out = arg('out', `docs/replay/video/${race}.mp4`);
const fps = Number(arg('fps', 30));
const base = arg('base', 'http://127.0.0.1:8766/replay/');
const stills = arg('stills', null);
const browser = arg('browser', [
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  'C:/Program Files/Microsoft/Edge/Application/msedge.exe',
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
].find(p => existsSync(p)));
const ffmpeg = arg('ffmpeg', null) || execFileSync('python', ['-c', 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())']).toString().trim();

// --gl gpu (default): use the graphics card through ANGLE/Direct3D; --gl swiftshader: software rendering (slow, works anywhere)
const gl = arg('gl', 'gpu');
const glArgs = gl === 'gpu'
  ? ['--use-angle=d3d11', '--enable-gpu', '--ignore-gpu-blocklist', '--enable-unsafe-webgpu']
  : ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'];
// Open (or re-open after a crash) the browser on the replay page.
let b, page;
async function open() {
  if (b) await b.close().catch(() => {});
  b = await puppeteer.launch({
    executablePath: browser,
    headless: 'new',
    args: [...glArgs, '--hide-scrollbars', '--window-size=1280,720'],
    defaultViewport: { width: 1280, height: 720, deviceScaleFactor: 1 },
  });
  page = await b.newPage();
  page.on('console', m => { if (m.type() === 'error' && !m.text().includes('404')) console.error('[page]', m.text()); });
  await page.goto(`${base}?race=${race}&record=1`, { waitUntil: 'networkidle0', timeout: 120000 });
  await page.waitForFunction('window.REPLAY && (window.REPLAY.ready || window.REPLAY.error)', { timeout: 120000 });
  const err = await page.evaluate('window.REPLAY.error');
  if (err) { console.error('Replay failed to load:', err); await b.close(); process.exit(1); }
}
await open();
const duration = await page.evaluate('window.REPLAY.duration');

const bench = arg('bench', null);
if (bench) {                                    // time N frames: render + screenshot, no encoding
  const n = Number(bench), t = Date.now();
  let shot = 0;
  for (let f = 0; f < n; f++) {
    await page.evaluate(x => window.REPLAY.renderAt(x), 20 + f * 2);
    const s = Date.now();
    await page.screenshot({ type: 'jpeg', quality: 92 });
    shot += Date.now() - s;
  }
  const renderer = await page.evaluate(() => { const c = document.createElement('canvas').getContext('webgl2'); const e = c && c.getExtension('WEBGL_debug_renderer_info'); return e ? c.getParameter(e.UNMASKED_RENDERER_WEBGL) : 'unknown'; });
  console.log(`${gl}: ${((Date.now() - t) / n).toFixed(0)} ms/frame (screenshot ${(shot / n).toFixed(0)} ms) on ${renderer}`);
  await b.close();
  process.exit(0);
}

if (stills) {                                   // a few PNG stills, for checking the look
  mkdirSync(out, { recursive: true });
  // "pit" = the moment of the ghost's first pit stop (mid stop)
  const times = await Promise.all(stills.split(',').map(async s => s === 'pit'
    ? page.evaluate(() => window.REPLAY.videoAt(window.REPLAY.ghostLapEnd(window.REPLAY.ghostPitLaps[0]) + 1))
    : Number(s)));
  for (const v of times) {
    await page.evaluate(x => window.REPLAY.renderAt(x), v);
    writeFileSync(join(out, `${race}_${String(v).padStart(5, '0')}s.png`), await page.screenshot({ type: 'png' }));
    console.log(`still at ${v}s`);
  }
  await b.close();
  process.exit(0);
}

mkdirSync(dirname(out), { recursive: true });
const enc = spawn(ffmpeg, ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(fps), '-c:v', 'mjpeg', '-i', '-',
  // JPEG frames are full-range; convert to standard (TV-range) yuv420p so every browser shows the right colours.
  '-vf', 'scale=in_range=full:out_range=tv,format=yuv420p', '-color_range', 'tv',
  '-c:v', 'libx264', '-crf', '28', '-preset', 'slow', '-movflags', '+faststart', out], { stdio: ['pipe', 'inherit', 'inherit'] });
const frames = Math.round(duration * fps);
const t0 = Date.now();
let crashes = 0;
for (let f = 0; f < frames; f++) {
  let jpg;
  try {
    await page.evaluate(x => window.REPLAY.renderAt(x), f / fps);
    jpg = await page.screenshot({ type: 'jpeg', quality: 92 });
  } catch (e) {
    // The browser died (e.g. out of GPU memory): every frame is independent, so re-open and redo this one.
    if (++crashes > 5) throw e;
    console.error(`browser crashed at frame ${f} (${e.message}); re-opening (${crashes}/5)`);
    await open();
    f -= 1;
    continue;
  }
  if (!enc.stdin.write(jpg)) await new Promise(r => enc.stdin.once('drain', r));
  if (f % 300 === 0) {
    const el = (Date.now() - t0) / 1000;
    console.log(`frame ${f}/${frames}  ${el.toFixed(0)} s elapsed, ~${((frames - f) * el / Math.max(f, 1) / 60).toFixed(1)} min left`);
  }
}
enc.stdin.end();
await new Promise(r => enc.on('close', r));
await page.evaluate(x => window.REPLAY.renderAt(x), Math.min(75, duration / 2));
writeFileSync(out.replace(/\.mp4$/, '.jpg'), await page.screenshot({ type: 'jpeg', quality: 85 }));   // poster frame
await b.close();
console.log(`wrote ${out} (${frames} frames) in ${((Date.now() - t0) / 60000).toFixed(1)} min`);
