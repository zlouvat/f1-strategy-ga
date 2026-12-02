// Debug helper: print where the replay places each car label at a given video time.
// node tools/replay-recorder/debug_labels.mjs <race> <videoSeconds>
import puppeteer from 'puppeteer-core';
const [race = '2024_italian_grand_prix', v = '60'] = process.argv.slice(2);
const b = await puppeteer.launch({ executablePath: 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe', headless: 'new',
  args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'], defaultViewport: { width: 1280, height: 720 } });
const page = await b.newPage();
await page.goto(`http://127.0.0.1:8766/replay/?race=${race}&record=1`, { waitUntil: 'networkidle0' });
await page.waitForFunction('window.REPLAY && window.REPLAY.ready');
await page.evaluate(x => window.REPLAY.renderAt(x), Number(v));
console.log(await page.evaluate(() => [...document.querySelectorAll('.carlabel')].map(e => `${e.textContent}: display=${e.style.display || 'shown'} ${e.dataset.debug || ''}`).join('\n')));
await b.close();
