/*
 * Japanese UI smoke tests. No real Gemini API key or paid API request is used.
 *
 * The first context talks to the real local app, checking input validation and
 * temporary key handling. The second context stubs API responses only inside
 * Playwright, so its deterministic candidates never enter the app's data store.
 *
 * Requirements: Python environment with OpenReel JP, ffmpeg, Playwright, and a
 * compatible Chromium. Run with: node tests/ui_smoke.cjs
 * Optional environment variables:
 *   OPENREEL_PYTHON             Python executable (default: .venv or python)
 *   OPENREEL_PLAYWRIGHT_MODULE  require() path (default: playwright)
 *   OPENREEL_BROWSER_PATH      installed Chromium executable
 *   OPENREEL_CHROMIUM_MODULE   @sparticuz/chromium build/index.js, if used
 *   OPENREEL_UI_SCREENSHOTS    screenshot output directory (default: temp dir)
 */
'use strict';

const assert = require('node:assert/strict');
const { spawn, execFileSync } = require('node:child_process');
const fs = require('node:fs');
const net = require('node:net');
const os = require('node:os');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { chromium } = require(process.env.OPENREEL_PLAYWRIGHT_MODULE || 'playwright');

const root = path.resolve(__dirname, '..');
const temporary = fs.mkdtempSync(path.join(os.tmpdir(), 'openreel-ui-'));
const screenshots = process.env.OPENREEL_UI_SCREENSHOTS || path.join(temporary, 'screenshots');
fs.mkdirSync(screenshots, { recursive: true });
let server;
let browser;
let serverLog = '';

function wait(ms) { return new Promise(resolve => setTimeout(resolve, ms)); }
async function availablePort() {
  return new Promise((resolve, reject) => {
    const socket = net.createServer();
    socket.on('error', reject);
    socket.listen(0, '127.0.0.1', () => {
      const port = socket.address().port;
      socket.close(() => resolve(port));
    });
  });
}

async function startServer() {
  const venv = path.join(root, '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
  const python = process.env.OPENREEL_PYTHON || (fs.existsSync(venv) ? venv : 'python');
  const port = await availablePort();
  const origin = `http://127.0.0.1:${port}`;
  server = spawn(python, ['-u', '-m', 'openreel.studio.cli', 'serve', '--no-browser', '--port', String(port), '--data-dir', path.join(temporary, 'data')], {
    cwd: root,
    env: { ...process.env, GEMINI_API_KEY: '', GOOGLE_API_KEY: '', PYTHONUNBUFFERED: '1' },
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  server.stdout.on('data', data => { serverLog += data; });
  server.stderr.on('data', data => { serverLog += data; });
  server.on('error', error => { serverLog += error.message; });
  for (let attempt = 0; attempt < 100; attempt++) {
    try {
      const response = await fetch(`${origin}/api/system`);
      if (response.ok) return origin;
    } catch { /* The app is still starting. */ }
    if (server.exitCode !== null) break;
    await wait(300);
  }
  throw new Error(`Local app did not become ready.\n${serverLog}`);
}

async function launchBrowser() {
  const options = { headless: true };
  if (process.env.OPENREEL_BROWSER_PATH) {
    options.executablePath = process.env.OPENREEL_BROWSER_PATH;
    options.args = ['--no-sandbox'];
  } else if (process.env.OPENREEL_CHROMIUM_MODULE) {
    const binary = (await import(pathToFileURL(path.resolve(process.env.OPENREEL_CHROMIUM_MODULE)).href)).default;
    options.executablePath = await binary.executablePath();
    options.args = binary.args;
  }
  return chromium.launch(options);
}

async function assertNoOverflow(page) {
  const size = await page.evaluate(() => ({ width: innerWidth, body: document.body.scrollWidth, page: document.documentElement.scrollWidth }));
  assert.ok(size.body <= size.width && size.page <= size.width, JSON.stringify(size));
}

async function inputChecks(origin) {
  const context = await browser.newContext({ viewport: { width: 1440, height: 1080 } });
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(origin, { waitUntil: 'networkidle' });
  await page.locator('#analyzeButton:not([disabled])').waitFor();
  assert.equal(await page.locator('input[name=mode]:checked').inputValue(), 'visual');
  assert.equal(await page.locator('#layout').inputValue(), 'fit');
  assert.equal(await page.locator('#jobList').innerText(), '作業を始めると、ここに残ります。');
  await assertNoOverflow(page);
  await page.screenshot({ path: path.join(screenshots, 'input-desktop.png'), fullPage: true });

  await page.getByRole('tab', { name: '保存場所を指定' }).click();
  await page.locator('#inputPath').fill(path.join(temporary, 'does-not-exist.mp4'));
  await page.locator('#minSeconds').fill('61');
  await page.locator('#analyzeButton').click();
  assert.match(await page.locator('#newError').innerText(), /最短の長さ/);
  await page.locator('#minSeconds').fill('8');
  await page.locator('#analyzeButton').click();
  assert.match(await page.locator('#newError').innerText(), /先にGemini/);

  // Connection POST only keeps this placeholder in app memory; it does not
  // verify the key, request a model list, or perform an analysis.
  await page.locator('#apiKey').fill('ui-test-placeholder-not-a-real-key');
  await page.locator('#connectButton').click();
  await page.locator('#connectionMessage.success').waitFor();
  assert.equal(await page.locator('#apiKey').inputValue(), '');
  assert.equal(await page.evaluate(() => localStorage.length + sessionStorage.length), 0);
  assert.equal(await page.locator('#connectionPillText').innerText(), '接続設定済み');
  await page.locator('#analyzeButton').click();
  await page.locator('#analyzeButton:not([disabled])').waitFor();
  assert.match(await page.locator('#newError').innerText(), /存在|見つか|動画|ファイル/);
  assert.equal((await (await page.request.get(`${origin}/api/jobs`)).json()).jobs.length, 0);

  await page.getByRole('tab', { name: 'ファイルを選ぶ' }).click();
  await page.locator('#analyzeButton').click();
  assert.match(await page.locator('#newError').innerText(), /元の動画ファイルを選んで/);
  await page.locator('input[name=mode][value=speech]').check();
  assert.match(await page.locator('#modeHint').innerText(), /話している内容/);
  await page.locator('#layout').selectOption('center');
  assert.match(await page.locator('#layoutHint').innerText(), /端にある/);
  await page.getByRole('tab', { name: 'YouTubeのURL' }).click();
  await page.getByRole('tab', { name: 'YouTubeのURL' }).press('ArrowLeft');
  assert.equal(await page.getByRole('tab', { name: '保存場所を指定' }).getAttribute('aria-selected'), 'true');

  await page.request.delete(`${origin}/api/connection`);
  await page.reload({ waitUntil: 'networkidle' });
  await page.setViewportSize({ width: 390, height: 844 });
  await assertNoOverflow(page);
  await page.screenshot({ path: path.join(screenshots, 'input-mobile.png'), fullPage: true });
  await page.getByRole('tab', { name: '保存場所を指定' }).click();
  await page.locator('#inputPath').fill(path.join(temporary, 'does-not-exist.mp4'));
  await page.locator('#analyzeButton').click();
  assert.match(await page.locator('#newError').innerText(), /先にGemini/);
  await page.screenshot({ path: path.join(screenshots, 'input-mobile-error.png'), fullPage: true });
  assert.deepEqual(errors, []);
  await context.close();
}

function fixtureJob() {
  const candidate = (id, title, start, status, selected) => ({
    id, title, reason: '画面UIの回帰テスト用データです。実際のAI分析結果ではありません。',
    segments: [{ start, end: start + 8 }], setup: '色と図形が現れる。', action: '画面の中央で図形が動く。', result: '動きが落ち着く。',
    main_relevance: 0.8, complete: status === 'accepted', confidence: 0.8,
    evidence: [{ time: start + 2, description: 'この時刻の元動画を確認できます。', phase: 'action' }],
    warnings: status === 'needs_review' ? ['終わり方を映像で確認してください。'] : [], status, selected,
  });
  return {
    id: 'ui-fixture', name: 'UI回帰テスト用の動画', status: 'ready', stage: '候補の確認待ち', progress: 1,
    settings: { mode: 'visual', model: 'test-model', min_seconds: 8, max_seconds: 60, max_clips: 3, layout: 'fit', aspect_ratio: '9:16', review_export: true, max_model_calls: 80 },
    media: { duration: 15, width: 640, height: 360, fps: 30, has_audio: false },
    report: { theme: '色と図形の動き（UI検証用）', summary: '候補の操作と状態表示を確認するための、テスト専用データです。', candidates: [candidate('first', '図形が動く場面', 0, 'accepted', true), candidate('second', '後半の変化', 6, 'needs_review', false)], warnings: [], coverage: [{ start: 0, end: 15, status: 'analyzed' }], model_calls: 4 },
    exports: {}, warnings: [], updated_at: new Date().toISOString(),
  };
}

async function candidateChecks(origin) {
  const videoFile = path.join(temporary, 'ui-fixture.mp4');
  execFileSync('ffmpeg', ['-hide_banner', '-loglevel', 'error', '-f', 'lavfi', '-i', 'testsrc2=duration=15:size=640x360:rate=30', '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', videoFile]);
  const media = fs.readFileSync(videoFile);
  let job = fixtureJob();
  const requests = [];
  const context = await browser.newContext({ viewport: { width: 1440, height: 1080 } });
  await context.route('**/api/**', async route => {
    const request = route.request();
    const pathname = new URL(request.url()).pathname;
    const json = async (body, status = 200) => route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(body) });
    if (pathname === '/api/system') return json({ name: 'OpenReel JP', version: 'UI TEST', ffmpeg: true, ffprobe: true, api_key_configured: true, default_model: 'test-model' });
    if (pathname === '/api/jobs') return json({ jobs: [job] });
    if (pathname.endsWith('/source') || pathname.includes('/clips/')) return route.fulfill({ status: 200, contentType: 'video/mp4', body: media });
    if (pathname.includes('/candidates/')) {
      const body = request.postDataJSON();
      const id = pathname.split('/').at(-1);
      requests.push({ action: 'patch', id, body });
      const item = job.report.candidates.find(c => c.id === id);
      Object.assign(item, body);
      if (body.segments) { item.status = 'needs_review'; item.selected = false; item.complete = false; }
      return json(job);
    }
    if (pathname.endsWith('/render')) {
      const body = request.postDataJSON();
      requests.push({ action: 'render', body });
      job.status = 'completed'; job.stage = '書き出し完了。AI確認が必要な動画があります。';
      for (const id of body.candidate_ids) job.exports[id] = { status: 'completed', url: `/api/jobs/ui-fixture/clips/${id}`, qc: { ok: true }, review: { status: id === 'first' ? 'failed' : 'not_run', reason: id === 'first' ? 'テスト：結末の表示が不足しています。' : 'テスト：AI確認は未実施です。' } };
      return json(job);
    }
    if (pathname.endsWith('/resume')) {
      const body = request.postDataJSON();
      requests.push({ action: 'resume', body });
      job.settings.max_model_calls = body.max_model_calls;
      job.status = 'ready'; job.stage = '保存済み結果から再開しました'; job.error = null;
      return json(job);
    }
    if (pathname.endsWith('/cancel')) {
      requests.push({ action: 'cancel' }); job.status = 'cancelled'; job.stage = '処理を中断しました';
      return json(job);
    }
    if (pathname === '/api/jobs/ui-fixture') return json(job);
    return json({ detail: `Unexpected test request: ${pathname}` }, 400);
  });
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(`${origin}/#job/ui-fixture`, { waitUntil: 'networkidle' });
  await page.locator('[data-candidate-id=first]').waitFor();
  const first = page.locator('[data-candidate-id=first]');
  const second = page.locator('[data-candidate-id=second]');
  assert.match(await page.locator('#renderCount').innerText(), /1 本/);
  await assertNoOverflow(page);
  await page.screenshot({ path: path.join(screenshots, 'candidates-desktop-TEST.png'), fullPage: true });

  await second.locator('[data-action=select]').check();
  await page.waitForFunction(() => document.getElementById('renderCount').textContent.includes('2 本'));
  await first.locator('[data-detail=edit]>summary').click();
  await first.locator('input[name=title]').fill('変更した候補名');
  await first.locator('input[name=start]').fill('0:01.000');
  await first.locator('input[name=end]').fill('0:09.000');
  await wait(2300); // Polling must not replace a draft while it is being edited.
  assert.equal(await first.locator('input[name=title]').inputValue(), '変更した候補名');
  await first.getByRole('button', { name: '変更を保存' }).click();
  await page.waitForFunction(() => document.getElementById('renderCount').textContent.includes('1 本'));
  assert.equal(requests.find(r => r.action === 'patch' && r.body.segments).body.segments[0].start, 1);
  assert.equal(await first.locator('[data-action=select]').isChecked(), false);

  await second.locator('[data-detail=edit]>summary').click();
  await second.getByRole('button', { name: '区間を追加' }).click();
  await second.getByRole('button', { name: '区間を追加' }).click();
  await second.getByRole('button', { name: '区間を追加' }).click();
  assert.equal(await second.locator('.segment-row').count(), 3);
  assert.match(await page.locator('#jobActionError').innerText(), /3個まで/);
  const rows = second.locator('.segment-row');
  for (const [index, start, end] of [[0, '0', '4'], [1, '3', '7'], [2, '8', '12']]) {
    await rows.nth(index).locator('[name=start]').fill(start);
    await rows.nth(index).locator('[name=end]').fill(end);
  }
  await second.getByRole('button', { name: '変更を保存' }).click();
  assert.match(await second.locator('.card-error').innerText(), /重ならない/);
  await second.getByRole('button', { name: '変更を戻す' }).click();
  assert.equal(await second.locator('.segment-row').count(), 1);

  await first.locator('[data-action=select]').check();
  await page.waitForFunction(() => document.getElementById('renderCount').textContent.includes('2 本'));
  await page.locator('#renderButton').click();
  await page.locator('.export-result').first().waitFor();
  assert.deepEqual(requests.find(r => r.action === 'render').body.candidate_ids, ['first', 'second']);
  assert.match(await first.locator('.export-result').innerText(), /AI確認：問題あり/);
  assert.match(await second.locator('.export-result').innerText(), /AI確認：未実施/);
  assert.equal(await page.getByText('AI確認：合格', { exact: true }).count(), 0);
  await page.setViewportSize({ width: 390, height: 844 });
  await assertNoOverflow(page);
  await page.screenshot({ path: path.join(screenshots, 'exports-mobile-TEST.png'), fullPage: true });

  job.status = 'failed'; job.error = 'テスト：AI依頼回数の上限に達しました'; job.settings.max_model_calls = 4;
  await page.reload({ waitUntil: 'networkidle' });
  await page.locator('#resumeBudget').waitFor();
  assert.equal(await page.locator('#resumeBudget').inputValue(), '4');
  await page.locator('#resumeBudget').fill('10');
  await page.locator('#resumeJob').click();
  await page.waitForFunction(() => document.getElementById('jobBadge').textContent === '候補の確認待ち');
  assert.equal(requests.find(r => r.action === 'resume').body.max_model_calls, 10);
  job.status = 'analyzing'; job.stage = 'テスト：分析中'; job.progress = 0.4;
  await page.reload({ waitUntil: 'networkidle' });
  await page.locator('#cancelJob').click();
  await page.waitForFunction(() => document.getElementById('jobBadge').textContent === '中断済み');
  assert.ok(requests.some(r => r.action === 'cancel'));
  assert.equal(await page.locator('#resumeJob').isVisible(), true);
  await assertNoOverflow(page);
  assert.deepEqual(errors, []);
  await context.close();
}

async function cleanup() {
  if (browser) await browser.close().catch(() => {});
  if (server) server.kill('SIGTERM');
  // Keep screenshots and test data in this uniquely created temporary folder
  // for inspection; no file is written to a user's configured job directory.
}

(async () => {
  const origin = await startServer();
  browser = await launchBrowser();
  await inputChecks(origin);
  await candidateChecks(origin);
  console.log(JSON.stringify({ ok: true, real_api_key_used: false, actual_input_ui: 'passed', isolated_stub_candidate_ui: 'passed', desktop_width: 1440, mobile_width: 390, screenshots }));
  await cleanup();
})().catch(async error => {
  console.error(error);
  await cleanup();
  process.exitCode = 1;
});
