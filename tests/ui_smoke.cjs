/*
 * Japanese UI smoke tests. No real AI login or paid API request is used.
 *
 * Real local app checks cover validation, temporary key handling, and a manual
 * video import/export. Model discovery, OAuth, media setup and AI candidates
 * are stubbed only inside Playwright; no test credentials reach an AI service.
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

async function chooseProvider(page, provider) {
  const input = page.locator(`input[name=provider][value=${provider}]`);
  if (!(await input.isVisible())) await page.locator('#providerChoice > summary').click();
  await input.check();
}

async function inputChecks(origin) {
  const context = await browser.newContext({ viewport: { width: 1440, height: 1080 } });
  // Only discovery is stubbed: submitting the placeholder key keeps it in the
  // real app's memory, and never sends that placeholder to Google's API.
  await context.route('**/api/models*', route => route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ models: [{ id: 'gemini-ui-test', name: 'UIテスト専用モデル' }], recommended_model: 'gemini-ui-test' }) }));
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(origin, { waitUntil: 'networkidle' });
  await page.locator('#analyzeButton:not([disabled])').waitFor();
  assert.equal(await page.locator('input[name=provider]:checked').count(), 0);
  assert.equal(await page.locator('input[name=mode]:checked').inputValue(), 'visual');
  assert.equal(await page.locator('#layout').inputValue(), 'fit');
  assert.equal(await page.locator('#jobList').innerText(), '作業を始めると、ここに残ります。');
  await assertNoOverflow(page);
  await page.screenshot({ path: path.join(screenshots, 'input-desktop.png'), fullPage: true });
  await page.setViewportSize({ width: 390, height: 844 });
  await assertNoOverflow(page);
  await page.screenshot({ path: path.join(screenshots, 'input-mobile.png'), fullPage: true });
  await page.setViewportSize({ width: 1440, height: 1080 });

  await page.locator('#analyzeButton').click();
  assert.match(await page.locator('#newError').innerText(), /使い方を選んで/);
  await chooseProvider(page, 'gemini');
  await page.getByRole('tab', { name: '保存場所を指定' }).click();
  await page.locator('#inputPath').fill(path.join(temporary, 'does-not-exist.mp4'));
  await page.locator('#minSeconds').fill('61');
  await page.locator('#analyzeButton').click();
  assert.match(await page.locator('#newError').innerText(), /最短の長さ/);
  await page.locator('#minSeconds').fill('8');
  await page.locator('#analyzeButton').click();
  assert.match(await page.locator('#newError').innerText(), /Geminiのキー/);
  await page.locator('#apiKey').fill('ui-test-placeholder-not-a-real-key');
  await page.locator('#connectButton').click();
  await page.locator('#connectionMessage.success').waitFor();
  assert.equal(await page.locator('#apiKey').inputValue(), '');
  assert.equal(await page.evaluate(() => localStorage.length + sessionStorage.length), 0);
  assert.equal(await page.locator('#connectionPillText').innerText(), 'Gemini キー設定済み');
  assert.match(await page.locator('#connectionMessage').innerText(), /動画の送信・分析は、開始後に確認/);
  assert.equal(await page.locator('#model').inputValue(), 'gemini-ui-test');
  assert.equal(await page.locator('#modelDetails').getAttribute('open'), null);
  await page.locator('#analyzeButton').click();
  await page.locator('#analyzeButton:not([disabled])').waitFor();
  assert.match(await page.locator('#newError').innerText(), /存在|見つか|動画|ファイル/);
  assert.equal((await (await page.request.get(`${origin}/api/jobs`)).json()).jobs.length, 0);

  await page.getByRole('tab', { name: 'ファイルを選ぶ' }).click();
  await page.locator('#analyzeButton').click();
  assert.match(await page.locator('#newError').innerText(), /元の動画ファイルを選んで/);
  await page.locator('.mode-option').filter({ hasText: '話を重視' }).click();
  assert.match(await page.locator('#modeHint').innerText(), /話している内容/);
  await chooseProvider(page, 'chatgpt');
  assert.equal(await page.locator('input[name=mode]:checked').inputValue(), 'speech');
  assert.equal(await page.locator('#modeIncompatible').isVisible(), true);
  await page.locator('#analyzeButton').click();
  assert.match(await page.locator('#newError').innerText(), /会話・音を分析できません/);
  await page.locator('#useVisualMode').click();
  assert.equal(await page.locator('input[name=mode]:checked').inputValue(), 'visual');
  await chooseProvider(page, 'manual');
  assert.equal(await page.locator('#manualRange').isVisible(), true);
  assert.equal(await page.locator('#modelSettings').isVisible(), false);
  await page.locator('#manualEnd').fill('0:00');
  await page.locator('#analyzeButton').click();
  assert.match(await page.locator('#newError').innerText(), /終了は開始より後/);
  await page.locator('#manualEnd').fill('0:10');
  await page.locator('#layout').selectOption('center');
  assert.match(await page.locator('#layoutHint').innerText(), /端にある/);
  await page.getByRole('tab', { name: 'YouTubeのURL' }).click();
  await page.getByRole('tab', { name: 'YouTubeのURL' }).press('ArrowLeft');
  assert.equal(await page.getByRole('tab', { name: '保存場所を指定' }).getAttribute('aria-selected'), 'true');
  await page.setViewportSize({ width: 390, height: 844 });
  await assertNoOverflow(page);
  await page.screenshot({ path: path.join(screenshots, 'manual-mobile.png'), fullPage: true });
  await page.request.delete(`${origin}/api/connection`);
  assert.deepEqual(errors, []);
  await context.close();
}

async function onboardingChecks(origin) {
  const context = await browser.newContext({ viewport: { width: 1440, height: 1080 } });
  const accounts = [{ id: 'account-a', name: 'テスト用アカウントA', email: 'a@example.test' }, { id: 'account-b', name: 'テスト用アカウントB', email: 'b@example.test' }];
  let auth = { configured: false, pending: false, storage: 'memory', accounts };
  let previousConfigured = false;
  const loginBodies = [];
  let configured = false, modelFailure = true, createCount = 0;
  let createdPayload;
  const actions = [];
  const job = fixtureJob();
  await context.route('https://auth.openai.com/**', route => route.fulfill({ status: 200, contentType: 'text/html', body: '<p>UIテスト用のログイン画面です。実際のログインは行いません。</p>' }));
  await context.route('**/api/**', async route => {
    const request = route.request(), url = new URL(request.url()), pathname = url.pathname;
    const json = (body, status = 200) => route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(body) });
    if (pathname === '/api/system') return json({ ffmpeg: true, ffprobe: true, providers: { gemini: { configured }, chatgpt: auth, manual: { available: true } }, can_shutdown: false });
    if (pathname === '/api/jobs' && request.method() === 'GET') return json({ jobs: createCount ? [job] : [] });
    if (pathname === '/api/connection') { configured = request.method() !== 'DELETE'; return json({ configured }); }
    if (pathname === '/api/models') {
      if (url.searchParams.get('provider') === 'gemini' && modelFailure) return json({ detail: 'テスト：モデルを取得できませんでした。キーと接続を確認してください。' }, 502);
      return json({ models: [{ id: 'test-other', name: '比較用モデル' }, { id: 'test-recommended', name: 'おすすめモデル' }], recommended_model: 'test-recommended' });
    }
    if (pathname === '/api/chatgpt/status') return json(auth);
    if (pathname === '/api/chatgpt/login') {
      actions.push(request.method() === 'POST' ? 'login' : 'cancel');
      if (request.method() === 'DELETE') { auth = { configured: previousConfigured, pending: false, storage: 'memory', accounts }; return json(auth); }
      loginBodies.push(request.postDataJSON()); previousConfigured = auth.configured;
      auth = { configured: previousConfigured, pending: true, storage: 'memory', accounts, expires_at: new Date(Date.now() + 600000).toISOString() };
      return json({ authorization_url: 'https://auth.openai.com/oauth/authorize?ui_test=true', status: 'pending' });
    }
    if (pathname === '/api/chatgpt/connection' && request.method() === 'DELETE') { actions.push('logout'); auth = { configured: false, pending: false, storage: 'memory', accounts }; return json(auth); }
    if (pathname === '/api/jobs' && request.method() === 'POST') { createCount++; createdPayload = request.postDataJSON(); await wait(300); return json(job); }
    if (pathname === '/api/jobs/ui-fixture') return json(job);
    if (pathname.endsWith('/source')) return route.fulfill({ status: 404 });
    return json({ detail: `Unexpected UI test request: ${pathname}` }, 400);
  });
  const page = await context.newPage(), errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(origin, { waitUntil: 'networkidle' });
  await chooseProvider(page, 'gemini');
  await page.locator('#apiKey').fill('ui-test-placeholder-not-a-real-key');
  await page.locator('#connectButton').click();
  await page.locator('#connectionMessage.error').waitFor();
  assert.match(await page.locator('#connectionMessage').innerText(), /モデルを取得できません/);
  assert.equal(await page.locator('#model').inputValue(), '');
  await page.locator('#modelDetails > summary').click();
  modelFailure = false;
  await page.locator('#loadModels').click();
  await page.locator('#connectionMessage.success').waitFor();
  assert.equal(await page.locator('#model').inputValue(), 'test-recommended');
  assert.equal(await page.evaluate(() => localStorage.length + sessionStorage.length), 0);

  await chooseProvider(page, 'chatgpt');
  await page.locator('#chatgptAccount').selectOption('account-b');
  async function beginLogin(button = '#chatgptLogin') {
    const popup = page.waitForEvent('popup');
    await page.locator(button).click();
    const loginPage = await popup;
    await page.locator('#chatgptCancel').waitFor();
    await loginPage.close();
  }
  await beginLogin();
  assert.equal(await page.locator('#chatgptLogin').isDisabled(), true);
  assert.equal(loginBodies[0].account_id, 'account-b');
  await page.screenshot({ path: path.join(screenshots, 'login-waiting-desktop-TEST.png'), fullPage: true });
  await page.locator('#chatgptCancel').click();
  await page.waitForFunction(() => document.getElementById('chatgptStatusText').textContent.includes('キャンセル'));
  await beginLogin();
  auth = { configured: false, pending: false, storage: 'memory', accounts, error: 'ログインが拒否されました。もう一度お試しください。' };
  await page.waitForFunction(() => document.getElementById('chatgptStatusText').textContent.includes('拒否'));
  await beginLogin();
  auth = { configured: false, pending: false, storage: 'memory', accounts, error_code: 'login_expired', message: 'ログインの期限が切れました。もう一度ログインしてください。' };
  await page.waitForFunction(() => document.getElementById('chatgptStatusText').textContent.includes('期限'));
  await page.setViewportSize({ width: 390, height: 844 });
  await assertNoOverflow(page);
  await page.screenshot({ path: path.join(screenshots, 'login-expired-mobile-TEST.png'), fullPage: true });
  await beginLogin();
  auth = { configured: true, pending: false, storage: 'memory', accounts, account: accounts[1] };
  await page.waitForFunction(() => document.getElementById('connectionPillText').textContent === 'ChatGPT 接続済み');
  await page.locator('#connectionMessage.success').waitFor();
  assert.equal(await page.locator('#model').inputValue(), 'test-recommended');
  assert.match(await page.locator('#chatgptStorage').innerText(), /起動中だけ/);
  await beginLogin('#chatgptNewAccount');
  assert.equal(loginBodies.at(-1).new_account, true);
  assert.equal(await page.locator('#connectionPillText').innerText(), 'ログイン待ち');
  await page.locator('#chatgptCancel').click();
  await page.waitForFunction(() => document.getElementById('connectionPillText').textContent === 'ChatGPT 接続済み');
  await page.locator('#connectionMessage.success').waitFor();
  await page.getByRole('tab', { name: '保存場所を指定' }).click();
  await page.locator('#inputPath').fill('/ui-test/silent.mp4');
  await page.locator('#newForm').evaluate(form => { form.requestSubmit(); form.requestSubmit(); });
  await page.locator('[data-candidate-id=first]').waitFor();
  assert.equal(createCount, 1);
  assert.equal(createdPayload.settings.provider, 'chatgpt');
  assert.equal(createdPayload.settings.mode, 'visual');
  assert.equal(createdPayload.settings.model, 'test-recommended');
  await page.locator('#newJobButton').click();
  await page.locator('#chatgptLogout').click();
  await page.waitForFunction(() => document.getElementById('chatgptStatusText').textContent.includes('ログアウトしました'));
  assert.ok(actions.includes('cancel') && actions.includes('logout'));
  assert.deepEqual(errors, []);
  await context.close();
}

async function mediaSetupChecks(origin) {
  const context = await browser.newContext({ viewport: { width: 390, height: 844 } });
  let mediaSetup = { status: 'missing', progress: 0, message: 'テスト：動画処理の準備が必要です。' };
  let setupRequests = 0, shutdownRequests = 0;
  await context.route('**/api/**', route => {
    const pathname = new URL(route.request().url()).pathname;
    const json = body => route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(body) });
    if (pathname === '/api/system') return json({ ffmpeg: mediaSetup.status === 'ready', ffprobe: mediaSetup.status === 'ready', media_setup: mediaSetup, can_shutdown: true, providers: { gemini: { configured: false }, chatgpt: { configured: false, pending: false }, manual: { available: true } } });
    if (pathname === '/api/jobs') return json({ jobs: [{ id: 'active-ui-test', name: 'UI検証中の作業', status: 'analyzing' }] });
    if (pathname === '/api/setup/media') { setupRequests++; mediaSetup = { status: 'installing', progress: 0.2, message: 'テスト：ダウンロードしています。' }; return json(mediaSetup); }
    if (pathname === '/api/shutdown') { shutdownRequests++; return json({ status: 'shutting_down' }); }
    return json({});
  });
  const page = await context.newPage(), errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(origin, { waitUntil: 'networkidle' });
  await page.locator('#setupNotice').waitFor();
  await chooseProvider(page, 'manual');
  assert.equal(await page.locator('#chooseFile').isDisabled(), true);
  assert.equal(await page.locator('#analyzeButton').isDisabled(), true);
  await page.locator('#prepareMedia').evaluate(button => { button.click(); button.click(); });
  await page.locator('#mediaProgress').waitFor();
  assert.equal(setupRequests, 1);
  mediaSetup = { status: 'failed', progress: 0, error: 'テスト：通信に失敗しました。接続を確認してやり直してください。' };
  await page.waitForFunction(() => document.getElementById('prepareMedia').textContent === '準備をやり直す');
  assert.equal(await page.locator('#chooseFile').isDisabled(), true);
  await assertNoOverflow(page);
  await page.screenshot({ path: path.join(screenshots, 'media-setup-error-mobile-TEST.png'), fullPage: true });
  await page.locator('#prepareMedia').click();
  mediaSetup = { status: 'ready', progress: 1, message: '準備ができました。' };
  await page.locator('#chooseFile:not([disabled])').waitFor();
  assert.equal(await page.locator('#setupNotice').isVisible(), false);
  page.once('dialog', dialog => dialog.dismiss());
  await page.locator('#shutdownButton').click();
  assert.equal(shutdownRequests, 0);
  page.once('dialog', dialog => dialog.accept());
  await page.locator('#shutdownButton').click();
  await page.waitForFunction(() => document.getElementById('globalNoticeText').textContent.includes('アプリを終了しました'));
  assert.equal(shutdownRequests, 1);
  assert.deepEqual(errors, []);
  await context.close();
}

async function manualChecks(origin) {
  const filename = path.join(temporary, '手動で試す動画.mp4');
  execFileSync('ffmpeg', ['-hide_banner', '-loglevel', 'error', '-f', 'lavfi', '-i', 'testsrc2=duration=12:size=320x180:rate=24', '-c:v', 'libx264', '-preset', 'ultrafast', '-threads', '2', '-pix_fmt', 'yuv420p', filename]);
  const context = await browser.newContext({ viewport: { width: 390, height: 844 } });
  const page = await context.newPage(), errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(origin, { waitUntil: 'networkidle' });
  await chooseProvider(page, 'manual');
  await page.locator('#fileInput').setInputFiles(filename);
  await page.locator('#manualEnd').fill('0:08');
  await page.locator('#analyzeButton').click();
  const candidate = page.locator('[data-candidate-id]').first();
  await candidate.waitFor({ timeout: 30000 });
  await candidate.locator('[data-action=select]').check();
  await page.locator('#renderButton:not([disabled])').waitFor();
  await page.locator('#renderButton').click();
  await page.locator('.export-result').waitFor({ timeout: 60000 });
  const jobId = decodeURIComponent(new URL(page.url()).hash.replace('#job/', ''));
  const job = await (await page.request.get(`${origin}/api/jobs/${encodeURIComponent(jobId)}`)).json();
  assert.equal(job.settings.provider, 'manual');
  assert.equal(job.settings.review_export, false);
  assert.equal(job.report.model_calls, 0);
  assert.equal(job.status, 'completed');
  assert.equal(Object.values(job.exports).length, 1);
  const qc = Object.values(job.exports)[0].qc;
  assert.equal(qc.ok, true);
  assert.equal(qc.width, 1080);
  assert.equal(qc.height, 1920);
  assert.ok(Math.abs(qc.duration - 8) < 0.1);
  assert.equal(qc.has_audio, false);
  assert.equal(await page.locator('.story-grid').count(), 0);
  assert.match(await page.locator('#summaryContent').innerText(), /AIへの送信なし/);
  await assertNoOverflow(page);
  await page.screenshot({ path: path.join(screenshots, 'manual-export-mobile.png'), fullPage: true });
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
  await context.grantPermissions(['clipboard-read', 'clipboard-write'], { origin });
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
      job.status = 'ready'; job.stage = '保存済み結果から再開しました'; job.error = null; job.error_details = null;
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

  job.status = 'failed'; job.stage = '全体確認 2/10（2:40〜5:40）'; job.settings.max_model_calls = 4;
  job.error = 'テスト：Geminiがアプリからの送信内容を受け付けませんでした（HTTP 400）。アプリを最新版に更新してください。再発する場合は、エラーの詳細をコピーしてお知らせください。';
  job.error_details = { app_version: 'UI FAILURE TEST', provider: 'gemini', operation: 'generate', operation_label: 'AIによる内容の確認', code: 'GEMINI_REQUEST_INVALID', http_status: 400, exception_type: 'ClientError', model: 'gemini-2.5-flash', sdk_version: '3.7.0', stage: job.stage, provider_status: 'INVALID_ARGUMENT', raw_response: 'must-not-be-copied' };
  await page.reload({ waitUntil: 'networkidle' });
  await page.locator('#resumeBudget').waitFor();
  assert.match(await page.locator('#jobStage').innerText(), /停止した工程：全体確認 2\/10/);
  assert.equal(await page.locator('#resumeJob svg').getAttribute('aria-hidden'), 'true');
  assert.equal(await page.locator('#jobErrorDetails').getAttribute('open'), null);
  await page.locator('#jobErrorDetails > summary').click();
  await page.locator('#copyErrorDetails').click();
  await page.getByText('コピーしました。', { exact: true }).waitFor();
  const copied = await page.evaluate(() => navigator.clipboard.readText());
  assert.match(copied, /GEMINI_REQUEST_INVALID/);
  assert.match(copied, /HTTP状態: 400/);
  assert.match(copied, /エラー発生時のアプリ版: UI FAILURE TEST/);
  assert.match(copied, /停止した工程: 全体確認 2\/10/);
  assert.ok(!copied.includes('must-not-be-copied') && !copied.includes(job.name));
  await wait(2300); // Polling must preserve the expanded diagnostic and copy feedback.
  assert.notEqual(await page.locator('#jobErrorDetails').getAttribute('open'), null);
  assert.equal(await page.locator('#copyErrorStatus').innerText(), 'コピーしました。');
  await assertNoOverflow(page);
  await page.screenshot({ path: path.join(screenshots, 'gemini-error-mobile-TEST.png'), fullPage: true });
  await page.setViewportSize({ width: 1440, height: 1080 });
  await assertNoOverflow(page);
  await page.screenshot({ path: path.join(screenshots, 'gemini-error-desktop-TEST.png'), fullPage: true });
  await page.evaluate(() => { navigator.clipboard.writeText = async () => { throw new Error('clipboard denied in test'); }; });
  await page.locator('#copyErrorDetails').click();
  await page.getByText('コピーできませんでした。上の情報を選択してコピーしてください。', { exact: true }).waitFor();
  assert.equal(await page.locator('#copyErrorDetails').isEnabled(), true);
  assert.equal(await page.locator('#resumeBudget').inputValue(), '4');
  await page.locator('#resumeBudget').fill('10');
  await page.locator('#resumeJob').click();
  await page.waitForFunction(() => document.getElementById('jobBadge').textContent === '候補の確認待ち');
  assert.equal(await page.locator('#jobErrorDetails').isVisible(), false);
  assert.equal(await page.locator('#jobErrorDiagnostic').textContent(), '');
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

async function geminiRecoveryChecks(origin) {
  const context = await browser.newContext({ viewport: { width: 1440, height: 1080 } });
  await context.grantPermissions(['clipboard-read', 'clipboard-write'], { origin });
  const job = fixtureJob();
  Object.assign(job, { status: 'failed', stage: '全編を確認しています 1/10区間', progress: .05, report: null, resume_action: 'analyze', error: '選択したGeminiモデル、または送信済み動画が見つかりません。再開しても同じ場合は、接続設定で利用できるモデルを選び、新しい作業として動画を読み込んでください。', error_details: { provider: 'gemini', operation: 'generate', code: 'GEMINI_MODEL_NOT_FOUND', http_status: 404, model: 'gemini-2.5-flash' } });
  Object.assign(job.settings, { provider: 'gemini', model: 'gemini-2.5-flash' });
  const models = [{ id: 'gemini-3.8-flash', name: 'Gemini 3.8 Flash' }, { id: 'gemini-3.6-flash', name: 'Gemini 3.6 Flash' }];
  const idle = model => ({ status: 'idle', model, active: false, model_calls: 0, scope: 'sample_video', full_job_verified: false });
  let check = idle(''), configured = true;
  const requests = [];
  await context.route('**/api/**', async route => {
    const request = route.request(), url = new URL(request.url()), pathname = url.pathname;
    const json = (body, status = 200) => route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(body) });
    if (pathname === '/api/system') return json({ name: 'OpenReel JP', version: 'UI TEST', ffmpeg: true, ffprobe: true, providers: { gemini: { configured, check_active: check.active }, chatgpt: { configured: false }, manual: { available: true } } });
    if (pathname === '/api/jobs' && request.method() === 'GET') return json({ jobs: [job] });
    if (pathname === '/api/jobs/ui-fixture') return json(job);
    if (pathname === '/api/models') return json({ models, recommended_model: 'gemini-3.8-flash', verified: false });
    if (pathname === '/api/connection') { configured = request.method() !== 'DELETE'; check = idle(''); return json({ configured, verified: false }); }
    if (pathname === '/api/connection/check') {
      if (request.method() === 'POST') {
        const body = request.postDataJSON(); requests.push({ action: 'check', body });
        check = { ...idle(body.model), status: 'running', active: true, active_model: body.model, stage: '2秒のテスト動画を送信しています。' };
        await wait(200);
        return json(check);
      }
      if (request.method() === 'DELETE') { requests.push({ action: 'stop-check' }); check = { ...check, status: 'cancelled', active: false, active_model: null }; return json(check); }
      const model = url.searchParams.get('model');
      return json(model === check.model ? check : { ...idle(model), active: check.active, active_model: check.active ? check.model : null });
    }
    if (pathname.endsWith('/resume')) {
      const body = request.postDataJSON(); requests.push({ action: 'resume', body });
      if (body.model) job.settings.model = body.model;
      job.settings.max_model_calls = body.max_model_calls;
      Object.assign(job, { status: 'analyzing', stage: '選んだモデルで確認しています', error: null, error_details: null });
      return json(job);
    }
    if (pathname.endsWith('/source')) return route.fulfill({ status: 404, body: '' });
    return json({ detail: `Unexpected recovery request: ${pathname}` }, 400);
  });
  const page = await context.newPage(), errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(`${origin}/#new`, { waitUntil: 'networkidle' });
  await chooseProvider(page, 'gemini');
  await page.waitForFunction(() => document.getElementById('model').value === 'gemini-3.8-flash');
  assert.equal(requests.filter(request => request.action === 'check').length, 0, 'Model discovery must never start paid inference');
  assert.match(await page.locator('#geminiCheckPanel').innerText(), /2秒.*最大1回/s);
  await page.locator('#modelDetails > summary').click();
  await page.locator('#model').selectOption('gemini-3.6-flash');
  await page.locator('#geminiCheckStart').evaluate(button => { button.click(); button.click(); });
  await page.locator('#geminiCheckCancel').waitFor({ state: 'visible' });
  assert.equal(await page.locator('#geminiCheckStart').isDisabled(), true);
  assert.equal(await page.locator('#analyzeButton').isDisabled(), true);
  assert.equal(requests.filter(request => request.action === 'check').length, 1);
  assert.equal(requests[0].body.model, 'gemini-3.6-flash');
  await page.locator('#geminiCheckCancel').click();
  await page.waitForFunction(() => document.getElementById('geminiCheckStatus').textContent.includes('中断しました'));
  await page.locator('#geminiCheckStart').click();
  await page.locator('#geminiCheckCancel').waitFor({ state: 'visible' });
  check = { ...check, status: 'passed', active: false, active_model: null, model_calls: 1, checked_at: new Date().toISOString() };
  await page.waitForFunction(() => document.getElementById('geminiCheckStatus').textContent.includes('元動画全体の解析・書き出しは、まだ確認していません'));
  await page.locator('#geminiCheckDetails > summary').click();
  await page.locator('#geminiCheckCopy').click();
  const record = await page.evaluate(() => navigator.clipboard.readText());
  assert.match(record, /gemini-3\.6-flash/); assert.match(record, /元動画全体の解析・書き出し: 未確認/);
  assert.ok(record.split('\n').length >= 6);
  await page.locator('#model').selectOption('gemini-3.8-flash');
  assert.match(await page.locator('#geminiCheckStatus').innerText(), /未確認/);
  assert.equal(await page.locator('#geminiCheckDetails').isVisible(), false);
  await page.locator('#geminiCheckStart').click();
  await page.locator('#geminiCheckCancel').waitFor({ state: 'visible' });
  check = { ...check, status: 'failed', active: false, active_model: null, model_calls: 1, error: 'テスト：このモデルの接続を確認できませんでした。', error_details: { code: 'GEMINI_MODEL_NOT_FOUND', http_status: 404, api_version: 'v1', model_check: 'missing', file_check: 'not_checked', raw_response: 'private-must-not-be-copied' } };
  await page.waitForFunction(() => document.getElementById('geminiCheckStatus').textContent.includes('このモデルの接続を確認できませんでした'));
  await page.locator('#geminiCheckDetails > summary').click();
  await page.locator('#geminiCheckCopy').click();
  const failureRecord = await page.evaluate(() => navigator.clipboard.readText());
  assert.match(failureRecord, /HTTP状態: 404/); assert.match(failureRecord, /モデルの確認: missing/);
  assert.ok(!failureRecord.includes('private-must-not-be-copied'));
  await page.screenshot({ path: path.join(screenshots, 'connection-check-failed-desktop-TEST.png'), fullPage: true });
  await page.locator('#apiKey').fill('UI-only-replacement-key-never-sent-to-AI');
  await page.locator('#connectButton').click();
  await page.waitForFunction(() => document.getElementById('model').value === 'gemini-3.8-flash' && !document.getElementById('connectButton').disabled);
  assert.equal(await page.locator('#geminiCheckDetails').isVisible(), false);
  assert.match(await page.locator('#geminiCheckStatus').innerText(), /未確認/);
  const checkCount = requests.filter(request => request.action === 'check').length;
  await page.locator('[data-job-id="ui-fixture"]').click();
  await page.locator('#resumeModel').waitFor();
  assert.equal(await page.locator('#resumeOptions').evaluate(element => element.open), true);
  assert.equal(await page.locator('#jobErrorDetails').evaluate(element => element.open), false);
  assert.match(await page.locator('#jobNotices').innerText(), /選択したGeminiモデル、または送信済み動画が見つかりません/);
  assert.match(await page.locator('#jobNotices').innerText(), /この作業を再開できます/);
  assert.ok(!(await page.locator('#jobNotices').innerText()).includes('新しい作業として'));
  assert.ok(job.error.includes('新しい作業として'), 'Stored/API error must remain unchanged');
  await page.locator('#jobErrorDetails > summary').click();
  await page.locator('#copyErrorDetails').click();
  assert.match(await page.evaluate(() => navigator.clipboard.readText()), /エラー発生時のアプリ版: 記録なし/);
  assert.match(await page.evaluate(() => navigator.clipboard.readText()), /HTTP状態: 404/);
  await page.locator('#jobErrorDetails > summary').click();
  await page.locator('#resumeOptions > summary').click();
  await wait(2300);
  assert.equal(await page.locator('#resumeOptions').evaluate(element => element.open), false, 'Polling must preserve user collapse');
  await page.locator('#resumeOptions > summary').click();
  assert.equal(await page.locator('#resumeModel').inputValue(), 'gemini-2.5-flash');
  await page.locator('#loadResumeModels').click();
  await page.waitForFunction(() => document.getElementById('resumeModelMessage').textContent.includes('利用一覧に表示されません'));
  assert.equal(await page.locator('#resumeModel').inputValue(), 'gemini-2.5-flash', 'Discovery must preserve the job model');
  assert.equal(await page.locator('#resumeJob').isEnabled(), true, 'Omission from the catalog is not proof a cached job cannot resume');
  await page.locator('#resumeModel').selectOption('gemini-3.8-flash');
  assert.match(await page.locator('#resumeModelHint').innerText(), /内容を確認し直します/);
  assert.match(await page.locator('#resumeModelHint').innerText(), /API料金/);
  await wait(2300);
  assert.equal(await page.locator('#resumeModel').inputValue(), 'gemini-3.8-flash');
  job.report = fixtureJob().report;
  await page.locator('#renderButton').waitFor({ state: 'visible' });
  assert.equal(await page.locator('#renderButton').isEnabled(), true);
  const disabledWhilePreparing = await page.locator('#resumeCheckStart').evaluate(button => {
    button.click();
    return document.getElementById('renderButton').disabled;
  });
  assert.equal(disabledWhilePreparing, true, 'Gemini review exports must be disabled while the check request starts');
  await page.locator('#resumeCheckCancel').waitFor({ state: 'visible' });
  assert.equal(requests.filter(request => request.action === 'check').length, checkCount + 1);
  assert.equal(requests.filter(request => request.action === 'check').at(-1).body.model, 'gemini-3.8-flash');
  assert.equal(await page.locator('#resumeJob').isDisabled(), true);
  assert.equal(await page.locator('#renderButton').isDisabled(), true);
  job.settings.review_export = false;
  await page.waitForFunction(() => !document.getElementById('renderButton').disabled);
  assert.equal(check.active, true, 'Exports without AI review remain available during a check');
  job.settings.provider = 'manual';
  await page.waitForFunction(() => document.getElementById('summaryHeading').textContent === '切り抜きの指定');
  assert.equal(await page.locator('#renderButton').isEnabled(), true, 'Manual exports remain available during a check');
  job.settings.provider = 'gemini'; job.settings.review_export = true;
  await page.waitForFunction(() => document.getElementById('summaryHeading').textContent === '動画の主題' && document.getElementById('renderButton').disabled);
  check = { ...check, status: 'passed', active: false, active_model: null, model_calls: 1, checked_at: new Date().toISOString() };
  await page.waitForFunction(() => document.getElementById('resumeCheckStatus').textContent.includes('2秒のテスト動画の送信と回答を確認しました'));
  assert.equal(await page.locator('#renderButton').isEnabled(), true, 'Gemini review exports become available after the check finishes');
  job.report = null;
  await page.locator('#renderTray').waitFor({ state: 'hidden' });
  await page.locator('#resumeCheckDetails > summary').click();
  await page.locator('#resumeCheckCopy').click();
  assert.match(await page.evaluate(() => navigator.clipboard.readText()), /元動画全体の解析・書き出し: 未確認/);
  await assertNoOverflow(page);
  await page.screenshot({ path: path.join(screenshots, 'model-recovery-desktop-TEST.png'), fullPage: true });
  await page.setViewportSize({ width: 390, height: 844 });
  await assertNoOverflow(page);
  await page.screenshot({ path: path.join(screenshots, 'model-recovery-mobile-TEST.png'), fullPage: true });
  await page.locator('#resumeBudget').fill('120');
  await page.locator('#resumeJob').click();
  await page.waitForFunction(() => document.getElementById('jobBadge').textContent === '分析中');
  assert.deepEqual(requests.find(request => request.action === 'resume').body, { max_model_calls: 120, model: 'gemini-3.8-flash' });
  assert.equal(job.id, 'ui-fixture');
  assert.equal(await page.locator('#resumeOptions').isVisible(), false);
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
  await onboardingChecks(origin);
  await mediaSetupChecks(origin);
  await manualChecks(origin);
  await candidateChecks(origin);
  await geminiRecoveryChecks(origin);
  console.log(JSON.stringify({ ok: true, real_api_key_used: false, actual_input_ui: 'passed', official_login_states_stub: 'passed', media_setup_states_stub: 'passed', real_manual_export: 'passed', isolated_stub_candidate_ui: 'passed', gemini_recovery_and_sample_check_stub: 'passed', desktop_width: 1440, mobile_width: 390, screenshots }));
  await cleanup();
})().catch(async error => {
  console.error(error);
  await cleanup();
  process.exitCode = 1;
});
