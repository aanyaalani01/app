/**
 * server.js
 * Real backend: accepts video upload, spawns pipeline.py to actually
 * transcribe/score/detect-highlights/extract clips, tracks progress,
 * and serves the resulting clip files. API keys live only in models.json
 * on this server and are never sent to the browser.
 */

import express from 'express';
import multer from 'multer';
import { spawn } from 'child_process';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { randomUUID } from 'crypto';
import { google } from 'googleapis';
import os from 'os';
import crypto from 'crypto';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

// Without these, ANY uncaught error anywhere (e.g. a stream error while
// serving a transcoded clip) crashes the entire Node process, instantly
// dropping every open connection - which shows up in the browser as a
// generic "Failed to fetch" with no useful error message. Log and survive
// instead of dying.
process.on('uncaughtException', (err) => {
  console.error('UNCAUGHT EXCEPTION (server stayed alive):', err);
});
process.on('unhandledRejection', (reason) => {
  console.error('UNHANDLED REJECTION (server stayed alive):', reason);
});

const app = express();
app.use(express.json({ limit: '10mb' }));

// ───────── Accounts & sessions ─────────
// Private data files must never be served by express.static.
const PRIVATE_FILES = new Set(['accounts.json','models.json','settings.json','history.json','downloads.json','publications.json','server.js','pipeline.py','package.json','package-lock.json']);
app.use((req, res, next) => {
  const p = decodeURIComponent(req.path).replace(/^\/+/, '');
  if (PRIVATE_FILES.has(p) || p.startsWith('node_modules') || p.startsWith('uploads') || p.startsWith('outputs')) return res.status(404).end();
  next();
});
const ACCOUNTS_JSON = path.join(__dirname, 'accounts.json');
function loadAccounts() { try { const j = JSON.parse(fs.readFileSync(ACCOUNTS_JSON, 'utf8')); return { users: j.users || [], sessions: j.sessions || {} }; } catch (e) { return { users: [], sessions: {} }; } }
function saveAccounts(a) { fs.writeFileSync(ACCOUNTS_JSON, JSON.stringify(a, null, 2)); }
function hashPw(pw, salt) { return crypto.scryptSync(String(pw), salt, 64).toString('hex'); }
function pwOk(user, pw) { try { return crypto.timingSafeEqual(Buffer.from(hashPw(pw, user.salt), 'hex'), Buffer.from(user.hash, 'hex')); } catch (e) { return false; } }
const EMAIL_RE = /^[^@\s]+@[^@\s]+\.[^@\s]{2,}$/;
const normEmail = e => String(e || '').trim().toLowerCase();
function readCookie(req, name) { const m = (req.headers.cookie || '').split(/;\s*/).map(c => c.split('=')).find(c => c[0] === name); return m ? decodeURIComponent(m.slice(1).join('=')) : null; }
function sessionUser(req) {
  const tok = readCookie(req, 'vc_session'); if (!tok) return null;
  const a = loadAccounts(), s = a.sessions[tok]; if (!s || s.exp < Date.now()) return null;
  const u = a.users.find(x => x.id === s.uid); return u ? { a, u, tok } : null;
}
function startSession(res, a, user) {
  const tok = crypto.randomBytes(32).toString('hex'), now = Date.now();
  Object.keys(a.sessions).forEach(k => { if (a.sessions[k].exp < now) delete a.sessions[k]; });
  a.sessions[tok] = { uid: user.id, exp: now + 30 * 86400000 };
  saveAccounts(a);
  res.setHeader('Set-Cookie', `vc_session=${tok}; Path=/; HttpOnly; SameSite=Lax; Max-Age=${30 * 86400}`);
}
const pubUser = u => ({ id: u.id, email: u.email, created: u.created, name: u.name || '' });
let _failDelay = 0;
const slow = () => new Promise(r => setTimeout(r, 400));
app.post('/api/auth/signup', async (req, res) => {
  const email = normEmail(req.body.email), pw = String(req.body.password || ''), name = String(req.body.name || '').trim().slice(0, 80);
  if (!EMAIL_RE.test(email)) return res.status(400).json({ error: 'Enter a valid email address.' });
  if (pw.length < 6) return res.status(400).json({ error: 'Password must be at least 6 characters.' });
  const a = loadAccounts();
  if (a.users.some(u => u.email === email)) return res.status(409).json({ error: 'An account with this email already exists. Please log in.' });
  const salt = crypto.randomBytes(16).toString('hex');
  const user = { id: 'VC-' + crypto.randomBytes(6).toString('hex').toUpperCase(), email, name, salt, hash: hashPw(pw, salt), created: Date.now() };
  a.users.push(user); startSession(res, a, user); res.json({ user: pubUser(user) });
});
app.post('/api/auth/login', async (req, res) => {
  const email = normEmail(req.body.email), a = loadAccounts(), user = a.users.find(u => u.email === email);
  if (!user || !pwOk(user, req.body.password)) { await slow(); return res.status(401).json({ error: 'Incorrect email or password.' }); }
  startSession(res, a, user); res.json({ user: pubUser(user) });
});
app.post('/api/auth/logout', (req, res) => {
  const s = sessionUser(req); if (s) { delete s.a.sessions[s.tok]; saveAccounts(s.a); }
  res.setHeader('Set-Cookie', 'vc_session=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0'); res.json({ ok: true });
});
app.get('/api/auth/me', (req, res) => { const s = sessionUser(req); if (!s) return res.status(401).json({ error: 'Not signed in' }); res.json({ user: pubUser(s.u), hasAccounts: true }); });
app.get('/api/auth/status', (req, res) => res.json({ hasAccounts: loadAccounts().users.length > 0 }));
app.post('/api/auth/email', async (req, res) => {
  const s = sessionUser(req); if (!s) return res.status(401).json({ error: 'Not signed in' });
  const email = normEmail(req.body.email);
  if (!EMAIL_RE.test(email)) return res.status(400).json({ error: 'Enter a valid email address.' });
  if (!pwOk(s.u, req.body.password)) { await slow(); return res.status(403).json({ error: 'Your current password is not correct.' }); }
  if (s.a.users.some(u => u.email === email && u.id !== s.u.id)) return res.status(409).json({ error: 'That email is already used by another account.' });
  s.u.email = email; saveAccounts(s.a); res.json({ user: pubUser(s.u) });
});
app.post('/api/auth/name', (req, res) => {
  const s = sessionUser(req); if (!s) return res.status(401).json({ error: 'Not signed in' });
  s.u.name = String(req.body.name || '').trim().slice(0, 80); saveAccounts(s.a); res.json({ user: pubUser(s.u) });
});
app.post('/api/auth/password', async (req, res) => {
  const s = sessionUser(req); if (!s) return res.status(401).json({ error: 'Not signed in' });
  const nw = String(req.body.next || '');
  if (!pwOk(s.u, req.body.current)) { await slow(); return res.status(403).json({ error: 'Your current password is not correct.' }); }
  if (nw.length < 6) return res.status(400).json({ error: 'New password must be at least 6 characters.' });
  s.u.salt = crypto.randomBytes(16).toString('hex'); s.u.hash = hashPw(nw, s.u.salt);
  Object.keys(s.a.sessions).forEach(k => { if (s.a.sessions[k].uid === s.u.id && k !== s.tok) delete s.a.sessions[k]; });
  saveAccounts(s.a); res.json({ ok: true });
});
app.post('/api/auth/delete', async (req, res) => {
  const s = sessionUser(req); if (!s) return res.status(401).json({ error: 'Not signed in' });
  if (!pwOk(s.u, req.body.password)) { await slow(); return res.status(403).json({ error: 'Your password is not correct.' }); }
  s.a.users = s.a.users.filter(u => u.id !== s.u.id);
  Object.keys(s.a.sessions).forEach(k => { if (s.a.sessions[k].uid === s.u.id) delete s.a.sessions[k]; });
  saveAccounts(s.a); res.setHeader('Set-Cookie', 'vc_session=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0'); res.json({ ok: true });
});
// Everything else under /api needs a signed-in session (OAuth callback is a browser navigation and carries the cookie too).
app.use('/api', (req, res, next) => (sessionUser(req) ? next() : res.status(401).json({ error: 'Not signed in' })));
app.use(express.static(__dirname));

const UPLOAD_DIR = path.join(__dirname, 'uploads');
const FETCHED_DIR = path.join(UPLOAD_DIR, 'fetched_online_videos');
const OUTPUT_DIR = path.join(__dirname, 'outputs');
const HISTORY_DIR = path.join(OUTPUT_DIR, 'history_data');   // where clips actually get extracted to
const DOWNLOADS_DIR = path.join(OUTPUT_DIR, 'downloads_data'); // real copies of anything the user has downloaded
const SETTINGS_JSON = path.join(__dirname, 'settings.json');
const PUBLICATIONS_JSON = path.join(__dirname, 'publications.json');
const HISTORY_JSON = path.join(__dirname, 'history.json');   // persisted index of history entries
const CONFIG_PATH = path.join(__dirname, 'models.json');
fs.mkdirSync(UPLOAD_DIR, { recursive: true });
fs.mkdirSync(FETCHED_DIR, { recursive: true });
fs.mkdirSync(OUTPUT_DIR, { recursive: true });
fs.mkdirSync(HISTORY_DIR, { recursive: true });
fs.mkdirSync(DOWNLOADS_DIR, { recursive: true });

function loadSettings() { try { return JSON.parse(fs.readFileSync(SETTINGS_JSON, 'utf-8')) || {}; } catch (e) { return {}; } }
function saveSettings(o) { fs.writeFileSync(SETTINGS_JSON, JSON.stringify(o, null, 2)); }
// where NEW downloads go (existing downloads keep the folder they were saved in)
function downloadsRoot() {
  const d = loadSettings().downloadDir;
  if (d && path.isAbsolute(d)) { try { fs.mkdirSync(d, { recursive: true }); return d; } catch (e) { /* fall back */ } }
  return DOWNLOADS_DIR;
}

const upload = multer({ dest: UPLOAD_DIR });

const jobs = {};

function loadHistory() {
  try {
    return JSON.parse(fs.readFileSync(HISTORY_JSON, 'utf-8'));
  } catch (e) {
    return [];
  }
}

function saveHistory(entries) {
  fs.writeFileSync(HISTORY_JSON, JSON.stringify(entries, null, 2));
}

const DOWNLOADS_JSON = path.join(__dirname, 'downloads.json');

function loadDownloads() {
  try {
    return JSON.parse(fs.readFileSync(DOWNLOADS_JSON, 'utf-8'));
  } catch (e) {
    return [];
  }
}

function saveDownloads(entries) {
  fs.writeFileSync(DOWNLOADS_JSON, JSON.stringify(entries, null, 2));
}

// Turns a string into something safe to use as a folder/file name on disk.
function sanitizeName(str, fallback) {
  const cleaned = (str || '')
    .toString()
    .trim()
    .replace(/[\\/:*?"<>|]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, 120);
  return cleaned || fallback;
}

// Strips the extension off an uploaded filename, e.g. "1.mp4" -> "1"
function baseNameNoExt(name) {
  const parsed = path.parse(name || '');
  return sanitizeName(parsed.name, 'video');
}

// Ensures a folder name is unique under the given base directory (avoids
// silently merging two different uploads that happen to share a name,
// e.g. two "1.mp4").
function uniqueDir(baseDir, baseName) {
  let candidate = path.join(baseDir, baseName);
  let n = 2;
  while (fs.existsSync(candidate)) {
    candidate = path.join(baseDir, `${baseName} (${n})`);
    n++;
  }
  return candidate;
}

function loadConfig() {
  return JSON.parse(fs.readFileSync(CONFIG_PATH, 'utf-8'));
}

app.get('/api/model-status', (req, res) => {
  try {
    const cfg = loadConfig();
    const active = cfg.models.find(m => m.display_name === cfg.active_model) || cfg.models[0];
    res.json({
      configured: !!(active && active.api_key && !active.api_key.startsWith('PASTE_')),
      display_name: active ? active.display_name : null
    });
  } catch (e) {
    res.status(500).json({ configured: false, error: e.message });
  }
});

app.get('/api/upload-preview/:filename', (req, res) => {
  const direct = path.join(UPLOAD_DIR, req.params.filename);
  const fetched = path.join(FETCHED_DIR, req.params.filename);
  const filePath = fs.existsSync(fetched) ? fetched : direct;
  if (!filePath.startsWith(UPLOAD_DIR) || !fs.existsSync(filePath)) {
    return res.status(404).end();
  }
  res.sendFile(filePath);
});

app.post('/api/upload', upload.single('video'), (req, res) => {
  if (!req.file) return res.status(400).json({ error: 'No file uploaded' });
  res.json({
    videoPath: req.file.path,
    originalName: req.file.originalname,
    size: req.file.size
  });
});

// Generic small-asset uploader for the Subtitles Editor's Logo/Intro/Outro
// fields - same pattern as /api/upload, just not tied to the "video"
// field name or any analyze-job bookkeeping. Returns a path the /api/analyze
// call can later pass straight through to pipeline.py as --logo_path /
// --intro_path / --outro_path.
app.post('/api/upload-asset', upload.single('file'), (req, res) => {
  if (!req.file) return res.status(400).json({ error: 'No file uploaded' });
  res.json({
    assetPath: req.file.path,
    originalName: req.file.originalname,
    size: req.file.size
  });
});

// Maps a UI quality label to a max-height number yt-dlp can filter on.
// "best" has no cap - grabs whatever the platform's top available stream is.
const QUALITY_HEIGHTS = {
  'best': null,
  '144p': 144, '240p': 240, '360p': 360, '480p': 480,
  '720p': 720, '1080p': 1080, '1440p': 1440,
  '2160p': 2160, '4k': 2160,
  '4320p': 4320, '8k': 4320
};

function buildFormatString(height) {
  if (!height) return 'bestvideo*+bestaudio/best';
  return `bestvideo[height<=${height}]+bestaudio/best[height<=${height}]`;
}

function runYtDlp(url, formatStr, destTemplate) {
  return new Promise((resolve, reject) => {
    const ytdlp = spawn('yt-dlp', [
      url,
      '-f', formatStr,
      '--no-playlist',
      '--max-filesize', '4G',
      '--merge-output-format', 'mp4',
      '-o', destTemplate
    ]);
    let stderrBuf = '';
    ytdlp.stderr.on('data', (d) => { stderrBuf += d.toString(); });
    ytdlp.on('error', (err) => reject(err));
    ytdlp.on('close', (code) => {
      if (code !== 0) return reject(new Error(stderrBuf.split('\n').filter(Boolean).pop() || 'yt-dlp failed'));
      resolve();
    });
  });
}

// Fetches a video from any URL yt-dlp supports (YouTube, Instagram, TikTok,
// Twitter/X, Facebook, Dailymotion, etc.) at the requested quality, saving
// it into uploads/fetched_online_videos - the one dedicated folder for
// this feature, kept separate from direct file uploads.
app.post('/api/fetch-url', async (req, res) => {
  const { url, quality } = req.body;
  if (!url || typeof url !== 'string' || !/^https?:\/\//i.test(url.trim())) {
    return res.status(400).json({ error: 'Please provide a valid http(s) video URL.' });
  }
  const requestedHeight = Object.prototype.hasOwnProperty.call(QUALITY_HEIGHTS, quality)
    ? QUALITY_HEIGHTS[quality]
    : null;

  const destId = randomUUID();
  const destTemplate = path.join(FETCHED_DIR, `${destId}.%(ext)s`);
  const cleanUrl = url.trim();

  const findOutputFile = () => {
    const files = fs.readdirSync(FETCHED_DIR).filter(f => f.startsWith(destId + '.'));
    return files.length ? files[0] : null;
  };

  try {
    try {
      await runYtDlp(cleanUrl, buildFormatString(requestedHeight), destTemplate);
    } catch (firstErr) {
      // 2K/4K/8K aren't available on every platform or for every video.
      // If the requested resolution isn't available, fall back to 1080p
      // rather than failing outright - but only for the higher tiers;
      // if 1080p itself (or lower) was requested and failed, don't retry.
      if (requestedHeight && requestedHeight > 1080) {
        await runYtDlp(cleanUrl, buildFormatString(1080), destTemplate);
      } else {
        throw firstErr;
      }
    }

    const filename = findOutputFile();
    if (!filename) {
      return res.status(500).json({ error: 'yt-dlp finished but no output file was found.' });
    }
    const finalPath = path.join(FETCHED_DIR, filename);
    const stat = fs.statSync(finalPath);
    res.json({
      videoPath: finalPath,
      originalName: filename,
      size: stat.size
    });
  } catch (err) {
    res.status(500).json({ error: 'Failed to fetch video from that URL. ' + err.message });
  }
});

app.post('/api/analyze', (req, res) => {
  const { videoPath, duration, numClips, aspect, captions, originalName, language, transcriptionBackend, whisperModel, chunkSeconds, translateTo, faceTracking, introTransition, introTransSpeed, outroTransition, outroTransSpeed, introSfx, introSfxVol, outroSfx, outroSfxVol, introInTransition, introInTransSpeed, introInSfx, introInSfxVol, outroOutTransition, outroOutTransSpeed, outroOutSfx, outroOutSfxVol, includePrompt, videoNiche, captionScriptTarget, translationStyle, sentenceGrouping, englishPivot, captionStyle, subtitleOverrides, subtitleTemplate, layoutMode, bgColor, logoPath, logoCfg, logoPosition, introPath, outroPath } = req.body;
  if (!videoPath || !fs.existsSync(videoPath)) {
    return res.status(400).json({ error: 'Invalid or missing videoPath' });
  }

  const jobId = randomUUID();
  // Clips are extracted into history storage first, named after the uploaded
  // video (e.g. "1.mp4" -> history_data/1/). They only get copied into the
  // real outputs/ folder when the user clicks "Download All".
  const videoBaseName = baseNameNoExt(originalName || path.basename(videoPath));
  const jobHistoryDir = uniqueDir(HISTORY_DIR, videoBaseName);
  fs.mkdirSync(jobHistoryDir, { recursive: true });

  jobs[jobId] = {
    progress: 0, status: 'running', result: null, error: null, clips: [],
    outputDir: jobHistoryDir, videoBaseName, createdAt: Date.now(), proc: null, cancelled: false
  };

  function finalizeJob(result) {
    jobs[jobId].result = result;
    jobs[jobId].status = 'done';
    jobs[jobId].progress = 100;

    const history = loadHistory();
    history.unshift({
      jobId,
      videoName: originalName || path.basename(videoPath),
      folder: jobHistoryDir,
      createdAt: jobs[jobId].createdAt,
      totalDurationSeconds: result.total_duration_seconds,
      processingSeconds: Math.round((Date.now() - jobs[jobId].createdAt) / 1000),
      avgScore: result.avg_score,
      clips: (result.clips || []).map(c => ({
        id: c.rank,
        filename: c.filename,
        hook: c.hook,
        viral_reason: c.viral_reason,
        category: c.category,
        viral_score: c.viral_score,
        start: c.start,
        end: c.end,
        caption_text: c.caption_text,
        caption_text_original: c.caption_text_original || '',
        extracted: c.extracted
      }))
    });
    saveHistory(history);
  }

  const args = [
    path.join(__dirname, 'pipeline.py'),
    '--video', videoPath,
    '--output_dir', jobHistoryDir,
    '--config', CONFIG_PATH,
    '--duration', String(duration || 45),
    '--num_clips', String(numClips || 5),
    '--aspect', aspect || '9:16',
    '--captions', captions ? 'true' : 'false'
  ];
  // Only force a language if the caller explicitly asked for one - leaving
  // this unset lets Whisper auto-detect, which is the correct default for
  // videos in Kannada, Marathi, French, or any language other than
  // whatever was previously hardcoded.
  if (language && language !== 'none') {
    args.push('--language', language);
  }
  // 'groq' uses Groq's free hosted Whisper API instead of loading a model
  // locally - requires GROQ_API_KEY to be set in the environment running
  // this server.
  if (transcriptionBackend === 'groq') {
    args.push('--transcription_backend', 'groq');
  }
  // Which specific Whisper model/size to use - meaning differs by backend
  // (see pipeline.py --whisper_model help text). Left unset, pipeline.py
  // picks a sensible default per backend.
  if (whisperModel) {
    args.push('--whisper_model', whisperModel);
  }
  // Audio chunking (seconds): Groq transcribes N-second pieces one by one, then they are stitched.
  if (transcriptionBackend === 'groq' && Number(chunkSeconds) > 0) {
    args.push('--chunk_seconds', String(Number(chunkSeconds)));
  }
  // Rewrites captions in a different SCRIPT while keeping the same spoken
  // words (e.g. Kannada -> Latin letters, or Kannada -> Devanagari) -
  // NOT translation. See pipeline.py's --caption_script_target help for
  // exactly which source/target combinations are supported.
  if (captionScriptTarget && captionScriptTarget !== 'none') {
    args.push('--caption_script_target', captionScriptTarget);
  }
  // Real translation (different words/language) - separate from
  // captionScriptTarget, which only changes the alphabet, not the words.
  if (videoNiche && String(videoNiche).trim()) {
    args.push('--video_niche', String(videoNiche).trim().slice(0, 120));
  }
  if (includePrompt && String(includePrompt).trim()) {
    args.push('--include_prompt', String(includePrompt).trim().slice(0, 600));
  }
  if (translateTo && translateTo !== 'none') {
    args.push('--translate_to', translateTo);
    if (translationStyle === 'literal') {
      args.push('--translation_style', 'literal');
    }
    args.push('--translation_grouping', sentenceGrouping ? 'on' : 'off');
    args.push('--translation_pivot', englishPivot ? 'on' : 'off');
  }
  // Which caption style to use ('none' or 'karaoke'). Left unset,
  // pipeline.py defaults to 'none' (the plain v21-matched look).
  if (captionStyle) {
    args.push('--caption_style', captionStyle);
  }
  // Template Editor output (font/colours/word animation/headline). When
  // present it replaces caption_style + subtitle_overrides in pipeline.py.
  if (subtitleTemplate && typeof subtitleTemplate === 'object') {
    args.push('--subtitle_template', JSON.stringify(subtitleTemplate));
  }
  // Subtitles Editor per-field overrides (font/size/color/stroke/etc.),
  // merged onto whichever caption_style was chosen. Sent as a JSON string
  // since it's a nested object, not a flat CLI value.
  if (subtitleOverrides && Object.keys(subtitleOverrides).length > 0) {
    args.push('--subtitle_overrides', JSON.stringify(subtitleOverrides));
  }
  // Layout mode: 'fill'/'auto' crop to fit the frame, 'fit' pads with
  // bgColor instead so no content is ever cropped away.
  if (faceTracking) {
    args.push('--face_tracking', 'true');
  }
  if (layoutMode) {
    args.push('--layout_mode', layoutMode);
  }
  if (bgColor) {
    args.push('--bg_color', bgColor);
  }
  // Logo/Intro/Outro reference already-uploaded asset paths from
  // /api/upload-asset - real files on disk, not re-uploaded here.
  if (logoPath && fs.existsSync(logoPath)) {
    args.push('--logo_path', logoPath);
    args.push('--logo_position', logoPosition || 'top-right');
    if (logoCfg && typeof logoCfg === 'object') args.push('--logo_cfg', JSON.stringify(logoCfg));
  }
  const txNum = (x, d) => { const n = parseFloat(x); return isFinite(n) ? Math.min(3, Math.max(0.1, n)) : d; };
  const volNum = x => { const n = parseFloat(x); return isFinite(n) ? Math.min(2, Math.max(0, n)) : 0.8; };
  const txName = x => (/^[a-z]{3,20}$/.test(String(x || '')) ? String(x) : 'none');
  if (introPath && fs.existsSync(introPath)) {
    args.push('--intro_path', introPath, '--intro_transition', txName(introTransition), '--intro_trans_speed', String(txNum(introTransSpeed, 0.5)),
      '--intro_sfx', txName(introSfx || 'auto'), '--intro_sfx_vol', String(volNum(introSfxVol)),
      '--intro_in_transition', txName(introInTransition), '--intro_in_trans_speed', String(txNum(introInTransSpeed, 0.5)),
      '--intro_in_sfx', txName(introInSfx || 'auto'), '--intro_in_sfx_vol', String(volNum(introInSfxVol)));
  }
  if (outroPath && fs.existsSync(outroPath)) {
    args.push('--outro_path', outroPath, '--outro_transition', txName(outroTransition), '--outro_trans_speed', String(txNum(outroTransSpeed, 0.5)),
      '--outro_sfx', txName(outroSfx || 'auto'), '--outro_sfx_vol', String(volNum(outroSfxVol)),
      '--outro_out_transition', txName(outroOutTransition), '--outro_out_trans_speed', String(txNum(outroOutTransSpeed, 0.5)),
      '--outro_out_sfx', txName(outroOutSfx || 'auto'), '--outro_out_sfx_vol', String(volNum(outroOutSfxVol)));
  }

  // Windows uses "py -3.10", not "python3". Set PYTHON_CMD env var to override if needed.
  const pythonCmd = process.env.PYTHON_CMD || (process.platform === 'win32' ? 'py' : 'python3');
  const pythonArgs = process.platform === 'win32' && !process.env.PYTHON_CMD
    ? ['-3.10', ...args]
    : args;

  const proc = spawn(pythonCmd, pythonArgs);
  jobs[jobId].proc = proc;
  let stderrBuf = '';
  let stdoutLineBuf = ''; // carries partial lines across chunk boundaries

  proc.stdout.on('data', (data) => {
    stdoutLineBuf += data.toString();
    const lines = stdoutLineBuf.split('\n');
    // Keep the last (possibly incomplete) fragment in the buffer for next time
    stdoutLineBuf = lines.pop();

    for (const line of lines) {
      if (line.startsWith('PROGRESS:')) {
        const pct = parseInt(line.split(':')[1], 10);
        if (!isNaN(pct)) jobs[jobId].progress = pct;
      } else if (line.startsWith('CLIP:')) {
        // Emitted by pipeline.py the moment each individual clip finishes
        // extracting - pushed straight into the job's live clip list so
        // /api/progress can hand it to the frontend right away, well
        // before the whole batch (RESULT:) is done.
        try {
          const clip = JSON.parse(line.slice('CLIP:'.length));
          jobs[jobId].clips.push(clip);
        } catch (e) {
          // Malformed CLIP: line - skip it silently rather than failing
          // the whole job; RESULT: at the end remains authoritative.
        }
      } else if (line.startsWith('RESULT:')) {
        try {
          const result = JSON.parse(line.slice('RESULT:'.length));
          if (result && result.error) {
            jobs[jobId].status = 'error';
            jobs[jobId].error = result.error;
          } else {
            finalizeJob(result);
          }
        } catch (e) {
          jobs[jobId].status = 'error';
          jobs[jobId].error = 'Failed to parse pipeline result: ' + e.message;
        }
      }
    }
  });

  proc.stderr.on('data', (data) => {
    stderrBuf += data.toString();
    process.stderr.write(data); // echo Python's console output live, not just on failure
  });

  proc.on('close', (code) => {
    // If the user explicitly cancelled, don't overwrite that status with
    // an "error" from the process exiting non-zero because we killed it.
    if (jobs[jobId].cancelled) {
      jobs[jobId].status = 'cancelled';
      return;
    }
    // Process any trailing content left in the buffer after the stream ends
    if (jobs[jobId].status === 'running' && stdoutLineBuf.startsWith('RESULT:')) {
      try {
        const result = JSON.parse(stdoutLineBuf.slice('RESULT:'.length));
        if (result && result.error) {
          jobs[jobId].status = 'error';
          jobs[jobId].error = result.error;
        } else {
          finalizeJob(result);
        }
      } catch (e) {
        jobs[jobId].status = 'error';
        jobs[jobId].error = 'Failed to parse pipeline result: ' + e.message;
      }
    }
    if (jobs[jobId].status === 'running') {
      jobs[jobId].status = 'error';
      // Real Python tracebacks from OUR code always contain a frame from
      // pipeline.py. Library-internal noise (e.g. torchcodec/torchaudio's
      // fallback DLL probing, which prints traceback-looking diagnostic
      // blocks with File/line frames of its own before falling back and
      // continuing) can look identical to a real traceback at a glance, so
      // "has File frames" alone isn't enough to tell them apart — we scan
      // every Traceback block from the end and pick the last one that
      // actually touches our code.
      const tbIndices = [...stderrBuf.matchAll(/Traceback \(most recent call last\):/g)].map(m => m.index);
      let realError = null;
      for (let i = tbIndices.length - 1; i >= 0; i--) {
        const start = tbIndices[i];
        const end = i + 1 < tbIndices.length ? tbIndices[i + 1] : stderrBuf.length;
        const block = stderrBuf.slice(start, end).trim();
        if (/File ".*pipeline\.py"/.test(block)) {
          realError = block;
          break;
        }
      }
      jobs[jobId].error = realError
        || stderrBuf.slice(-1000)
        || `Pipeline exited with code ${code}`;
    }
  });

  res.json({ jobId });
});

app.post('/api/analyze/:jobId/cancel', (req, res) => {
  const job = jobs[req.params.jobId];
  if (!job) return res.status(404).json({ error: 'Unknown job' });
  if (job.status !== 'running') {
    return res.json({ ok: true, alreadyStopped: true });
  }
  job.cancelled = true;
  if (job.proc) {
    // SIGTERM asks pipeline.py/ffmpeg to stop; on Windows this still
    // terminates the process tree effectively via Node's default handling.
    try { job.proc.kill('SIGTERM'); } catch (e) { /* already exited */ }
  }
  job.status = 'cancelled';
  res.json({ ok: true });
});

app.get('/api/progress/:jobId', (req, res) => {
  const job = jobs[req.params.jobId];
  if (!job) return res.status(404).json({ error: 'Unknown job' });
  res.json({ progress: job.progress, status: job.status, error: job.error, clips: job.clips });
});

app.get('/api/results/:jobId', (req, res) => {
  const job = jobs[req.params.jobId];
  if (!job) return res.status(404).json({ error: 'Unknown job' });
  if (job.status !== 'done') return res.status(202).json({ status: job.status });
  res.json({ jobId: req.params.jobId, ...job.result });
});

// ================= EXPORT SETTINGS (resolution/FPS applied to downloads) =================
// Vertical (9:16) dimensions as [height, width] for each quality label in the
// Settings tab's "Target Resolution Quality" dropdown.
const RES_MAP = {
  '144p': [144, 256], '240p': [240, 426], '360p': [360, 640], '480p': [480, 854],
  '720p': [720, 1280], '1080p': [1080, 1920], '2k': [1440, 2560],
  '4k': [2160, 3840], '8k': [4320, 7680]
};

// Higher tiers get a lower CRF (= less compression, more real bitrate spent
// per pixel) so quality genuinely improves with the chosen tier - a flat
// CRF applied to a 144p frame vs a 4K frame does NOT deliver comparable
// visible quality, since CRF is a *relative-to-content* quality knob, not
// an absolute one. This map keeps output looking clean at every size
// without wasting bitrate on tiers that don't need it.
const CRF_BY_RES = {
  '144p': 30, '240p': 28, '360p': 26, '480p': 24,
  '720p': 22, '1080p': 20, '2k': 18, '4k': 16, '8k': 14
};

// Reads the source clip's real height with ffprobe so we can tell whether a
// requested export resolution is an upscale (target > source) or not. This
// matters because upscaling can't invent detail that was never captured -
// what it CAN do is avoid making things look worse than a naive scale would.
// Best-effort: if ffprobe isn't available or the probe fails, we just fall
// back to treating it as "unknown" and skip the upscale-specific handling.
function probeSourceHeight(srcPath) {
  return new Promise((resolve) => {
    const args = ['-v', 'error', '-select_streams', 'v:0',
      '-show_entries', 'stream=height', '-of', 'csv=p=0', srcPath];
    const p = spawn('ffprobe', args);
    let out = '';
    p.stdout.on('data', d => { out += d.toString(); });
    p.on('error', () => resolve(null));
    p.on('close', () => {
      const h = parseInt(out.trim(), 10);
      resolve(Number.isFinite(h) && h > 0 ? h : null);
    });
  });
}

// Reads the source clip's real frame rate with ffprobe (r_frame_rate comes
// back as a fraction like "30000/1001", so we evaluate it to a decimal).
// Used the same way as probeSourceHeight: to tell a genuine FPS increase
// (needs new in-between frames) apart from a decrease (just needs frames
// dropped) or a no-op.
function probeSourceFps(srcPath) {
  return new Promise((resolve) => {
    const args = ['-v', 'error', '-select_streams', 'v:0',
      '-show_entries', 'stream=r_frame_rate', '-of', 'csv=p=0', srcPath];
    const p = spawn('ffprobe', args);
    let out = '';
    p.stdout.on('data', d => { out += d.toString(); });
    p.on('error', () => resolve(null));
    p.on('close', () => {
      const raw = out.trim();
      let fps = null;
      if (raw.includes('/')) {
        const [num, den] = raw.split('/').map(Number);
        if (den) fps = num / den;
      } else {
        fps = parseFloat(raw);
      }
      resolve(Number.isFinite(fps) && fps > 0 ? fps : null);
    });
  });
}

// Builds the frame-rate filter. Plain `fps=N` (ffmpeg's default behaviour)
// is fine for a DECREASE - it just drops frames evenly, which is cheap and
// doesn't hurt quality. But for an INCREASE, `fps=N` on its own just
// duplicates existing frames to hit the target count - you get more frames
// on disk but motion is exactly as choppy as the source, since no new
// motion information was created. `minterpolate` instead generates real
// in-between frames by estimating motion vectors between the frames that
// already exist, so an actual increase in perceived smoothness. It costs
// noticeably more render time (motion estimation isn't free), which is why
// we only reach for it when we've confirmed via ffprobe that this export is
// really raising the frame rate above the source's own.
function buildFpsFilter(targetFps, isFpsUpscale) {
  if (!isFpsUpscale) return `fps=${targetFps}`;
  // mci = motion-compensated interpolation, mode=mci gives the smoothest
  // (if slowest) result; mc_mode=aobmc (overlapped block motion comp) and
  // vsbmc=1 (variable-size blocks) both reduce blocky-artifact interpolation
  // errors around fast-moving or fine-detailed edges, at some extra cost.
  return `minterpolate=fps=${targetFps}:mi_mode=mci:mc_mode=aobmc:vsbmc=1`;
}

// Builds the -vf scale filter. When the requested tier is a genuine upscale
// (target height > real source height), plain bilinear scaling (ffmpeg's
// default) tends to look soft/blocky because it's just stretching existing
// pixels. Switching to `lanczos` (a sharper resampling kernel) plus a light
// `unsharp` pass noticeably reduces that softness - this is NOT adding real
// detail that wasn't captured, it's just a better classic upscale than the
// default. For same-size or downscale exports, lanczos is also a safe,
// slightly higher-quality default with no real downside, so we use it there
// too - we just skip the extra sharpening pass since it isn't needed and can
// look artificial on footage that isn't actually being upscaled.
function buildScaleFilter(dims, isUpscale) {
  const flags = isUpscale ? 'lanczos+accurate_rnd' : 'lanczos';
  const scale = `scale=${dims[1]}:${dims[0]}:flags=${flags}`;
  if (!isUpscale) return scale;
  // Mild luma-only unsharp: amount tuned low (0.5) so it crisps edges
  // without introducing haloing/ringing artifacts on already-soft upscaled
  // frames. Chroma planes (chroma_msize_x/y = 5, chroma_amount = 0) are left
  // untouched to avoid color fringing.
  return `${scale},unsharp=luma_msize_x=5:luma_msize_y=5:luma_amount=0.5:chroma_amount=0`;
}

// --- Optional GPU "real quality" engines (Real-ESRGAN / RIFE) ---------------
// These are NOT bundled with this app - they're separate ncnn-vulkan binaries
// (works on any Vulkan-capable GPU, tested mainly on RTX 3060+) that must be
// placed in ./bin by whoever packages this app for distribution. We never
// require them: every call site below checks for the binary first and, if
// it's missing OR it fails for any reason (wrong GPU, OOM, driver issue),
// silently falls back to the CPU lanczos/minterpolate path that's always
// available. No user is ever blocked from choosing "Real" - they just get
// an honest fallback if their machine can't actually run it.
const BIN_DIR = path.join(__dirname, 'bin');
const REALESRGAN_BIN = process.env.REALESRGAN_BIN || path.join(BIN_DIR, process.platform === 'win32' ? 'realesrgan-ncnn-vulkan.exe' : 'realesrgan-ncnn-vulkan');
const RIFE_BIN = process.env.RIFE_BIN || path.join(BIN_DIR, process.platform === 'win32' ? 'rife-ncnn-vulkan.exe' : 'rife-ncnn-vulkan');

function binaryAvailable(binPath) {
  try { return fs.existsSync(binPath); } catch { return false; }
}

function runProc(cmd, args) {
  return new Promise((resolve, reject) => {
    const p = spawn(cmd, args);
    let stderrTail = '';
    p.stderr && p.stderr.on('data', d => { stderrTail = (stderrTail + d.toString()).slice(-2000); });
    p.on('error', reject); // e.g. ENOENT if the binary isn't actually there
    p.on('close', code => code === 0 ? resolve() : reject(new Error(`${cmd} exited ${code}: ${stderrTail}`)));
  });
}

function makeTmpDir(prefix) {
  const dir = path.join(os.tmpdir(), `${prefix}_${Date.now()}_${Math.random().toString(36).slice(2)}`);
  fs.mkdirSync(dir, { recursive: true });
  return dir;
}

function cleanupDir(dir) {
  fs.rm(dir, { recursive: true, force: true }, () => {});
}

// Attempts a real AI upscale via Real-ESRGAN. Returns the path to a new mp4
// on success, or null if the engine isn't available / fails for any reason
// (caller falls back to lanczos+unsharp in that case).
async function tryRealEsrganUpscale(srcPath, dims) {
  if (!binaryAvailable(REALESRGAN_BIN)) return null;
  const work = makeTmpDir('esrgan');
  const framesIn = path.join(work, 'in');
  const framesOut = path.join(work, 'out');
  fs.mkdirSync(framesIn, { recursive: true });
  fs.mkdirSync(framesOut, { recursive: true });
  const outVideo = path.join(os.tmpdir(), `esrgan_out_${Date.now()}_${Math.random().toString(36).slice(2)}.mp4`);
  try {
    const srcFps = (await probeSourceFps(srcPath)) || 30;
    await runProc('ffmpeg', ['-y', '-i', srcPath, path.join(framesIn, 'frame_%06d.png')]);
    // Model upscales by a fixed factor (commonly x4); we then lanczos-resize
    // the result down/up to the EXACT requested resolution afterward so the
    // output always matches what the user picked, regardless of the
    // model's native scale factor.
    await runProc(REALESRGAN_BIN, ['-i', framesIn, '-o', framesOut, '-n', 'realesrgan-x4plus']);
    await runProc('ffmpeg', ['-y', '-framerate', String(srcFps), '-i', path.join(framesOut, 'frame_%06d.png'),
      '-i', srcPath, '-map', '0:v', '-map', '1:a?', '-vf', `scale=${dims[1]}:${dims[0]}:flags=lanczos`,
      '-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-c:a', 'copy', outVideo]);
    return outVideo;
  } catch (err) {
    console.warn('[real-esrgan] falling back to lanczos+unsharp:', err.message);
    fs.unlink(outVideo, () => {});
    return null;
  } finally {
    cleanupDir(work);
  }
}

// Attempts real motion-aware frame interpolation via RIFE. Returns the path
// to a new mp4 on success, or null if unavailable/fails (caller falls back
// to minterpolate in that case).
async function tryRifeInterpolate(srcPath, targetFps) {
  if (!binaryAvailable(RIFE_BIN)) return null;
  const work = makeTmpDir('rife');
  const framesIn = path.join(work, 'in');
  const framesOut = path.join(work, 'out');
  fs.mkdirSync(framesIn, { recursive: true });
  fs.mkdirSync(framesOut, { recursive: true });
  const outVideo = path.join(os.tmpdir(), `rife_out_${Date.now()}_${Math.random().toString(36).slice(2)}.mp4`);
  try {
    await runProc('ffmpeg', ['-y', '-i', srcPath, path.join(framesIn, 'frame_%06d.png')]);
    await runProc(RIFE_BIN, ['-i', framesIn, '-o', framesOut, '-f', 'frame_%06d.png']);
    await runProc('ffmpeg', ['-y', '-framerate', String(targetFps), '-i', path.join(framesOut, 'frame_%06d.png'),
      '-i', srcPath, '-map', '0:v', '-map', '1:a?',
      '-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-c:a', 'copy', outVideo]);
    return outVideo;
  } catch (err) {
    console.warn('[rife] falling back to minterpolate:', err.message);
    fs.unlink(outVideo, () => {});
    return null;
  } finally {
    cleanupDir(work);
  }
}

// Builds the -vf scale/fps filter plus encode args. Called at the end of
// resolveExportPipeline() with skipScale/skipFps flags for whichever stage
// a "real" GPU engine (Real-ESRGAN/RIFE) already handled upstream.
async function ffmpegExportFilterArgs(resKey, fpsVal, crfOverride, srcPath, opts = {}) {
  const dims = RES_MAP[resKey];
  const fpsNum = parseInt(fpsVal, 10);
  const filters = [];
  if (dims && !opts.skipScale) {
    const srcHeight = srcPath ? await probeSourceHeight(srcPath) : null;
    const isUpscale = srcHeight != null && dims[0] > srcHeight;
    filters.push(buildScaleFilter(dims, isUpscale));
  }
  if (fpsNum && !opts.skipFps) {
    const srcFps = srcPath ? await probeSourceFps(srcPath) : null;
    // Give a little tolerance (0.1fps) so near-identical rates (e.g. source
    // is 29.97 and target is "30") don't get treated as an "increase" and
    // pay the much slower minterpolate cost for essentially no gain.
    const isFpsUpscale = srcFps != null && fpsNum > srcFps + 0.1;
    filters.push(buildFpsFilter(fpsNum, isFpsUpscale));
  }
  const args = [];
  if (filters.length) args.push('-vf', filters.join(','));
  const crf = crfOverride || CRF_BY_RES[resKey] || 20;
  // Only video resolution/FPS ever need to change here, so copy the audio
  // stream untouched instead of re-encoding it. This also sidesteps a real
  // crash: some ffmpeg builds' native AAC encoder is unstable at higher
  // loads (crashes with garbage exit codes right as it finalizes, visible
  // as a "Qavg: ..." line immediately before the crash) - not re-invoking
  // it at all avoids the bug entirely.
  args.push('-c:v', 'libx264', '-preset', 'medium', '-crf', String(crf), '-c:a', 'copy');
  return args;
}

// Orchestrates a full export: tries the "real" GPU engine per-stage if the
// user asked for it, and always falls back to the CPU lanczos/minterpolate
// path (already proven above) for whichever stage didn't succeed via GPU.
// Returns the args to run against whatever the final working file is, plus
// that working file's path (which may be an intermediate produced by
// Real-ESRGAN/RIFE, or just the original source if neither engine ran).
async function resolveExportPipeline(srcPath, resKey, fpsVal, resEngine, fpsEngine, crfOverride) {
  let working = srcPath;
  let skipScale = false;
  let skipFps = false;
  const dims = RES_MAP[resKey];
  const fpsNum = parseInt(fpsVal, 10);
  const tempFiles = [];

  if (dims && resEngine === 'real') {
    const result = await tryRealEsrganUpscale(working, dims);
    if (result) { tempFiles.push(result); working = result; skipScale = true; }
  }
  if (fpsNum && fpsEngine === 'real') {
    const result = await tryRifeInterpolate(working, fpsNum);
    if (result) { tempFiles.push(result); working = result; skipFps = true; }
  }
  const args = await ffmpegExportFilterArgs(resKey, fpsVal, crfOverride, working, { skipScale, skipFps });
  return { working, args, tempFiles };
}


// Applies the chosen resolution/FPS/CRF to every clip belonging to a job,
// using the same real ffmpeg re-encode as the single-clip export above -
// this replaces what used to be a purely cosmetic progress-bar simulation
// with an actual transcode of every produced clip.
const renderJobs = {};
const RENDER_DIR = path.join(OUTPUT_DIR, 'export_renders');
fs.mkdirSync(RENDER_DIR, { recursive: true });

app.post('/api/render-export/start', (req, res) => {
  const { jobId, resolution, fps, resEngine, fpsEngine } = req.body;
  const job = jobs[jobId];
  const dir = job && job.outputDir ? job.outputDir : path.join(HISTORY_DIR, jobId);
  const clipList = (job && job.clips && job.clips.length)
    ? job.clips.map(c => c.filename)
    : (fs.existsSync(dir) ? fs.readdirSync(dir).filter(f => f.endsWith('.mp4')) : []);

  if (!clipList.length) {
    return res.status(404).json({ error: 'No clips found for this job to render.' });
  }

  const renderJobId = randomUUID();
  const destDir = path.join(RENDER_DIR, renderJobId);
  fs.mkdirSync(destDir, { recursive: true });

  renderJobs[renderJobId] = {
    status: 'running', total: clipList.length, done: 0,
    outputs: [], error: null, resolution, fps
  };

  (async () => {
    for (const filename of clipList) {
      const srcPath = path.join(dir, filename);
      if (!fs.existsSync(srcPath)) continue;
      const outPath = path.join(destDir, filename);
      try {
        const { args: filterArgs, working, tempFiles } = await resolveExportPipeline(srcPath, resolution, fps, resEngine, fpsEngine);
        await new Promise((resolve, reject) => {
          const args = ['-y', '-i', working, ...filterArgs, outPath];
          const ff = spawn('ffmpeg', args);
          let stderrTail = '';
          ff.stderr.on('data', d => { stderrTail = (stderrTail + d.toString()).slice(-2000); });
          ff.on('error', reject);
          ff.on('close', code => {
            tempFiles.forEach(f => fs.unlink(f, () => {}));
            if (code !== 0) return reject(new Error(`ffmpeg exited ${code}: ${stderrTail.split('\n').slice(-2).join(' | ')}`));
            resolve();
          });
        });
        renderJobs[renderJobId].outputs.push(filename);
      } catch (err) {
        // Keep going with the remaining clips rather than aborting the
        // whole batch over one failed file - report it but don't stop.
        renderJobs[renderJobId].error = `${filename}: ${err.message}`;
      }
      renderJobs[renderJobId].done++;
    }
    renderJobs[renderJobId].status = 'done';
  })();

  res.json({ renderJobId });
});

app.get('/api/render-export/:renderJobId/status', (req, res) => {
  const rj = renderJobs[req.params.renderJobId];
  if (!rj) return res.status(404).json({ error: 'Render job not found' });
  res.json({
    status: rj.status,
    progress: rj.total ? Math.round((rj.done / rj.total) * 100) : 0,
    done: rj.done, total: rj.total,
    outputs: rj.outputs, error: rj.error
  });
});

app.get('/api/render-export/:renderJobId/file/:filename', (req, res) => {
  const rj = renderJobs[req.params.renderJobId];
  if (!rj) return res.status(404).json({ error: 'Render job not found' });
  const filePath = path.join(RENDER_DIR, req.params.renderJobId, req.params.filename);
  if (!fs.existsSync(filePath)) return res.status(404).json({ error: 'Rendered file not found' });
  res.download(filePath, req.params.filename);
});


app.get('/api/clip/:jobId/:filename', (req, res) => {
  const job = jobs[req.params.jobId];
  const dir = job && job.outputDir ? job.outputDir : path.join(HISTORY_DIR, req.params.jobId);
  const filePath = path.join(dir, req.params.filename);
  if (!fs.existsSync(filePath)) return res.status(404).send('Clip not found');

  const { res: resKey, fps } = req.query;
  if (!resKey && !fps) return res.sendFile(filePath); // no export settings requested - fast path
  return res.status(400).json({ error: 'Use /api/clip-export/start for transcoded downloads' });
});

// ---- Background export job pattern (mirrors /api/analyze) ----
// A single long-held HTTP request for a 4K/8K transcode sends ZERO bytes
// until the whole encode finishes, which can take minutes. Windows/network
// security software frequently kills silent long-idle connections, which is
// exactly what caused "Request aborted" here. Splitting into
// start -> poll -> fetch-finished-file means every individual HTTP request
// is short, and the actual file download only starts once ffmpeg is
// already 100% done - avoiding the long silent connection entirely.
const exportJobs = {};

// Clean up any orphaned temp files from previous sessions that crashed or
// were interrupted before cleanup ran (each can be a near-complete large
// video file, e.g. from the AAC-encoder crashes fixed in an earlier patch).
try {
  const tmpDir = os.tmpdir();
  const leftover = fs.readdirSync(tmpDir).filter(f => f.startsWith('viralclip_export_'));
  for (const f of leftover) {
    try { fs.unlinkSync(path.join(tmpDir, f)); } catch (_) { /* best effort */ }
  }
  if (leftover.length) console.log(`Cleaned up ${leftover.length} orphaned temp export file(s) from a previous session.`);
} catch (_) { /* best effort */ }

app.post('/api/clip-export/start', async (req, res) => {
  const { jobId, filename, res: resKey, fps, resEngine, fpsEngine } = req.body;
  const job = jobs[jobId];
  const dir = job && job.outputDir ? job.outputDir : path.join(HISTORY_DIR, jobId);
  const filePath = path.join(dir, filename);
  if (!fs.existsSync(filePath)) return res.status(404).json({ error: 'Clip not found' });

  const exportId = randomUUID();
  const tmpOut = path.join(os.tmpdir(), `viralclip_export_${Date.now()}_${Math.random().toString(36).slice(2)}.mp4`);
  exportJobs[exportId] = { status: 'running', tmpOut, filename, error: null };

  console.log(`[export] Starting ${filename} -> res=${resKey || 'original'} fps=${fps || 'original'} (exportId=${exportId})`);
  const { args: filterArgs, working, tempFiles } = await resolveExportPipeline(filePath, resKey, fps, resEngine, fpsEngine);
  const args = ['-y', '-i', working, ...filterArgs, tmpOut];
  const ff = spawn('ffmpeg', args);
  let stderrTail = '';
  ff.stderr.on('data', d => { stderrTail = (stderrTail + d.toString()).slice(-2000); });
  ff.on('error', err => {
    exportJobs[exportId].status = 'error';
    exportJobs[exportId].error = err.message;
    console.error(`[export] ${exportId} failed to start:`, err.message);
    fs.unlink(tmpOut, () => {});
    tempFiles.forEach(f => fs.unlink(f, () => {}));
  });
  ff.on('close', code => {
    tempFiles.forEach(f => fs.unlink(f, () => {}));
    if (code !== 0) {
      exportJobs[exportId].status = 'error';
      exportJobs[exportId].error = `ffmpeg exited with code ${code}: ${stderrTail.split('\n').slice(-3).join(' | ')}`;
      console.error(`[export] ${exportId} failed:`, exportJobs[exportId].error);
      fs.unlink(tmpOut, () => {}); // don't leave a near-complete large file orphaned in Temp
      return;
    }
    // On Windows, antivirus/indexing can briefly lock a file right after
    // it's written, even though ffmpeg reports success. Verify it's
    // actually stable and readable before telling the client it's ready -
    // this is what caused the SAME clip to succeed sometimes and fail
    // others, depending on how fast the client tried to fetch it afterward.
    let attempts = 0;
    const verify = () => {
      attempts++;
      fs.stat(tmpOut, (err, stat) => {
        if (!err && stat.size > 0) {
          exportJobs[exportId].status = 'done';
          console.log(`[export] ${exportId} done and verified readable -> ${tmpOut} (${stat.size} bytes)`);
        } else if (attempts < 15) {
          setTimeout(verify, 300);
        } else {
          exportJobs[exportId].status = 'error';
          exportJobs[exportId].error = 'Transcoded file never became readable (possibly locked by antivirus/indexing)';
          console.error(`[export] ${exportId} failed:`, exportJobs[exportId].error);
          fs.unlink(tmpOut, () => {});
        }
      });
    };
    verify();
  });

  res.json({ exportId });
});

app.get('/api/clip-export/:exportId/status', (req, res) => {
  const job = exportJobs[req.params.exportId];
  if (!job) return res.status(404).json({ error: 'Export job not found' });
  res.json({ status: job.status, error: job.error });
});

app.get('/api/clip-export/:exportId/file', (req, res) => {
  const job = exportJobs[req.params.exportId];
  if (!job) return res.status(404).json({ error: 'Export job not found' });
  if (job.status !== 'done') return res.status(409).json({ error: 'Export not finished yet' });

  const trySend = (attemptsLeft) => {
    res.download(job.tmpOut, job.filename, err => {
      if (err) {
        if (attemptsLeft > 0 && !res.headersSent) {
          console.warn(`[export] Retrying file send for ${req.params.exportId} (${err.message})`);
          setTimeout(() => trySend(attemptsLeft - 1), 300);
          return;
        }
        console.error('[export] Error sending finished file:', err.message);
        if (!res.headersSent) res.status(500).json({ error: 'Failed to send file: ' + err.message });
        fs.unlink(job.tmpOut, () => {});
        delete exportJobs[req.params.exportId];
        return;
      }
      fs.unlink(job.tmpOut, () => {});
      delete exportJobs[req.params.exportId];
    });
  };
  trySend(5);
});

// ================= HISTORY =================

// List everything in history (persists across server restarts).
// ---- Re-style a produced clip (template / word animation / animation pack / layout / logo) ----
function resolveJobDir(jobId) {
  const job = jobs[jobId];
  if (job && job.outputDir) return job.outputDir;
  const h = loadHistory().find(x => x.jobId === jobId);
  return h && h.folder ? h.folder : path.join(HISTORY_DIR, jobId);
}
function safeClipName(n) { return path.basename(String(n || '')); }

// What the clip was made with, so the editor can open pre-filled.
app.get('/api/clip-style/:jobId/:filename', (req, res) => {
  const dir = resolveJobDir(req.params.jobId);
  const mp = path.join(dir, '_restyle.json');
  if (!fs.existsSync(mp)) return res.status(404).json({ error: 'No saved details for this clip (it was made before re-styling existed).' });
  let m; try { m = JSON.parse(fs.readFileSync(mp, 'utf8')); } catch (e) { return res.status(500).json({ error: 'Saved details are unreadable.' }); }
  const name = safeClipName(req.params.filename);
  if (!m.clips || !m.clips[name]) return res.status(404).json({ error: 'No saved details for this clip.' });
  const cur = (m.clips[name].style) || {};
  const pick = k => (k in cur ? cur[k] : m[k]);
  const logo = pick('logo_path');
  res.json({
    subtitleTemplate: pick('subtitle_template'), subtitleOverrides: pick('subtitle_overrides'), captionStyle: pick('caption_style'),
    captions: pick('captions'), layoutMode: pick('layout_mode'), bgColor: pick('bg_color'),
    logoPath: logo && fs.existsSync(logo) ? logo : null, logoPosition: pick('logo_position'), logoCfg: pick('logo_cfg'),
    logoFile: logo && fs.existsSync(logo) ? path.basename(logo) : null,
    hasOriginal: fs.existsSync(path.join(dir, '_orig', name)),
    introPath: pick('intro_path') && fs.existsSync(pick('intro_path')) ? pick('intro_path') : null,
    outroPath: pick('outro_path') && fs.existsSync(pick('outro_path')) ? pick('outro_path') : null,
    introTransition: pick('intro_transition') || 'none', introTransSpeed: pick('intro_trans_speed') || 0.5,
    outroTransition: pick('outro_transition') || 'none', outroTransSpeed: pick('outro_trans_speed') || 0.5,
    introSfx: pick('intro_sfx') || 'auto', introSfxVol: pick('intro_sfx_vol') == null ? 0.8 : pick('intro_sfx_vol'),
    outroSfx: pick('outro_sfx') || 'auto', outroSfxVol: pick('outro_sfx_vol') == null ? 0.8 : pick('outro_sfx_vol'),
    introInTransition: pick('intro_in_transition') || 'none', introInTransSpeed: pick('intro_in_trans_speed') || 0.5,
    introInSfx: pick('intro_in_sfx') || 'auto', introInSfxVol: pick('intro_in_sfx_vol') == null ? 0.8 : pick('intro_in_sfx_vol'),
    outroOutTransition: pick('outro_out_transition') || 'none', outroOutTransSpeed: pick('outro_out_trans_speed') || 0.5,
    outroOutSfx: pick('outro_out_sfx') || 'auto', outroOutSfxVol: pick('outro_out_sfx_vol') == null ? 0.8 : pick('outro_out_sfx_vol'),
    videoFile: m.video && fs.existsSync(m.video) ? path.basename(m.video) : null,
    start: m.clips[name].start, end: m.clips[name].end,
    words: (() => {
      const c0 = m.clips[name], out = [];
      (c0.segments || []).forEach(sg => {
        const ws = (sg.words && sg.words.length) ? sg.words.map(w => ({ w: String(w.word || w.text || '').trim(), s: w.start, e: w.end })).filter(w => w.w)
          : String(sg.text || '').trim().split(/\s+/).filter(Boolean).map((w, i, arr) => ({ w, s: sg.start + (sg.end - sg.start) * i / arr.length, e: sg.start + (sg.end - sg.start) * (i + 1) / arr.length }));
        ws.forEach(w => { if (w.s >= c0.start - 0.05 && w.s < c0.end) out.push({ w: w.w, s: Math.max(0, w.s - c0.start), e: Math.max(0, w.e - c0.start) }); });
      });
      return out;
    })()
  });
});

const restyleJobs = {};
app.post('/api/clip-restyle', (req, res) => {
  const { jobId, filename, changes } = req.body || {};
  const dir = resolveJobDir(jobId);
  const name = safeClipName(filename);
  const src = path.join(dir, name);
  const mp = path.join(dir, '_restyle.json');
  if (!fs.existsSync(src) || !fs.existsSync(mp)) return res.status(404).json({ error: 'Clip or its saved details not found.' });
  const id = randomUUID();
  const tmp = path.join(dir, `.restyle_${id}.mp4`);
  restyleJobs[id] = { status: 'running', error: null };
  const args = [path.join(__dirname, 'pipeline.py'), '--restyle', mp, '--clip', name, '--out', tmp, '--changes', JSON.stringify(changes || {})];
  const pythonCmd = process.env.PYTHON_CMD || (process.platform === 'win32' ? 'py' : 'python3');
  const pythonArgs = process.platform === 'win32' && !process.env.PYTHON_CMD ? ['-3.10', ...args] : args;
  const proc = spawn(pythonCmd, pythonArgs);
  let out = '', err = '';
  proc.stdout.on('data', d => { out += d.toString(); });
  proc.stderr.on('data', d => { err = (err + d.toString()).slice(-3000); });
  proc.on('error', e => { restyleJobs[id] = { status: 'error', error: e.message }; });
  proc.on('close', code => {
    const line = out.split('\n').filter(l => l.startsWith('RESULT:')).pop();
    let r = {}; try { r = JSON.parse(line.slice(7)); } catch (_) {}
    if (code !== 0 || !r.ok || !fs.existsSync(tmp)) {
      try { fs.unlinkSync(tmp); } catch (_) {}
      restyleJobs[id] = { status: 'error', error: r.error || ('Re-render failed. ' + err.split('\n').slice(-3).join(' ')) };
      return;
    }
    try {
      const od = path.join(dir, '_orig'); fs.mkdirSync(od, { recursive: true });
      if (!fs.existsSync(path.join(od, name))) fs.copyFileSync(src, path.join(od, name));   // keep the first version so it can be restored
      fs.renameSync(tmp, src);
      const m = JSON.parse(fs.readFileSync(mp, 'utf8'));
      if (m.clips && m.clips[name]) {
        const st = {}; Object.keys(changes || {}).forEach(k => { st[k] = changes[k]; });
        m.clips[name].style = Object.assign(m.clips[name].style || {}, st);
        fs.writeFileSync(mp, JSON.stringify(m));
      }
      restyleJobs[id] = { status: 'done', error: null };
    } catch (e) { restyleJobs[id] = { status: 'error', error: e.message }; }
  });
  res.json({ restyleId: id });
});
app.get('/api/clip-restyle/:id/status', (req, res) => res.json(restyleJobs[req.params.id] || { status: 'error', error: 'Unknown job' }));
app.post('/api/clip-restyle-revert', (req, res) => {
  const { jobId, filename } = req.body || {};
  const dir = resolveJobDir(jobId), name = safeClipName(filename);
  const o = path.join(dir, '_orig', name);
  if (!fs.existsSync(o)) return res.status(404).json({ error: 'No original version saved.' });
  fs.copyFileSync(o, path.join(dir, name));
  try {
    const mp = path.join(dir, '_restyle.json'), m = JSON.parse(fs.readFileSync(mp, 'utf8'));
    if (m.clips && m.clips[name]) { delete m.clips[name].style; fs.writeFileSync(mp, JSON.stringify(m)); }
  } catch (_) {}
  res.json({ ok: true });
});

app.get('/api/history', (req, res) => {
  res.json(loadHistory());
});

// Delete ONE clip from a history entry - removes the file on disk and
// removes it from history.json. Does not touch the outputs/ folder.
app.delete('/api/history/:jobId/:filename', (req, res) => {
  const { jobId, filename } = req.params;
  const history = loadHistory();
  const entry = history.find(h => h.jobId === jobId);
  if (!entry) return res.status(404).json({ error: 'History entry not found' });

  const filePath = path.join(entry.folder, filename);
  try {
    if (fs.existsSync(filePath)) fs.unlinkSync(filePath);
  } catch (e) {
    return res.status(500).json({ error: 'Failed to delete file: ' + e.message });
  }

  entry.clips = entry.clips.filter(c => c.filename !== filename);
  saveHistory(history);

  const job = jobs[jobId];
  if (job && job.result && job.result.clips) {
    job.result.clips = job.result.clips.filter(c => c.filename !== filename);
  }

  res.json({ success: true });
});

// Permanently delete ALL history - every clip file, every history folder,
// and the history index itself.
app.delete('/api/history', (req, res) => {
  try {
    fs.rmSync(HISTORY_DIR, { recursive: true, force: true });
    fs.mkdirSync(HISTORY_DIR, { recursive: true });
    saveHistory([]);
    res.json({ success: true });
  } catch (e) {
    res.status(500).json({ error: 'Failed to clear history: ' + e.message });
  }
});


// ================= YOUTUBE PUBLISHING =================
const YT_CREDENTIALS_PATH = path.join(__dirname, 'youtube_credentials.json');
const YT_TOKEN_PATH = path.join(__dirname, 'youtube_token.json');

function getYoutubeOAuthClient() {
  const creds = JSON.parse(fs.readFileSync(YT_CREDENTIALS_PATH, 'utf-8'));
  if (!creds.client_id || creds.client_id.startsWith('PASTE_')) {
    throw new Error('YouTube credentials not configured. Edit youtube_credentials.json.');
  }
  const client = new google.auth.OAuth2(creds.client_id, creds.client_secret, creds.redirect_uri);
  if (fs.existsSync(YT_TOKEN_PATH)) {
    const token = JSON.parse(fs.readFileSync(YT_TOKEN_PATH, 'utf-8'));
    client.setCredentials(token);
  }
  return client;
}

// Check whether YouTube is connected (used by the UI to show connect vs publish)
app.get('/api/youtube/status', (req, res) => {
  try {
    const creds = JSON.parse(fs.readFileSync(YT_CREDENTIALS_PATH, 'utf-8'));
    const configured = !!(creds.client_id && !creds.client_id.startsWith('PASTE_'));
    const connected = configured && fs.existsSync(YT_TOKEN_PATH);
    res.json({ configured, connected });
  } catch (e) {
    res.json({ configured: false, connected: false });
  }
});

// Step 1: redirect the user to Google's consent screen
app.get('/auth/youtube/connect', (req, res) => {
  try {
    const client = getYoutubeOAuthClient();
    const url = client.generateAuthUrl({
      access_type: 'offline',
      prompt: 'consent',
      scope: ['https://www.googleapis.com/auth/youtube.upload', 'https://www.googleapis.com/auth/youtube.readonly']
    });
    res.redirect(url);
  } catch (e) {
    res.status(500).send(`YouTube setup error: ${e.message}. Edit youtube_credentials.json first.`);
  }
});

// Step 2: Google redirects back here with a code — exchange it for tokens
app.get('/auth/youtube/callback', async (req, res) => {
  try {
    const client = getYoutubeOAuthClient();
    const { tokens } = await client.getToken(req.query.code);
    fs.writeFileSync(YT_TOKEN_PATH, JSON.stringify(tokens, null, 2));
    res.send(`
      <html><body style="background:#0a0a10;color:#fff;font-family:sans-serif;text-align:center;padding:60px;">
        <h2>✅ YouTube connected!</h2>
        <p>You can close this tab and go back to ViralClip.</p>
      </body></html>
    `);
  } catch (e) {
    res.status(500).send(`Failed to connect YouTube: ${e.message}`);
  }
});

// Publish a specific extracted clip to YouTube (as a Short if <=60s)
app.post('/api/publish/youtube', async (req, res) => {
  const { jobId, filename, title, description } = req.body;
  try {
    const job = jobs[jobId];
    const dir = job && job.outputDir ? job.outputDir : path.join(HISTORY_DIR, jobId);
    const filePath = path.join(dir, filename);
    if (!fs.existsSync(filePath)) {
      return res.status(404).json({ error: 'Clip file not found' });
    }
    const client = getYoutubeOAuthClient();
    const youtube = google.youtube({ version: 'v3', auth: client });

    const result = await youtube.videos.insert({
      part: ['snippet', 'status'],
      requestBody: {
        snippet: {
          title: title || 'Viral Clip',
          description: description || 'Uploaded automatically via ViralClip.',
          categoryId: '22'
        },
        status: { privacyStatus: 'private' } // change to 'public' once you're confident
      },
      media: { body: fs.createReadStream(filePath) }
    });

    try { addPub({ jobId, filename, title: title || 'Viral Clip', platform: 'youtube', url: `https://youtube.com/watch?v=${result.data.id}`, videoId: result.data.id, source: 'api' }); } catch (e) { /* ledger is best-effort */ }
    res.json({ success: true, videoId: result.data.id, url: `https://youtube.com/watch?v=${result.data.id}` });
  } catch (e) {
    res.status(500).json({ error: e.message });
  }
});

// ================= DOWNLOADS =================
// Unlike History (which holds every clip the pipeline ever generated),
// Downloads only holds clips the user actually chose to download (single
// clip button or "Download All"). Real files are copied here too, grouped
// by video just like History, into outputs/downloads_data/<video name>/.
// This is completely independent from History - deleting a clip from the
// Dashboard feed never touches this, and vice versa.

app.get('/api/downloads/size', (req, res) => {
  let bytes = 0, files = 0;
  const walk = (d) => {
    let ents = [];
    try { ents = fs.readdirSync(d, { withFileTypes: true }); } catch (e) { return; }
    for (const en of ents) {
      const fp = path.join(d, en.name);
      if (en.isDirectory()) walk(fp);
      else { try { bytes += fs.statSync(fp).size; files++; } catch (e) { } }
    }
  };
  const seen = new Set();
  loadDownloads().forEach(g => { if (g.folder && !seen.has(g.folder)) { seen.add(g.folder); walk(g.folder); } });
  res.json({ bytes, files });
});

app.get('/api/settings', (req, res) => {
  res.json({ downloadDir: loadSettings().downloadDir || '', defaultDir: DOWNLOADS_DIR, activeDir: downloadsRoot() });
});
app.post('/api/settings/download-dir', (req, res) => {
  let dir = String((req.body && req.body.dir) || '').trim();
  const st = loadSettings();
  if (!dir) { delete st.downloadDir; saveSettings(st); return res.json({ success: true, activeDir: DOWNLOADS_DIR }); }
  if (!path.isAbsolute(dir)) return res.status(400).json({ error: 'Please enter a full folder path (for example C:\\Videos\\ViralClip or /home/me/clips).' });
  try {
    fs.mkdirSync(dir, { recursive: true });
    const probe = path.join(dir, '.vc_write_test');
    fs.writeFileSync(probe, 'ok'); fs.unlinkSync(probe);
  } catch (e) { return res.status(400).json({ error: 'That folder cannot be used: ' + e.message }); }
  st.downloadDir = dir; saveSettings(st);
  res.json({ success: true, activeDir: dir });
});

// ================= PUBLISHED CLIPS (view tracking ledger) =================
function loadPubs() { try { return JSON.parse(fs.readFileSync(PUBLICATIONS_JSON, 'utf-8')) || []; } catch (e) { return []; } }
function savePubs(a) { fs.writeFileSync(PUBLICATIONS_JSON, JSON.stringify(a, null, 2)); }
function snap(p) { (p.snapshots = p.snapshots || []).push({ t: Date.now(), views: p.views || 0, likes: p.likes || 0, comments: p.comments || 0, shares: p.shares || 0 }); if (p.snapshots.length > 400) p.snapshots.splice(0, p.snapshots.length - 400); }
function num(x) { x = Number(x); return Number.isFinite(x) && x >= 0 ? Math.floor(x) : 0; }
function addPub(rec) {
  const a = loadPubs();
  const p = { id: 'pub-' + Date.now().toString(36) + Math.random().toString(36).slice(2, 6), jobId: rec.jobId || '', filename: rec.filename || '', title: rec.title || 'Clip', platform: rec.platform || 'other', url: rec.url || '',
    videoId: rec.videoId || '', source: rec.source || 'manual', publishedAt: rec.publishedAt || Date.now(), views: num(rec.views), likes: num(rec.likes), comments: num(rec.comments), shares: num(rec.shares), snapshots: [] };
  snap(p); a.unshift(p); savePubs(a); return p;
}
app.get('/api/publications', (req, res) => res.json(loadPubs()));
app.post('/api/publications', (req, res) => {
  const b = req.body || {};
  if (!b.platform) return res.status(400).json({ error: 'Platform is required' });
  if (b.url && !/^https?:\/\//i.test(b.url)) return res.status(400).json({ error: 'Post link must start with http:// or https://' });
  res.json(addPub({ ...b, source: 'manual' }));
});
app.put('/api/publications/:id', (req, res) => {
  const a = loadPubs(); const p = a.find(x => x.id === req.params.id);
  if (!p) return res.status(404).json({ error: 'Not found' });
  const b = req.body || {};
  ['views', 'likes', 'comments', 'shares'].forEach(k => { if (b[k] !== undefined) p[k] = num(b[k]); });
  if (b.url !== undefined) p.url = String(b.url);
  if (b.title !== undefined) p.title = String(b.title).slice(0, 200);
  snap(p); savePubs(a); res.json(p);
});
app.delete('/api/publications/:id', (req, res) => { savePubs(loadPubs().filter(x => x.id !== req.params.id)); res.json({ success: true }); });
// pulls live numbers from YouTube for every YouTube-sourced post
app.post('/api/publications/refresh', async (req, res) => {
  const a = loadPubs(); const yt = a.filter(p => p.platform === 'youtube' && p.videoId);
  if (!yt.length) return res.json({ updated: 0, pubs: a });
  try {
    const client = getYoutubeOAuthClient();
    const youtube = google.youtube({ version: 'v3', auth: client });
    let updated = 0;
    for (let i = 0; i < yt.length; i += 50) {
      const chunk = yt.slice(i, i + 50);
      const r = await youtube.videos.list({ part: ['statistics'], id: chunk.map(p => p.videoId) });
      (r.data.items || []).forEach(it => {
        const p = chunk.find(x => x.videoId === it.id); if (!p) return;
        p.views = num(it.statistics.viewCount); p.likes = num(it.statistics.likeCount); p.comments = num(it.statistics.commentCount); snap(p); updated++;
      });
    }
    savePubs(a); res.json({ updated, pubs: a });
  } catch (e) {
    const msg = /insufficient|scope|forbidden|403/i.test(e.message) ? 'YouTube needs to be reconnected once to allow reading view counts (Upload to tab > Connect YouTube).' : e.message;
    res.status(500).json({ error: msg, pubs: a });
  }
});

app.get('/api/downloads', (req, res) => {
  res.json(loadDownloads());
});

// Called whenever the user actually downloads a clip (single button or as
// part of "Download All"). Copies (or transcodes, if export settings were
// applied) the real file from history storage into downloads_data/<video
// name>/ and records it, grouped by video/jobId.
app.post('/api/downloads/save', async (req, res) => {
  const { jobId, filename, res: resKey, fps } = req.body;
  if (!jobId || !filename) return res.status(400).json({ error: 'jobId and filename are required' });

  const history = loadHistory();
  const historyEntry = history.find(h => h.jobId === jobId);
  if (!historyEntry) return res.status(404).json({ error: 'History entry not found' });

  const clipMeta = historyEntry.clips.find(c => c.filename === filename);
  if (!clipMeta) return res.status(404).json({ error: 'Clip not found in history' });

  const downloads = loadDownloads();
  let group = downloads.find(d => d.jobId === jobId);
  if (!group) {
    const videoBaseName = baseNameNoExt(historyEntry.videoName);
    const folder = uniqueDir(downloadsRoot(), videoBaseName);
    fs.mkdirSync(folder, { recursive: true });
    group = { jobId, videoName: historyEntry.videoName, folder, createdAt: Date.now(), clips: [] };
    downloads.unshift(group);
  }

  const alreadyDownloaded = group.clips.find(c => c.filename === filename);
  if (!alreadyDownloaded) {
    const src = path.join(historyEntry.folder, filename);
    const dest = path.join(group.folder, filename);
    group.clips.push({ ...clipMeta, downloadedAt: Date.now() });
    saveDownloads(downloads);

    if (fs.existsSync(src)) {
      if (resKey || fps) {
        // Fire-and-forget: this is just archival bookkeeping for the
        // Downloads tab, the user already has their real download in hand
        // via /api/clip-export. Don't hold this POST connection open for
        // the whole transcode - same "Request aborted" risk as before.
        ffmpegExportFilterArgs(resKey, fps, null, src).then(filterArgs => {
          const args = ['-y', '-i', src, ...filterArgs, dest];
          const ff = spawn('ffmpeg', args);
          ff.stderr.on('data', () => {});
          ff.on('error', err => console.error(`[downloads-archive] Failed to transcode ${filename}:`, err.message));
          ff.on('close', code => {
            if (code !== 0) console.error(`[downloads-archive] ffmpeg exited with code ${code} archiving ${filename}`);
          });
        });
      } else {
        try {
          fs.copyFileSync(src, dest);
        } catch (e) {
          console.error(`[downloads-archive] Failed to copy ${filename}:`, e.message);
        }
      }
    }
  }

  res.json({ success: true });
});

// Serves a real file from downloads_data/ for playback/re-download in the Downloads tab.
app.get('/api/downloaded-clip/:jobId/:filename', (req, res) => {
  const downloads = loadDownloads();
  const group = downloads.find(d => d.jobId === req.params.jobId);
  if (!group) return res.status(404).send('Not found');
  const filePath = path.join(group.folder, req.params.filename);
  if (!fs.existsSync(filePath)) return res.status(404).send('Not found');
  res.sendFile(filePath);
});

// Delete ONE clip from the Downloads archive (file + record).
app.delete('/api/downloads/:jobId/:filename', (req, res) => {
  const { jobId, filename } = req.params;
  const downloads = loadDownloads();
  const group = downloads.find(d => d.jobId === jobId);
  if (!group) return res.status(404).json({ error: 'Downloads entry not found' });

  const filePath = path.join(group.folder, filename);
  try {
    if (fs.existsSync(filePath)) fs.unlinkSync(filePath);
  } catch (e) {
    return res.status(500).json({ error: 'Failed to delete file: ' + e.message });
  }
  group.clips = group.clips.filter(c => c.filename !== filename);

  // If that was the last clip for this video, drop the whole entry/folder.
  const finalDownloads = group.clips.length === 0
    ? downloads.filter(d => d.jobId !== jobId)
    : downloads;
  if (group.clips.length === 0) {
    try { fs.rmSync(group.folder, { recursive: true, force: true }); } catch (e) { /* best effort */ }
  }
  saveDownloads(finalDownloads);
  res.json({ success: true });
});

// Delete ALL downloaded clips for ONE video (not the whole Downloads archive).
app.delete('/api/downloads/:jobId', (req, res) => {
  const { jobId } = req.params;
  const downloads = loadDownloads();
  const group = downloads.find(d => d.jobId === jobId);
  if (!group) return res.status(404).json({ error: 'Downloads entry not found' });

  try {
    fs.rmSync(group.folder, { recursive: true, force: true });
  } catch (e) {
    return res.status(500).json({ error: 'Failed to delete folder: ' + e.message });
  }
  saveDownloads(downloads.filter(d => d.jobId !== jobId));
  res.json({ success: true });
});

const PORT = process.env.PORT || 3000;

// Fail loudly and early if ffmpeg isn't actually available - this is a very
// common cause of "downloads with export settings just don't work" and is
// much easier to diagnose from a clear startup message than from a vague
// network error later.
const ffmpegCheck = spawn('ffmpeg', ['-version']);
ffmpegCheck.on('error', () => {
  console.error('WARNING: "ffmpeg" was not found on PATH. Downloads with export settings (custom resolution/FPS) will fail. Install ffmpeg and make sure it is on your system PATH, then restart this server.');
});

const server = app.listen(PORT, '0.0.0.0', () => {
  console.log(`ViralClip server running at http://localhost:${PORT}`);
  console.log(`Edit models.json to add/switch API keys.`);
});
// Heavy exports (4K/8K transcodes, long pipeline runs) can legitimately take
// several minutes - raise Node's default socket timeout so those requests
// aren't dropped mid-flight (which shows up client-side as "Failed to fetch").
server.timeout = 20 * 60 * 1000; // 20 minutes
server.headersTimeout = 20 * 60 * 1000 + 5000;
server.requestTimeout = 0; // disable Node 18+'s default 5-minute request timeout
