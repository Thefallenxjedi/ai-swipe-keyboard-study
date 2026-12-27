const ROWS = [
  ["q", "w", "e", "r", "t", "y", "u", "i", "o", "p"],
  ["a", "s", "d", "f", "g", "h", "j", "k", "l"],
  ["SHIFT", "z", "x", "c", "v", "b", "n", "m", "BACK"],
  ["SPACE", "NEXT"]
];

const WORDLIST_VERSION = "v2-120";
const MIN_TEST_WORDS = 20;
const BLOCK_SIZE = 20;
const FALLBACK_PRACTICE = ["hello", "world", "start"];
const FALLBACK_WORDS = [
  "what", "you", "tomorrow", "worked", "is", "glad", "morning", "fox", "call", "waiting",
  "this", "are", "expensive", "plane", "mom", "catch", "available", "thanks", "hey", "request",
  "have", "the", "sensitive", "happen", "ink", "agreed", "possible", "mad", "would", "feeling",
  "with", "can", "problem", "plenty", "sad", "asking", "holiday", "good", "to", "concern",
  "that", "get", "definitely", "forget", "we", "silly", "anything", "flu", "better", "yesterday",
  "will", "it", "chocolate", "attend", "pig", "wise", "different", "keep", "rat", "message",
  "need", "for", "surprise", "sorry", "hop", "wait", "important", "sky", "could", "walking",
  "your", "not", "information", "finish", "ear", "draft", "weather", "should", "on", "suggest",
  "please", "see", "connected", "doctor", "me", "dates", "question", "fix", "soon", "earlier",
  "about", "in", "absolutely", "flower", "pot", "wild", "restaurant", "been", "fly", "country",
  "here", "too", "wondering", "cancel", "pit", "hero", "password", "hat", "office", "parking",
  "they", "and", "special", "signal", "hub", "ahead", "internet", "phone", "do", "biggest"
];

// Permanent study backend. Free ngrok requires the skip-browser-warning header.
const BACKEND_BASE = "https://dollar-stiffness-droop.ngrok-free.dev";
const BACKEND_HEADERS = {
  "Content-Type": "application/json",
  "ngrok-skip-browser-warning": "true"
};
const LOG_RETRY_ATTEMPTS = 3;

let userId = localStorage.getItem("ai_kb_user_id");
if (!userId) {
  userId = "user_" + Math.random().toString(36).slice(2, 10);
  localStorage.setItem("ai_kb_user_id", userId);
}
let testerName = "Tester-" + Math.floor(1000 + Math.random() * 9000);
const sessionId = "sess_" + Date.now();

const modelName = "collect";
let profile = {
  userId,
  testerName,
  sessionId,
  modelName,
  recordId: "",
  wordlist_version: WORDLIST_VERSION,
  swiped_before: null,
  phoneModel: "",
  hand: "Right",
  swipeFrequency: "Sometimes"
};

let swipedBefore = null;

function makeRecordId() {
  const userPart = String(userId || "").replace(/_/g, "-");
  return `${userPart}_${testerName}`;
}

function refreshProfileIdentity() {
  profile.modelName = modelName;
  profile.recordId = makeRecordId();
  profile.wordlist_version = WORDLIST_VERSION;
}

refreshProfileIdentity();

function persistLocalSession() {
  const payload = { profile: { ...profile }, results: [...results] };
  try {
    localStorage.setItem(`ai_kb_session_${sessionId}`, JSON.stringify(payload));
    const index = JSON.parse(localStorage.getItem("ai_kb_local_session_ids") || "[]");
    if (!index.includes(sessionId)) {
      index.push(sessionId);
      localStorage.setItem("ai_kb_local_session_ids", JSON.stringify(index));
    }
  } catch {
    // Ignore quota errors; the server log and JSON download remain backups
  }
}

let testQueue = [];
let currentIdx = 0;
let typed = "";
let shiftOn = false;
let wordStartTime = null;
let results = [];
let pendingLogs = [];
let unsentLogs = [];
let failedLogCount = 0;
let submitting = false;
let finishPrompted = false;
let sessionEnded = false;

// Swipe state
let isSwiping = false;
let swipePath = [];

// DOM elements
const testerBadge = document.getElementById("testerBadge");
const progressBadge = document.getElementById("progressBadge");
const testerNamePreview = document.getElementById("testerNamePreview");
const startScreen = document.getElementById("startScreen");
const testScreen = document.getElementById("testScreen");
const endScreen = document.getElementById("endScreen");
const phaseLabel = document.getElementById("phaseLabel");
const targetEl = document.getElementById("targetText");
const progressHint = document.getElementById("progressHint");
const finishBtn = document.getElementById("finishBtn");
const finishHint = document.getElementById("finishHint");
const leaveAnywayBtn = document.getElementById("leaveAnywayBtn");
const keyboardEl = document.getElementById("keyboard");
const swipeCanvas = document.getElementById("swipeCanvas");
const ctx = swipeCanvas.getContext("2d");
const serverErrorBanner = document.getElementById("serverErrorBanner");
const serverStatusEl = document.getElementById("serverStatus");

function showServerError() {
  if (serverErrorBanner) serverErrorBanner.classList.remove("hidden");
}

function setServerStatus(online) {
  if (!serverStatusEl) return;
  serverStatusEl.classList.toggle("live", online);
  serverStatusEl.classList.toggle("down", !online);
  serverStatusEl.textContent = online ? "Server online" : "Server offline";
}

async function checkServerStatus() {
  try {
    const res = await fetch(`${BACKEND_BASE}/health`, {
      headers: { "ngrok-skip-browser-warning": "true" }
    });
    if (!res.ok) {
      setServerStatus(false);
      return false;
    }
    const data = await res.json();
    const online = Boolean(data) && data.ok !== false;
    setServerStatus(online);
    return online;
  } catch {
    setServerStatus(false);
    return false;
  }
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function testWordsDone() {
  return results.filter((r) => !r.isPractice).length;
}

function updateProgressUi() {
  const done = testWordsDone();
  if (progressBadge) {
    progressBadge.textContent = done >= MIN_TEST_WORDS
      ? `${done} done`
      : `${done} done · minimum ${MIN_TEST_WORDS}`;
  }
  if (progressHint) {
    progressHint.textContent = done >= MIN_TEST_WORDS
      ? "Minimum reached, keep going as long as you like"
      : `Please swipe at least ${MIN_TEST_WORDS} words. More is better.`;
    progressHint.classList.toggle("ready", done >= MIN_TEST_WORDS);
  }
  if (finishBtn) {
    finishBtn.classList.toggle("ready", done >= MIN_TEST_WORDS);
    finishBtn.textContent = done >= MIN_TEST_WORDS ? "Finish" : "Finish";
  }
}

async function postLogWithRetry(entry) {
  const pending = { entry, uploaded: false };
  unsentLogs.push(pending);
  for (let attempt = 0; attempt < LOG_RETRY_ATTEMPTS; attempt++) {
    try {
      const res = await fetch(`${BACKEND_BASE}/log`, {
        method: "POST",
        headers: BACKEND_HEADERS,
        body: JSON.stringify(entry)
      });
      if (res.ok) {
        pending.uploaded = true;
        return true;
      }
    } catch {
      // Retry below; localStorage already has this word
    }
    if (attempt < LOG_RETRY_ATTEMPTS - 1) {
      await sleep(400 * (attempt + 1));
    }
  }
  failedLogCount += 1;
  showServerError();
  persistLocalSession();
  return false;
}

function flushPendingLogs() {
  persistLocalSession();
  unsentLogs.forEach((pending) => {
    if (pending.uploaded) return;
    try {
      fetch(`${BACKEND_BASE}/log`, {
        method: "POST",
        headers: BACKEND_HEADERS,
        body: JSON.stringify(pending.entry),
        keepalive: true
      }).catch(() => {});
    } catch {
      // Page is closing; localStorage already has the swipe
    }
  });
}

testerBadge.textContent = testerName;
testerNamePreview.textContent = testerName;

function loadTestQueue() {
  const practice = [...FALLBACK_PRACTICE];
  const words = [...FALLBACK_WORDS];
  return [
    ...practice.map((w) => ({
      text: w,
      isPractice: true,
      type: "word",
      testPosition: null,
      block: null
    })),
    ...words.map((w, idx) => ({
      text: w,
      isPractice: false,
      type: "word",
      testPosition: idx + 1,
      block: Math.ceil((idx + 1) / BLOCK_SIZE)
    }))
  ];
}

function buildKeyboard() {
  keyboardEl.innerHTML = "";
  ROWS.forEach((row) => {
    const rowEl = document.createElement("div");
    rowEl.className = "kb-row";
    row.forEach((key) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "key";
      btn.dataset.key = key;

      if (key === "SHIFT") {
        btn.textContent = shiftOn ? "⇧ ON" : "⇧";
        btn.classList.add("wide");
      } else if (key === "BACK") {
        btn.textContent = "⌫";
        btn.classList.add("wide");
      } else if (key === "SPACE") {
        btn.textContent = "space";
        btn.classList.add("space");
      } else if (key === "NEXT") {
        btn.textContent = "Next ↵";
        btn.classList.add("wide", "primary");
      } else {
        btn.textContent = shiftOn ? key.toUpperCase() : key;
      }

      rowEl.appendChild(btn);
    });
    keyboardEl.appendChild(rowEl);
  });
  resizeCanvas();
}

function resizeCanvas() {
  const rect = keyboardEl.getBoundingClientRect();
  swipeCanvas.width = rect.width;
  swipeCanvas.height = rect.height;
}

function drawSwipeTrail() {
  ctx.clearRect(0, 0, swipeCanvas.width, swipeCanvas.height);
  if (swipePath.length < 2) return;
  ctx.strokeStyle = "#0369a1";
  ctx.lineWidth = 4;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.beginPath();
  ctx.moveTo(swipePath[0].x, swipePath[0].y);
  for (let i = 1; i < swipePath.length; i++) {
    ctx.lineTo(swipePath[i].x, swipePath[i].y);
  }
  ctx.stroke();
}

function getRelCoords(e) {
  const rect = keyboardEl.getBoundingClientRect();
  return {
    x: Math.round(e.clientX - rect.left),
    y: Math.round(e.clientY - rect.top),
    t: Date.now()
  };
}

keyboardEl.addEventListener("pointerdown", (e) => {
  const keyBtn = e.target.closest(".key");
  if (!keyBtn) return;
  e.preventDefault();
  if (!wordStartTime) wordStartTime = Date.now();

  const key = keyBtn.dataset.key;
  if (key === "SHIFT" || key === "BACK" || key === "SPACE" || key === "NEXT") {
    handleActionKey(key);
    return;
  }

  isSwiping = true;
  swipePath = [getRelCoords(e)];
  drawSwipeTrail();
  keyboardEl.setPointerCapture(e.pointerId);
});

keyboardEl.addEventListener("pointermove", (e) => {
  if (!isSwiping) return;
  swipePath.push(getRelCoords(e));
  drawSwipeTrail();
});

keyboardEl.addEventListener("pointerup", (e) => {
  if (!isSwiping) return;
  isSwiping = false;
  swipePath.push(getRelCoords(e));
  ctx.clearRect(0, 0, swipeCanvas.width, swipeCanvas.height);

  // Taps are disabled: require a continuous swipe
  if (swipePath.length <= 3) {
    return;
  }

  submitCurrentWord();
});

function handleActionKey(key) {
  if (key === "SHIFT") {
    shiftOn = !shiftOn;
    buildKeyboard();
  } else if (key === "BACK") {
    typed = typed.slice(0, -1);
  } else if (key === "SPACE") {
    typed += " ";
  } else if (key === "NEXT") {
    submitCurrentWord();
  }
}

function submitCurrentWord() {
  if (submitting || sessionEnded) return;
  const item = testQueue[currentIdx];
  if (!item) return;
  submitting = true;

  const timeMs = wordStartTime ? Date.now() - wordStartTime : 0;
  const rect = keyboardEl.getBoundingClientRect();

  const entry = {
    testerName: profile.testerName,
    userId: profile.userId,
    sessionId: profile.sessionId,
    modelName: profile.modelName,
    recordId: profile.recordId,
    targetWord: item.text,
    isPractice: item.isPractice,
    typed,
    top3: null,
    correctTop1: null,
    correctTop3: null,
    timeMs,
    swipePath: swipePath.map((p) => ({ x: p.x, y: p.y, t: p.t })),
    keyboardWidth: Math.round(rect.width),
    keyboardHeight: Math.round(rect.height),
    wordlist_version: WORDLIST_VERSION,
    swiped_before: profile.swiped_before,
    testPosition: item.testPosition,
    block: item.block
  };
  results.push(entry);
  persistLocalSession();
  pendingLogs.push(postLogWithRetry(entry));

  currentIdx++;
  submitting = false;
  if (currentIdx >= testQueue.length) {
    showEndScreen();
  } else {
    loadCurrentItem();
  }
}

function loadCurrentItem() {
  const item = testQueue[currentIdx];
  typed = "";
  swipePath = [];
  wordStartTime = null;
  targetEl.textContent = item.text;
  phaseLabel.textContent = `Word-${currentIdx + 1}`;
  updateProgressUi();
}

async function showEndScreen() {
  if (sessionEnded) return;
  sessionEnded = true;
  testScreen.classList.add("hidden");
  endScreen.classList.remove("hidden");
  progressBadge.textContent = "Done";
  document.getElementById("endTesterName").textContent = profile.testerName;

  const summaryEl = document.getElementById("endSaveSummary");
  const n = results.length;
  const wordLabel = n === 1 ? "word" : "words";
  if (summaryEl) {
    summaryEl.textContent = `Saving ${n} ${wordLabel}…`;
  }

  await Promise.all(pendingLogs);
  persistLocalSession();

  if (!summaryEl) return;
  if (failedLogCount > 0) {
    summaryEl.textContent = `${n} ${wordLabel} saved on this device. Some could not be uploaded — please download your data and tell the organizer.`;
  } else {
    summaryEl.textContent = `${n} ${wordLabel} saved. They will be scored later.`;
  }
}

function requestFinish() {
  if (sessionEnded) return;
  if (testWordsDone() >= MIN_TEST_WORDS) {
    showEndScreen();
    return;
  }
  finishPrompted = true;
  if (finishHint) {
    finishHint.classList.remove("hidden");
    finishHint.textContent = `Please swipe at least ${MIN_TEST_WORDS} words. ${MIN_TEST_WORDS} is the goal, and more is better.`;
  }
  if (leaveAnywayBtn) leaveAnywayBtn.classList.remove("hidden");
}

let screenHighlightTimer = null;

function setSwipedBefore(answer) {
  swipedBefore = answer;
  profile.swiped_before = answer;
  const startBtn = document.getElementById("startTestBtn");
  const yesBtn = document.getElementById("swipedYesBtn");
  const noBtn = document.getElementById("swipedNoBtn");
  const needMsg = document.getElementById("screenNeedAnswer");
  const yesMsg = document.getElementById("screenYesMsg");
  const noMsg = document.getElementById("screenNoMsg");
  const changedMindBtn = document.getElementById("changedMindBtn");
  const questionEl = document.getElementById("screenQuestion");

  yesBtn.classList.toggle("selected", answer === true);
  noBtn.classList.toggle("selected", answer === false);
  if (needMsg) needMsg.classList.add("hidden");
  yesMsg.classList.toggle("hidden", answer !== true);
  noMsg.classList.toggle("hidden", answer !== false);
  changedMindBtn.classList.toggle("hidden", answer !== false);
  startBtn.classList.toggle("waiting", answer !== true);
  if (questionEl) questionEl.classList.remove("highlight");
}

function promptForScreeningAnswer() {
  const questionEl = document.getElementById("screenQuestion");
  const needMsg = document.getElementById("screenNeedAnswer");
  const noMsg = document.getElementById("screenNoMsg");

  if (swipedBefore === false) {
    if (needMsg) needMsg.classList.add("hidden");
    if (noMsg) noMsg.classList.remove("hidden");
  } else if (needMsg) {
    needMsg.classList.remove("hidden");
  }

  if (questionEl) {
    questionEl.scrollIntoView({ behavior: "smooth", block: "center" });
    questionEl.classList.remove("highlight");
    void questionEl.offsetWidth;
    questionEl.classList.add("highlight");
    if (screenHighlightTimer) clearTimeout(screenHighlightTimer);
    screenHighlightTimer = setTimeout(() => {
      questionEl.classList.remove("highlight");
    }, 1600);
  }
}

document.getElementById("swipedYesBtn").addEventListener("click", () => setSwipedBefore(true));
document.getElementById("swipedNoBtn").addEventListener("click", () => setSwipedBefore(false));
document.getElementById("changedMindBtn").addEventListener("click", () => setSwipedBefore(true));

document.getElementById("startTestBtn").addEventListener("click", async () => {
  if (swipedBefore !== true) {
    promptForScreeningAnswer();
    return;
  }
  await checkServerStatus();
  testQueue = loadTestQueue();
  currentIdx = 0;
  results = [];
  pendingLogs = [];
  unsentLogs = [];
  failedLogCount = 0;
  finishPrompted = false;
  sessionEnded = false;
  persistLocalSession();

  startScreen.classList.add("hidden");
  testScreen.classList.remove("hidden");
  if (finishHint) finishHint.classList.add("hidden");
  if (leaveAnywayBtn) leaveAnywayBtn.classList.add("hidden");
  buildKeyboard();
  loadCurrentItem();
});

if (finishBtn) {
  finishBtn.addEventListener("click", requestFinish);
}
if (leaveAnywayBtn) {
  leaveAnywayBtn.addEventListener("click", () => showEndScreen());
}

document.getElementById("downloadJsonBtn").addEventListener("click", () => {
  const payload = { profile, results };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${profile.recordId || profile.testerName}-${Date.now()}.json`;
  a.click();
  URL.revokeObjectURL(url);
});

window.addEventListener("pagehide", flushPendingLogs);
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "hidden") flushPendingLogs();
});

function looksLikeDesktop() {
  const noTouch = !("ontouchstart" in window) && navigator.maxTouchPoints === 0;
  const wideFinePointer = window.matchMedia("(min-width: 900px) and (pointer: fine)").matches;
  return noTouch || wideFinePointer;
}

function updateDesktopNotice() {
  const notice = document.getElementById("desktopNotice");
  if (!notice) return;
  notice.classList.toggle("hidden", !looksLikeDesktop());
}

updateDesktopNotice();
window.addEventListener("resize", updateDesktopNotice);

checkServerStatus();
setInterval(checkServerStatus, 5000);

window.addEventListener("resize", resizeCanvas);
