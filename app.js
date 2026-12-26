const ROWS = [
  ["q", "w", "e", "r", "t", "y", "u", "i", "o", "p"],
  ["a", "s", "d", "f", "g", "h", "j", "k", "l"],
  ["SHIFT", "z", "x", "c", "v", "b", "n", "m", "BACK"],
  ["SPACE", "NEXT"]
];

const FALLBACK_PRACTICE = ["hello", "world", "swipe"];
const FALLBACK_WORDS = [
  "the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog",
  "mobile", "keyboard", "study", "model", "predict", "screen", "finger"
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
  phoneModel: "",
  hand: "Right",
  swipeFrequency: "Sometimes"
};

function makeRecordId() {
  const userPart = String(userId || "").replace(/_/g, "-");
  return `${userPart}_${testerName}`;
}

function refreshProfileIdentity() {
  profile.modelName = modelName;
  profile.recordId = makeRecordId();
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
let failedLogCount = 0;
let submitting = false;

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

async function postLogWithRetry(entry) {
  for (let attempt = 0; attempt < LOG_RETRY_ATTEMPTS; attempt++) {
    try {
      const res = await fetch(`${BACKEND_BASE}/log`, {
        method: "POST",
        headers: BACKEND_HEADERS,
        body: JSON.stringify(entry)
      });
      if (res.ok) return true;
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

testerBadge.textContent = testerName;
testerNamePreview.textContent = testerName;

function shuffle(arr) {
  const copy = [...arr];
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy;
}

async function loadTestQueue() {
  let practice = [...FALLBACK_PRACTICE];
  let words = [...FALLBACK_WORDS];
  let sentences = [];

  try {
    const res = await fetch("test_words.txt");
    if (res.ok) {
      const text = await res.text();
      const lines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
      const singleWords = lines.filter((l) => !l.includes(" "));
      const multiWords = lines.filter((l) => l.includes(" "));
      if (singleWords.length >= 3) {
        practice = singleWords.slice(0, 3);
        words = singleWords.slice(3, 63);
      }
      sentences = multiWords;
    }
  } catch {
    // Use fallback words if test_words.txt is not present
  }

  const queue = [
    ...practice.map((w) => ({ text: w, isPractice: true, type: "word" })),
    ...words.map((w) => ({ text: w, isPractice: false, type: "word" })),
    ...sentences.map((s) => ({ text: s, isPractice: false, type: "sentence" }))
  ];
  return queue;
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
  ctx.strokeStyle = "#38bdf8";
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
  if (submitting) return;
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
    keyboardHeight: Math.round(rect.height)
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
  progressBadge.textContent = `${currentIdx + 1} / ${testQueue.length}`;
}

async function showEndScreen() {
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

document.getElementById("startTestBtn").addEventListener("click", async () => {
  await checkServerStatus();
  testQueue = await loadTestQueue();
  currentIdx = 0;
  results = [];
  pendingLogs = [];
  failedLogCount = 0;
  persistLocalSession();

  startScreen.classList.add("hidden");
  testScreen.classList.remove("hidden");
  buildKeyboard();
  loadCurrentItem();
});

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

checkServerStatus();
setInterval(checkServerStatus, 5000);

window.addEventListener("resize", resizeCanvas);
