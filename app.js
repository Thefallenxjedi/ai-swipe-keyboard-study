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

// Set your Kaggle / ngrok /predict URL here before deploying
let apiUrl = "https://celebrity-plays-parameters-conducting.trycloudflare.com/predict";
let userId = localStorage.getItem("ai_kb_user_id");
if (!userId) {
  userId = "user_" + Math.random().toString(36).slice(2, 10);
  localStorage.setItem("ai_kb_user_id", userId);
}
let testerName = localStorage.getItem("ai_kb_tester_name");
if (!testerName) {
  testerName = "Tester-" + Math.floor(1000 + Math.random() * 9000);
  localStorage.setItem("ai_kb_tester_name", testerName);
}
const sessionId = "sess_" + Date.now();

let profile = {
  userId,
  testerName,
  sessionId,
  phoneModel: "",
  hand: "Right",
  swipeFrequency: "Sometimes"
};

let testQueue = [];
let currentIdx = 0;
let typed = "";
let shiftOn = false;
let wordStartTime = null;
let currentTop3 = [];
let results = [];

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
const keyboardEl = document.getElementById("keyboard");
const swipeCanvas = document.getElementById("swipeCanvas");
const ctx = swipeCanvas.getContext("2d");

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

keyboardEl.addEventListener("pointerup", async (e) => {
  if (!isSwiping) return;
  isSwiping = false;
  swipePath.push(getRelCoords(e));
  ctx.clearRect(0, 0, swipeCanvas.width, swipeCanvas.height);

  // Taps are disabled: require a continuous swipe
  if (swipePath.length <= 3) {
    typedContentEl.textContent = "Please swipe continuously across the keys";
    return;
  }

  typedContentEl.textContent = "Swiped ✓";
  await requestPrediction();
  await submitCurrentWord();
});

function handleActionKey(key) {
  if (key === "SHIFT") {
    shiftOn = !shiftOn;
    buildKeyboard();
  } else if (key === "BACK") {
    typed = typed.slice(0, -1);
    typedContentEl.textContent = typed;
  } else if (key === "SPACE") {
    typed += " ";
    typedContentEl.textContent = typed;
  } else if (key === "NEXT") {
    submitCurrentWord();
  }
}

async function requestPrediction() {
  const item = testQueue[currentIdx];
  const rect = keyboardEl.getBoundingClientRect();

  if (!apiUrl) {
    currentTop3 = [item.text, "the", "and"];
    return;
  }

  try {
    const res = await fetch(apiUrl, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        userId: profile.userId,
        sessionId: profile.sessionId,
        text: typed,
        target: item.text,
        swipePath,
        keyboardWidth: Math.round(rect.width),
        keyboardHeight: Math.round(rect.height)
      })
    });
    if (!res.ok) return;
    const data = await res.json();
    if (Array.isArray(data.suggestions)) {
      currentTop3 = data.suggestions.slice(0, 3);
    }
  } catch {
    // Ignore transient network errors
  }
}

async function submitCurrentWord() {
  const item = testQueue[currentIdx];
  const timeMs = wordStartTime ? Date.now() - wordStartTime : 0;
  const targetLower = item.text.toLowerCase();
  const top3Lower = currentTop3.map((w) => (w || "").toLowerCase());
  const correctTop1 = top3Lower[0] === targetLower;
  const correctTop3 = top3Lower.includes(targetLower);
  const rect = keyboardEl.getBoundingClientRect();

  const entry = {
    testerName: profile.testerName,
    userId: profile.userId,
    sessionId: profile.sessionId,
    targetWord: item.text,
    isPractice: item.isPractice,
    typed,
    top3: currentTop3,
    correctTop1,
    correctTop3,
    timeMs,
    swipePath,
    keyboardWidth: Math.round(rect.width),
    keyboardHeight: Math.round(rect.height)
  };
  results.push(entry);

  if (apiUrl) {
    const logUrl = apiUrl.replace(/\/predict\/?$/, "/log");
    fetch(logUrl, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(entry)
    }).catch(() => {});
  }

  currentIdx++;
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
  currentTop3 = [];
  wordStartTime = null;
  typedContentEl.textContent = "";
  targetEl.textContent = item.text;
  if (item.isPractice) {
    const practiceTotal = testQueue.filter((q) => q.isPractice).length;
    const practiceNum = currentIdx + 1;
    phaseLabel.textContent = `Practice ${practiceNum} of ${practiceTotal} (Not Scored)`;
  } else {
    const practiceTotal = testQueue.filter((q) => q.isPractice).length;
    const scoredTotal = testQueue.length - practiceTotal;
    const scoredNum = currentIdx - practiceTotal + 1;
    phaseLabel.textContent = `Word ${scoredNum} of ${scoredTotal}`;
  }
  progressBadge.textContent = `${currentIdx + 1} / ${testQueue.length}`;
}

function showEndScreen() {
  testScreen.classList.add("hidden");
  endScreen.classList.remove("hidden");
  progressBadge.textContent = "Done";
  document.getElementById("endTesterName").textContent = profile.testerName;

  const scored = results.filter((r) => !r.isPractice);
  const total = scored.length || 1;
  const top1 = Math.round((scored.filter((r) => r.correctTop1).length / total) * 100);
  const top3 = Math.round((scored.filter((r) => r.correctTop3).length / total) * 100);
  const avgSec = (scored.reduce((acc, r) => acc + r.timeMs, 0) / total / 1000).toFixed(1);

  document.getElementById("scoreTop1").textContent = `${top1}%`;
  document.getElementById("scoreTop3").textContent = `${top3}%`;
  document.getElementById("scoreAvgTime").textContent = `${avgSec}s`;
  document.getElementById("scoreTotal").textContent = `${scored.length}`;
}

document.getElementById("startTestBtn").addEventListener("click", async () => {
  testQueue = await loadTestQueue();
  currentIdx = 0;
  results = [];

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
  a.download = `${profile.testerName}-${Date.now()}.json`;
  a.click();
  URL.revokeObjectURL(url);
});

window.addEventListener("resize", resizeCanvas);
