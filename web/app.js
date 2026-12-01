// MotionTrace 웹: 사용자가 고른 영상을 브라우저 안에서 한 프레임씩 처리해 ①~⑤ 결과를 보여 준다.
// 처리 코드는 motiontrace.js (motiontrace/pipeline.py 를 OpenCV.js 로 옮긴 것).
// 실시간 재생 대신 프레임마다 영상 위치를 옮겨 가며 처리 → 처리가 느려도 프레임을 건너뛰지 않아 Python 과 같은 결과
"use strict";

const STEPS = [
  {
    key: "diff", title: "프레임 차분",
    what: "연속한 두 프레임을 서로 빼서, 밝기가 달라진 곳을 움직임으로 보는 가장 단순한 방법이다.",
    how: "영상을 흑백으로 바꾸고, 지금 프레임과 바로 앞 프레임의 픽셀마다 밝기 차이를 구한다. 차이가 20보다 큰 픽셀만 흰색, 나머지는 검은색으로 남긴다.",
    limit: "물체 안쪽처럼 색이 고른 곳은 앞뒤 프레임에서 밝기가 비슷해, 가장자리만 잡히고 속이 빈다.",
  },
  {
    key: "bgsub", title: "배경 차분 + 후처리",
    what: "움직이지 않는 배경의 모습을 먼저 배워 두고, 그 배경과 달라진 픽셀을 물체로 보는 방법이다. MOG2는 픽셀마다 배경 색을 여러 개의 정규분포로 기억해, 흔들리는 나뭇잎처럼 조금씩 변하는 배경도 배경으로 받아들인다.",
    how: "프레임을 살짝 흐려 잡음을 줄인 뒤, MOG2로 배경과 다른 픽셀을 찾는다(최근 300프레임으로 배경을 계속 고친다). 그다음 열림으로 작은 점을 지우고, 닫힘으로 끊어진 틈을 메우고, 덩어리 안의 구멍을 채운 뒤, 너무 작은 덩어리는 버린다.",
    limit: "처음 수십 프레임은 배경을 배우는 중이라 결과가 흔들린다. 카메라가 움직이면 화면 전체가 물체로 잡힌다(고정 카메라 전제).",
  },
  {
    key: "flow", title: "광류 속도",
    what: "광류는 앞뒤 두 프레임 사이에서 각 픽셀이 어느 방향으로 얼마나 움직였는지를 화살표(벡터)로 나타낸 것이다. Farneback 방법은 화면의 모든 픽셀에 대해 이 화살표를 구한다.",
    how: "앞 프레임과 지금 프레임으로 Farneback 광류를 구하고, ②에서 찾은 물체 덩어리마다 그 안의 화살표를 평균한다. 평균 화살표의 길이에 fps를 곱해 1초에 움직인 픽셀 수(px/s)로 바꾸고, 느리면 파랑·빠르면 빨강으로 덩어리 전체를 한 색으로 칠한다.",
    limit: "화면에서의 속도라, 원근 때문에 같은 속도라도 가까운 물체가 더 빠르게(빨강) 보인다. 붙어 있는 두 물체는 같은 색이 된다.",
  },
  {
    key: "input", title: "추적",
    what: "추적은 프레임마다 따로 찾은 물체를 같은 물체끼리 이어, 번호(ID)를 붙여 계속 따라가는 것이다. 칼만 필터는 지금까지의 위치와 속도로 다음 위치를 예측하고, CamShift는 물체의 색 분포(히스토그램)로 실제 위치를 찾는다.",
    how: "물체마다 칼만 필터로 이번 프레임의 위치를 예측하고, 그 근처에서 CamShift로 물체 색과 움직임이 겹치는 곳을 찾아 위치를 고친다. 그다음 ②의 덩어리 중 가장 가까운 것과 짝지어 상자와 ID를 이어 가고, 짝이 없는 새 덩어리에는 새 ID를 준다. 12프레임 넘게 못 찾으면 그 ID는 끝낸다.",
    limit: "화면 가장자리에 걸친 물체는 보이는 부분만큼 중심이 어긋나고, 물체끼리 붙으면 상자 하나로 묶일 수 있다.",
  },
  {
    key: "result", title: "속도색 잔상",
    what: "움직인 물체의 모양을 일정한 간격으로 겹쳐 찍어, 지나간 길과 속도를 한 장의 그림으로 남기는 시각화다. 여러 번 노출한 사진과 비슷하다.",
    how: "6프레임마다 ②의 실루엣을 ③의 속도 색으로 검은 화면에 찍고, 찍힌 그림은 매 프레임 조금씩 어두워진다. 그래서 최근 위치는 선명하고 지나간 자리는 꼬리처럼 흐려진다. 물체 위의 ID와 px/s 글자는 ④ 추적에서 온 값이다.",
    limit: "물체가 끊임없이 지나가면 잔상이 빽빽해진다. 빨강이 되는 속도는 아래 막대로 바꿀 수 있다.",
  },
];

const $ = (id) => document.getElementById(id);
const ui = {
  file: $("file"), name: $("video-name"), msg: $("stage-msg"),
  steps: [...document.querySelectorAll(".step")], outNum: $("out-num"), outTitle: $("out-title"),
  what: $("step-what"), how: $("step-how"), limit: $("step-limit"),
  video: $("source"), out: $("out"), still: $("still"), save: $("save"), work: $("work"),
  play: $("play"), restart: $("restart"), clock: $("clock"), bar: $("bar"), seek: $("seek"), thumb: $("thumb"),
  size: $("size"), shadow: $("shadow"), vmax: $("vmax"), vmaxLabel: $("vmax-label"),
};
const state = {
  cv: false, url: null, fps: 30, frames: 0, k: 0, W: 0, H: 0,
  running: false, mt: null, last: null, step: 4, token: 0, until: 0,
};

function showMsg(text) {
  ui.msg.textContent = text;
  ui.msg.hidden = !text;
}

// ---------- 처리 워커 (OpenCV.js 는 worker.js 안에서 불러옴 → 화면 스레드는 멈추지 않음) ----------
const worker = new Worker("worker.js");
let pending = null;   // 지금 기다리는 응답 { type, resolve, reject }
let cvReadyResolve;
const cvReady = new Promise((r) => { cvReadyResolve = r; });
worker.onmessage = (e) => {
  const m = e.data;
  if (m.type === "cv-ready") {
    state.cv = true;
    cvReadyResolve();
    showMsg(state.url ? "" : "\"내 영상 고르기\"로 영상을 고르거나 이 창에 끌어다 놓으세요");
    updateButtons();
  } else if (m.type === "error") {
    showMsg(`${m.message}. 새로고침해 보세요.`);
    if (pending) { pending.reject(new Error(m.message)); pending = null; }
  } else if (pending && pending.type === m.type) {
    const p = pending;
    pending = null;
    p.resolve(m);
  }
};
worker.onerror = (e) => showMsg(`처리 워커를 시작하지 못했습니다 (${e.message}). 새로고침해 보세요.`);
/** 워커에 메시지를 보내고 그 응답(type)을 기다림 */
function ask(msg, replyType, transfer = []) {
  return new Promise((resolve, reject) => {
    pending = { type: replyType, resolve, reject };
    worker.postMessage(msg, transfer);
  });
}

// ---------- 영상 열기 ----------
function waitEvent(el, ev, ms = 5000) {
  return new Promise((resolve, reject) => {
    const ok = () => { clearTimeout(t); resolve(); };
    const t = setTimeout(() => { el.removeEventListener(ev, ok); reject(new Error(`${ev} 시간 초과`)); }, ms);
    el.addEventListener(ev, ok, { once: true });
  });
}

/** 잠깐 재생하며 프레임이 바뀌는 간격을 재서 fps 추정 (브라우저는 fps를 알려 주지 않음). 못 재면 30 */
async function estimateFps(v) {
  if (!("requestVideoFrameCallback" in HTMLVideoElement.prototype)) return 30;
  const times = [];
  await new Promise((resolve) => {
    const done = setTimeout(resolve, 1500);
    const cb = (_, meta) => {
      times.push(meta.mediaTime);
      if (times.length >= 12) { clearTimeout(done); resolve(); } else v.requestVideoFrameCallback(cb);
    };
    v.requestVideoFrameCallback(cb);
    v.play().catch(resolve);
  });
  v.pause();
  const d = times.slice(1).map((t, i) => t - times[i]).filter((x) => x > 0.001).sort((a, b) => a - b);
  if (!d.length) return 30;
  const fps = 1 / d[Math.floor(d.length / 2)];
  return Math.min(120, Math.max(5, Math.round(fps * 100) / 100));
}

async function openVideo(url, name) {
  pause();
  const token = ++state.token;
  if (state.url && state.url.startsWith("blob:")) URL.revokeObjectURL(state.url);
  state.url = url;
  state.frames = 0;
  ui.name.textContent = name;
  showMsg("영상을 여는 중입니다");
  updateButtons();
  const v = ui.video;
  v.src = url;
  try {
    await waitEvent(v, "loadeddata", 15000);
  } catch {
    if (token === state.token) showMsg("이 영상을 열 수 없습니다. mp4(H.264)나 webm 영상을 써 보세요.");
    return;
  }
  if (token !== state.token) return;
  state.fps = await estimateFps(v);
  if (token !== state.token) return;
  state.frames = Math.max(1, Math.floor(v.duration * state.fps));
  resetProcessing();
  await seekFrame(0).catch(() => {});
  showMsg(state.cv ? "" : "OpenCV를 불러오는 중입니다 (약 10MB, 처음 한 번)");
  ui.name.textContent = `${name} — ${v.videoWidth}×${v.videoHeight}, ${state.fps} fps, ${state.frames}프레임`;
  updateButtons();
}

ui.file.addEventListener("change", () => {
  const f = ui.file.files[0];
  if (f) openVideo(URL.createObjectURL(f), f.name);
});
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => {
  e.preventDefault();
  const f = [...(e.dataTransfer?.files || [])].find((x) => x.type.startsWith("video/"));
  if (f) openVideo(URL.createObjectURL(f), f.name);
});

// ---------- 처리 ----------
function procSize() {
  const v = ui.video, want = Number(ui.size.value);
  const W = Math.min(want, v.videoWidth) & ~1;
  return [W, Math.round((W * v.videoHeight) / v.videoWidth) & ~1];
}

function resetProcessing() {
  state.running = false;
  state.token += 1;   // 처리 중이던 반복이 늦게 온 결과로 프레임 번호를 올리지 않게
  if (state.mt) worker.postMessage({ type: "reset" });
  state.mt = null;
  state.last = null;
  state.k = 0;
  ui.out.getContext("2d").clearRect(0, 0, ui.out.width, ui.out.height);
  ui.still.getContext("2d").clearRect(0, 0, ui.still.width, ui.still.height);
  ui.save.disabled = true;
  renderInfo();
  updateClock();
  updateButtons();
}

async function makeProcessor() {
  const [W, H] = procSize();
  state.W = W; state.H = H;
  for (const c of [ui.out, ui.still, ui.work]) { c.width = W; c.height = H; }
  await ask({ type: "init", W, H, fps: state.fps,
              cfg: { shadow_removal: ui.shadow.checked, vmax: Number(ui.vmax.value) } }, "ready");
  state.mt = true;   // 워커 안에 처리기가 있음
}

async function seekFrame(k) {
  const v = ui.video;
  const t = Math.min((k + 0.5) / state.fps, Math.max(0, v.duration - 0.001));
  if (Math.abs(v.currentTime - t) < 1e-4 && v.readyState >= 2) return;
  v.currentTime = t;
  await waitEvent(v, "seeked", 5000);
}

async function run() {
  if (!state.cv || !state.url || state.running || !state.frames) return;
  if (state.k >= state.frames) resetProcessing();
  state.running = true;
  while (seeking) await new Promise((r) => setTimeout(r, 20));   // 막대를 끌어 옮기는 중이면 끝날 때까지
  if (!state.mt) {
    try { await makeProcessor(); } catch { state.running = false; updateButtons(); return; }
  }
  updateButtons();
  const token = state.token, ctx = ui.work.getContext("2d", { willReadFrequently: true });
  while (state.running && token === state.token && state.k < state.frames && !(state.until && state.k >= state.until)) {
    try {
      await seekFrame(state.k);
    } catch {
      state.frames = state.k;   // 영상 끝 근처에서 이동이 안 되면 거기까지
      break;
    }
    if (!state.running || token !== state.token) break;
    ctx.drawImage(ui.video, 0, 0, state.W, state.H);
    const image = ctx.getImageData(0, 0, state.W, state.H);
    const last = state.k + 1 >= state.frames || (state.until && state.k + 1 >= state.until);
    let reply;
    try {
      reply = await ask({ type: "frame", image, withAfterimage: (state.k + 1) % 5 === 0 || last }, "result", [image.data.buffer]);
    } catch {
      break;
    }
    if (token !== state.token) break;
    const out = reply.out;
    state.last = out;
    state.k += 1;
    render();
    if (out.afterimage) drawStill(out.afterimage);
  }
  if (token === state.token) state.running = false;
  updateButtons();
  updateClock();
}

function pause() {
  state.running = false;
  updateButtons();
}

// ---------- 화면 그리기 ----------
function toImageData(arr, W, H, isMask) {
  const img = new ImageData(W, H), d = img.data;
  for (let i = 0, n = W * H; i < n; i++) {
    if (isMask) { d[i * 4] = d[i * 4 + 1] = d[i * 4 + 2] = arr[i]; }
    else { d[i * 4] = arr[i * 3]; d[i * 4 + 1] = arr[i * 3 + 1]; d[i * 4 + 2] = arr[i * 3 + 2]; }
    d[i * 4 + 3] = 255;
  }
  return img;
}

function drawLabels(ctx, tracks, withSpeed) {
  const s = state.W / 640, font = Math.max(10, Math.round(15 * s));
  ctx.font = `700 ${font}px "IBM Plex Sans KR", system-ui, sans-serif`;
  ctx.lineWidth = Math.max(1, 2 * s);
  for (const t of tracks) {
    const b = t.box;
    ctx.strokeStyle = ctx.fillStyle = t.color;
    if (!withSpeed) ctx.strokeRect(b.x, b.y, b.width, b.height);
    const text = withSpeed ? `ID${t.id} ${Math.round(t.speed)}px/s` : `ID${t.id}`;
    ctx.fillText(text, withSpeed ? t.cx - ctx.measureText(text).width / 2 : b.x, Math.max(font, b.y - 4));
  }
}

function render() {
  const o = state.last;
  renderInfo();
  updateClock();
  if (!o) return;
  const ctx = ui.out.getContext("2d"), W = state.W, H = state.H;
  const key = STEPS[state.step].key;
  if (key === "input") {
    ctx.drawImage(ui.work, 0, 0);
    drawLabels(ctx, o.tracks, false);
  } else {
    ctx.putImageData(toImageData(o[key], W, H, key === "diff" || key === "bgsub"), 0, 0);
    if (key === "result") drawLabels(ctx, o.tracks, true);
  }
}

function drawStill(afterimage) {
  ui.still.getContext("2d").putImageData(toImageData(afterimage, state.W, state.H, false), 0, 0);
  ui.save.disabled = false;
}

function renderInfo() {
  const step = STEPS[state.step];
  ui.what.textContent = step.what;
  ui.how.textContent = step.how;
  ui.limit.textContent = `한계: ${step.limit}`;
}

function selectStep(i) {
  state.step = Math.max(0, Math.min(STEPS.length - 1, i));
  ui.steps.forEach((b, k) => b.setAttribute("aria-pressed", String(k === state.step)));
  ui.outNum.textContent = String(state.step + 1);
  ui.outTitle.textContent = STEPS[state.step].title;
  render();
}
ui.steps.forEach((b, k) => b.addEventListener("click", () => selectStep(k)));

function updateClock() {
  ui.clock.textContent = `${state.k} / ${state.frames} 프레임`;
  const p = `${state.frames ? (state.k / state.frames) * 100 : 0}%`;
  ui.bar.style.width = p;
  ui.thumb.style.left = p;
  ui.seek.setAttribute("aria-valuemax", String(state.frames));
  ui.seek.setAttribute("aria-valuenow", String(state.k));
  ui.seek.setAttribute("aria-disabled", String(!state.frames));
}

// ---------- 위치 옮기기 (진행 막대 끌기) ----------
// 배경(MOG2)·광류·추적은 앞 프레임에 이어서 계산하므로, 위치를 옮기면 처리 결과를 지우고 그 위치부터 새로 처리한다
let seekTarget = -1, seeking = false;
function jumpTo(k) {
  if (!state.frames) return;
  k = Math.max(0, Math.min(state.frames - 1, Math.round(k)));
  state.running = false;
  state.token += 1;   // 처리 중이던 반복을 끝냄
  if (state.mt) worker.postMessage({ type: "reset" });
  state.mt = null;
  state.last = null;
  ui.out.getContext("2d").clearRect(0, 0, ui.out.width, ui.out.height);
  ui.still.getContext("2d").clearRect(0, 0, ui.still.width, ui.still.height);
  ui.save.disabled = true;
  state.k = k;
  updateClock();
  updateButtons();
  seekTarget = k;
  if (seeking) return;   // 끄는 동안에는 마지막 위치만 따라감
  seeking = true;
  (async () => {
    while (seekTarget >= 0) {
      const t = seekTarget;
      seekTarget = -1;
      await seekFrame(t).catch(() => {});
    }
    seeking = false;
  })();
}
function frameAt(clientX) {
  const r = ui.seek.getBoundingClientRect();
  return (Math.max(0, Math.min(1, (clientX - r.left) / r.width))) * state.frames;
}
let dragging = false, resumeAfter = false;   // 처리 중에 끌었으면 놓을 때 그 위치부터 다시 처리
ui.seek.addEventListener("pointerdown", (e) => {
  if (!state.frames) return;
  dragging = true;
  resumeAfter = state.running;
  ui.seek.setPointerCapture(e.pointerId);
  jumpTo(frameAt(e.clientX));
});
ui.seek.addEventListener("pointermove", (e) => { if (dragging) jumpTo(frameAt(e.clientX)); });
for (const ev of ["pointerup", "pointercancel"]) {
  ui.seek.addEventListener(ev, () => {
    if (!dragging) return;
    dragging = false;
    if (resumeAfter) run();
  });
}
ui.seek.addEventListener("keydown", (e) => {   // ←/→ 1초, Home/End 처음/끝
  if (!state.frames) return;
  const step = Math.max(1, Math.round(state.fps));
  const to = { ArrowLeft: state.k - step, ArrowRight: state.k + step, Home: 0, End: state.frames - 1 }[e.key];
  if (to === undefined) return;
  e.preventDefault();
  e.stopPropagation();
  const wasRunning = state.running;
  jumpTo(to);
  if (wasRunning) run();
});

function updateButtons() {
  const ready = state.cv && state.url && state.frames > 0;
  ui.play.disabled = !ready;
  ui.restart.disabled = !ready || state.k === 0;
  ui.play.classList.toggle("is-playing", state.running);
  ui.play.setAttribute("aria-label", state.running ? "처리 멈춤" : "처리 시작");
}

// ---------- 조작 ----------
ui.play.addEventListener("click", () => (state.running ? pause() : run()));
ui.restart.addEventListener("click", () => { resetProcessing(); seekFrame(0).catch(() => {}); });
for (const el of [ui.size, ui.shadow]) {
  el.addEventListener("change", () => {   // 크기·그림자 설정이 바뀌면 처음부터 다시
    if (state.mt) {
      resetProcessing();
      showMsg("설정이 바뀌어 처음부터 다시 처리합니다. ▶를 누르세요.");
      setTimeout(() => showMsg(""), 2500);
    }
  });
}
ui.vmax.addEventListener("input", () => {   // 빨강 기준 속도는 처리 중에도 바뀜 (다음 프레임부터)
  ui.vmaxLabel.textContent = ui.vmax.value;
  if (state.mt) worker.postMessage({ type: "set", cfg: { vmax: Number(ui.vmax.value) } });
});
ui.save.addEventListener("click", () => {
  ui.still.toBlob((blob) => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "motiontrace-잔상.png";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });
});
document.addEventListener("keydown", (e) => {
  if (e.altKey || e.ctrlKey || e.metaKey || e.target.matches("input, select")) return;
  if (e.code === "Space") { e.preventDefault(); if (!ui.play.disabled) ui.play.click(); }
  else if (/^[1-5]$/.test(e.key)) selectStep(Number(e.key) - 1);
});

selectStep(4);
updateButtons();

// 주소로 단계 지정 (발표·확인용): ?step=1~5, &until=프레임
{
  const qp = new URLSearchParams(location.search);
  const st = Number(qp.get("step"));
  state.until = Number(qp.get("until")) || 0;   // 이 프레임까지 처리하고 멈춤
  if (st >= 1 && st <= 5) selectStep(st - 1);
}
