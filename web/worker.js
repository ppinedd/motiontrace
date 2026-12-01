// 처리 전용 웹 워커: OpenCV.js 와 motiontrace.js 를 화면과 다른 스레드에서 돌린다.
// (화면 스레드에서 OpenCV.js 를 초기화하면 Chrome 이 멈추는 경우가 있었음 + 처리 중에도 화면이 잘 반응하게)
// 메시지: init {W,H,fps,cfg} → ready / frame {image: ImageData} → result {out} / set {vmax} / reset / afterimage
"use strict";
importScripts("lib/opencv.js", "motiontrace.js");

let mt = null;

function waitForCV() {
  return new Promise((resolve, reject) => {
    const t0 = Date.now();
    (function poll() {
      const c = self.cv;
      if (c && c.Mat && c.BackgroundSubtractorMOG2) return resolve();
      if (c instanceof Promise) { c.then((m) => { self.cv = m; poll(); }, reject); return; }
      if (Date.now() - t0 > 120000) return reject(new Error("시간 초과"));
      setTimeout(poll, 50);
    })();
  });
}

const cvReady = waitForCV().then(
  () => self.postMessage({ type: "cv-ready" }),
  (e) => self.postMessage({ type: "error", message: `OpenCV를 불러오지 못했습니다 (${e.message})` }));

self.onmessage = async (e) => {
  const m = e.data;
  await cvReady;
  try {
    if (m.type === "init") {
      if (mt) mt.delete();
      mt = new MT.MotionTrace(m.W, m.H, m.fps, m.cfg);
      self.postMessage({ type: "ready" });
    } else if (m.type === "frame") {
      const t0 = performance.now();
      const mat = cv.matFromImageData(m.image);
      const out = mt.process(mat);
      mat.delete();
      out.ms = performance.now() - t0;
      if (m.withAfterimage) out.afterimage = mt.afterimage();
      const bufs = [out.diff.buffer, out.bgsub.buffer, out.flow.buffer, out.result.buffer];
      if (out.afterimage) bufs.push(out.afterimage.buffer);
      self.postMessage({ type: "result", out }, bufs);
    } else if (m.type === "set") {
      if (mt) Object.assign(mt.cfg, m.cfg);
    } else if (m.type === "reset") {
      if (mt) mt.delete();
      mt = null;
    }
  } catch (err) {
    self.postMessage({ type: "error", message: `처리 중 오류: ${err.message || err}` });
  }
};
