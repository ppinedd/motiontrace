// MotionTrace 브라우저 버전 — motiontrace/pipeline.py 를 OpenCV.js 로 옮긴 것 (같은 순서·같은 매개변수)
// 프레임 1장을 넣으면 5개 결과(① 프레임 차분 ② 배경 차분 ③ 광류 속도 ④ 추적 ⑤ 속도색 잔상)를 돌려준다.
// OpenCV.js 에 없는 것: 칼만 필터(→ 아래 Kalman, OpenCV 와 같은 식), JET 컬러맵(→ jetLUT), MOG2 그림자 기준 변경(기본 0.5 사용)
"use strict";

const MT = (() => {
  // 기본 설정 = pipeline.Config 기본값 + 실제 도로 영상(CDnet highway) 실험으로 고른 값 (examples.json 의 highway config)
  // 크기 값(커널·면적·거리)은 가로 960px 기준 → 처리 영상 가로에 비례해 바꿈 (pipeline.Scaled 와 같은 계산)
  const DEFAULTS = {
    diff_threshold: 20,     // 프레임 차분 임계값
    mog_history: 300,       // MOG2 학습 프레임 수
    mog_var_threshold: 32,  // MOG2 분산 임계값 (highway: 16 → 32, 잡음·나뭇잎을 덜 잡음)
    pre_blur: 5,            // MOG2 전 가우시안 흐림 (highway: 압축 잡음 줄이기)
    shadow_removal: false,  // 그림자(127) 제거 (highway: 어두운 차체까지 지워서 끔)
    vmax: 180,              // 이 속도(px/s) 이상이면 빨강
    stamp_every: 6,         // 잔상을 찍는 프레임 간격
    trail_decay: 0.985,     // 잔상이 프레임마다 흐려지는 비율
    flow_scale: 0.5,        // 광류 계산 해상도 배율
    max_lost: 12,           // 이 프레임 수 넘게 놓치면 트랙 종료
    ref_width: 960,         // 크기 값의 기준 가로(px)
    open_ksize: 9,          // 열림 커널 (작은 점 잡음 제거)
    close_ksize: 7,         // 닫힘 커널 (틈 메우기)
    close_iter: 2,
    fill_holes: true,       // 덩어리 바깥 윤곽 안을 채움
    min_area: 600,          // 최종 마스크에 남길 최소 면적(px)
    merge_ksize: 13,        // 추적·물체별 속도에서 조각을 한 물체로 묶는 닫힘 (highway: 25 → 13)
    det_min_area: 700,      // 추적할 덩어리 최소 면적(px)
    gate_px: 90,            // 트랙-검출 매칭 거리
    dup_px: 45,             // 이보다 가까운 두 트랙은 하나만 남김
    new_track_margin: 20,   // 기존 트랙 상자 근처의 검출로는 새 트랙을 만들지 않음
    cam_min_px: 50,         // CamShift 를 믿을 최소 역투영 픽셀 수
  };

  const odd = (n) => { n = Math.max(1, Math.round(n)); return n % 2 ? n : n + 1; };
  const ellipse = (k) => cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(k, k));
  const anchor = () => new cv.Point(-1, -1);
  const morph = (src, dst, op, k, iter = 1) =>
    cv.morphologyEx(src, dst, op, k, anchor(), iter, cv.BORDER_CONSTANT, cv.morphologyDefaultBorderValue());
  const dilate = (src, dst, k, iter = 1) =>
    cv.dilate(src, dst, k, anchor(), iter, cv.BORDER_CONSTANT, cv.morphologyDefaultBorderValue());
  const del = (...ms) => ms.forEach((m) => m && !m.isDeleted() && m.delete());

  // OpenCV COLORMAP_JET 근사: 0(진한 파랑) → 255(진한 빨강), [r,g,b]
  const jetLUT = (() => {
    const t = new Uint8Array(256 * 3), c = (v) => Math.round(255 * Math.min(1, Math.max(0, v)));
    for (let i = 0; i < 256; i++) {
      const x = i / 255;
      t[i * 3] = c(1.5 - Math.abs(4 * x - 3));
      t[i * 3 + 1] = c(1.5 - Math.abs(4 * x - 2));
      t[i * 3 + 2] = c(1.5 - Math.abs(4 * x - 1));
    }
    return t;
  })();

  /** 크기 값을 처리 영상 가로에 맞춘 것 (pipeline.Scaled) */
  class Scaled {
    constructor(cfg, width) {
      const s = cfg.ref_width ? width / cfg.ref_width : 1;
      this.s = s;
      this.kOpen = ellipse(odd(cfg.open_ksize * s));
      this.kClose = ellipse(odd(cfg.close_ksize * s));
      this.kMerge = ellipse(odd(cfg.merge_ksize * s));
      this.kRing = ellipse(odd(7 * s));
      this.k3 = ellipse(3);
      this.minArea = cfg.min_area * s * s;
      this.detMinArea = cfg.det_min_area * s * s;
      this.gate = cfg.gate_px * s;
      this.dup = cfg.dup_px * s;
      this.margin = cfg.new_track_margin * s;
      this.camMin = cfg.cam_min_px * s * s;
    }
    delete() { del(this.kOpen, this.kClose, this.kMerge, this.kRing, this.k3); }
  }

  /** 열림 → 닫힘 → 작은 덩어리 제거 (pipeline.clean_mask) */
  function cleanMask(mask, p, cfg) {
    const m = new cv.Mat();
    morph(mask, m, cv.MORPH_OPEN, p.kOpen);
    morph(m, m, cv.MORPH_CLOSE, p.kClose, cfg.close_iter);
    const out = cv.Mat.zeros(m.rows, m.cols, cv.CV_8UC1);
    if (cfg.fill_holes) {
      const cnts = new cv.MatVector(), hier = new cv.Mat(), keep = new cv.MatVector();
      cv.findContours(m, cnts, hier, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
      for (let i = 0; i < cnts.size(); i++) {
        const c = cnts.get(i);
        if (cv.contourArea(c) >= p.minArea) keep.push_back(c);
        c.delete();
      }
      if (keep.size()) cv.drawContours(out, keep, -1, new cv.Scalar(255), -1);
      del(cnts, hier, keep);
    } else {
      const lab = new cv.Mat(), stats = new cv.Mat(), cent = new cv.Mat();
      const n = cv.connectedComponentsWithStats(m, lab, stats, cent, 8, cv.CV_32S);
      const ok = new Uint8Array(n);
      for (let k = 1; k < n; k++) ok[k] = stats.intAt(k, cv.CC_STAT_AREA) >= p.minArea ? 255 : 0;
      const L = lab.data32S, o = out.data;
      for (let i = 0; i < L.length; i++) o[i] = ok[L[i]];
      del(lab, stats, cent);
    }
    m.delete();
    return out;
  }

  /** 칼만 필터 (등속 모델, 상태 [x, y, vx, vy], 측정 [x, y]) — cv2.KalmanFilter 와 같은 식·같은 초기값 */
  class Kalman {
    constructor(x, y) {
      this.x = [x, y, 0, 0];
      this.P = [[100, 0, 0, 0], [0, 100, 0, 0], [0, 0, 100, 0], [0, 0, 0, 100]];
      this.Q = [1, 1, 4, 4];   // 과정 잡음 (대각)
      this.R = 4;              // 측정 잡음 (대각)
    }
    predict() {   // x = F x, P = F P Fᵀ + Q  (OpenCV 처럼 예측값을 사후값으로도 둠)
      const [x, y, vx, vy] = this.x;
      this.x = [x + vx, y + vy, vx, vy];
      const P = this.P, FP = [0, 1, 2, 3].map((i) => (i < 2 ? P[i].map((v, j) => v + P[i + 2][j]) : P[i].slice()));
      const FPFt = FP.map((r) => [r[0] + r[2], r[1] + r[3], r[2], r[3]]);
      this.P = FPFt.map((r, i) => r.map((v, j) => v + (i === j ? this.Q[i] : 0)));
      return [this.x[0], this.x[1]];
    }
    correct(zx, zy) {   // K = P Hᵀ (H P Hᵀ + R)⁻¹, x += K (z − H x), P = (I − K H) P
      const P = this.P;
      const a = P[0][0] + this.R, b = P[0][1], c = P[1][0], d = P[1][1] + this.R, det = a * d - b * c;
      const Si = [[d / det, -b / det], [-c / det, a / det]];
      const K = P.map((r) => [r[0] * Si[0][0] + r[1] * Si[1][0], r[0] * Si[0][1] + r[1] * Si[1][1]]);
      const yx = zx - this.x[0], yy = zy - this.x[1];
      this.x = this.x.map((v, i) => v + K[i][0] * yx + K[i][1] * yy);
      this.P = P.map((r, i) => r.map((v, j) => v - K[i][0] * P[0][j] - K[i][1] * P[1][j]));
    }
  }

  const PALETTE = ["#50c8ff", "#8cff78", "#ff78ff", "#ffdc5a", "#ffc8c8"];   // pipeline.PALETTE (BGR → RGB)

  class Track {
    constructor(id, hsv, mask, rect, fps) {
      this.id = id; this.lost = 0; this.age = 0; this.fps = fps;
      this.win = { ...rect };
      // 색 히스토그램: 상자 안의 움직임 픽셀 중 채도·밝기가 충분한 것의 색상(H)
      const roi = cv.Mat.zeros(mask.rows, mask.cols, cv.CV_8UC1);
      const W = mask.cols, md = mask.data, rd = roi.data, hd = hsv.data;
      for (let y = rect.y; y < rect.y + rect.height; y++) {
        for (let x = rect.x; x < rect.x + rect.width; x++) {
          const i = y * W + x;
          if (md[i] && hd[i * 3 + 1] >= 50 && hd[i * 3 + 2] >= 30) rd[i] = 255;
        }
      }
      this.hist = new cv.Mat();
      const vec = new cv.MatVector();
      vec.push_back(hsv);
      cv.calcHist(vec, [0], roi, this.hist, [32], [0, 180], false);
      cv.normalize(this.hist, this.hist, 0, 255, cv.NORM_MINMAX);
      del(vec, roi);
      this.kf = new Kalman(rect.x + rect.width / 2, rect.y + rect.height / 2);
      this.center = [rect.x + rect.width / 2, rect.y + rect.height / 2];
      this.velocity = 0;
    }
    get color() { return PALETTE[(this.id - 1) % PALETTE.length]; }
    predict() {
      const [px, py] = this.kf.predict();
      this.win = { x: Math.trunc(px - this.win.width / 2), y: Math.trunc(py - this.win.height / 2),
                   width: this.win.width, height: this.win.height };
      return [px, py];
    }
    camshift(hsv, motion, minPx) {
      const H = motion.rows, W = motion.cols;
      let { x, y, width: w, height: h } = this.win;
      if (w < 5 || h < 5) return null;
      x = Math.max(0, Math.min(x, W - w - 1));
      y = Math.max(0, Math.min(y, H - h - 1));
      if (x + w > W || y + h > H) return null;
      const bp = new cv.Mat(), vec = new cv.MatVector();
      vec.push_back(hsv);
      cv.calcBackProject(vec, [0], this.hist, bp, [0, 180], 1);
      cv.bitwise_and(bp, motion, bp);
      let sum = 0;
      const d = bp.data;
      for (let yy = y; yy < y + h; yy++) for (let xx = x; xx < x + w; xx++) sum += d[yy * W + xx];
      let out = null;
      if (sum >= 255 * minPx) {
        const crit = new cv.TermCriteria(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 10, 1);
        const [box] = cv.CamShift(bp, new cv.Rect(x, y, w, h), crit);
        out = [box.center.x, box.center.y];
      }
      del(bp, vec);
      return out;
    }
    update(meas, rect) {
      this.age += 1;
      if (!meas) {
        this.lost += 1;
      } else {
        this.lost = 0;
        this.kf.correct(meas[0], meas[1]);
        if (rect) this.win = { x: Math.trunc(meas[0] - rect.width / 2), y: Math.trunc(meas[1] - rect.height / 2),
                               width: rect.width, height: rect.height };
      }
      const s = this.kf.x;
      this.center = [s[0], s[1]];
      this.velocity = Math.hypot(s[2], s[3]) * this.fps;
    }
    delete() { del(this.hist); }
  }

  /** 칼만 예측 → CamShift 보정 → 가장 가까운 검출 덩어리와 매칭 (pipeline.Tracker) */
  class Tracker {
    constructor(cfg, fps, p) { this.cfg = cfg; this.fps = fps; this.p = p; this.tracks = []; this.nextId = 1; }
    step(hsv, mask) {
      const p = this.p;
      const merged = new cv.Mat();
      morph(mask, merged, cv.MORPH_CLOSE, p.kMerge);
      const cnts = new cv.MatVector(), hier = new cv.Mat();
      cv.findContours(merged, cnts, hier, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
      const dets = [];
      for (let i = 0; i < cnts.size(); i++) {
        const c = cnts.get(i);
        if (cv.contourArea(c) >= p.detMinArea) {
          const m = cv.moments(c, false), r = cv.boundingRect(c);
          dets.push({ rect: { x: r.x, y: r.y, width: r.width, height: r.height }, c: [m.m10 / m.m00, m.m01 / m.m00] });
        }
        c.delete();
      }
      del(merged, cnts, hier);
      const motion = new cv.Mat();
      dilate(mask, motion, p.kRing, 2);
      const used = new Set();
      for (const tr of this.tracks) {
        const pred = tr.predict();
        const cs = tr.camshift(hsv, motion, p.camMin);
        const ref = cs || pred;
        let best = -1, bd = p.gate;
        dets.forEach((d, k) => {
          const dist = Math.hypot(d.c[0] - ref[0], d.c[1] - ref[1]);
          if (!used.has(k) && dist < bd) { best = k; bd = dist; }
        });
        if (best >= 0) { used.add(best); tr.update(dets[best].c, dets[best].rect); }
        else if (cs) tr.update(cs);
        else tr.update(null);
      }
      motion.delete();
      const g = p.margin;
      dets.forEach((d, k) => {
        if (used.has(k) || this.tracks.some((t) => t.win.x - g < d.c[0] && d.c[0] < t.win.x + t.win.width + g &&
                                                   t.win.y - g < d.c[1] && d.c[1] < t.win.y + t.win.height + g)) return;
        this.tracks.push(new Track(this.nextId++, hsv, mask, d.rect, this.fps));
      });
      const drop = new Set();   // 중복 트랙 제거 (오래된 쪽을 남김)
      for (const a of this.tracks) {
        for (const b of this.tracks) {
          if (a !== b && a.age >= b.age && !drop.has(a) &&
              Math.hypot(a.center[0] - b.center[0], a.center[1] - b.center[1]) < p.dup) drop.add(b);
        }
      }
      const alive = [];
      for (const t of this.tracks) {
        if (!drop.has(t) && t.lost <= this.cfg.max_lost) alive.push(t);
        else t.delete();
      }
      this.tracks = alive;
    }
    active() { return this.tracks.filter((t) => t.lost === 0 && t.age > 3); }
    delete() { this.tracks.forEach((t) => t.delete()); this.tracks = []; }
  }

  /** 메인 처리기: process(RGBA Mat) → 5개 결과 (pipeline.MotionTrace) */
  class MotionTrace {
    constructor(width, height, fps, cfg = {}) {
      this.cfg = { ...DEFAULTS, ...cfg };
      this.W = width; this.H = height; this.fps = fps;
      this.p = new Scaled(this.cfg, width);
      this.mog = new cv.BackgroundSubtractorMOG2(this.cfg.mog_history, this.cfg.mog_var_threshold, true);
      this.tracker = new Tracker(this.cfg, fps, this.p);
      this.trail = new Float32Array(width * height * 3);
      this.prevGray = null;
      this.i = 0;
      this.trackIds = new Set();
    }

    // ① 프레임 차분 + ② 배경 차분·후처리
    segment(rgb, gray) {
      const c = this.cfg;
      const a = new cv.Mat(), b = new cv.Mat(), diff = new cv.Mat();
      cv.GaussianBlur(gray, a, new cv.Size(5, 5), 0);
      cv.GaussianBlur(this.prevGray || gray, b, new cv.Size(5, 5), 0);
      cv.absdiff(a, b, diff);
      cv.threshold(diff, diff, c.diff_threshold, 255, cv.THRESH_BINARY);
      let src = rgb;
      const blurred = new cv.Mat();
      if (c.pre_blur > 1) { cv.GaussianBlur(rgb, blurred, new cv.Size(odd(c.pre_blur), odd(c.pre_blur)), 0); src = blurred; }
      const fg = new cv.Mat();
      this.mog.apply(src, fg, -1);
      cv.threshold(fg, fg, c.shadow_removal ? 254 : 0, 255, cv.THRESH_BINARY);   // 127 = 그림자
      const final = cleanMask(fg, this.p, c);
      del(a, b, blurred, fg);
      return { diff, final };
    }

    // ③ 광류: Farneback 벡터(px/s) → 덩어리마다 벡터 평균의 길이 = 그 물체의 속도
    flowSpeed(gray, mask) {
      const W = this.W, H = this.H, speed = new Float32Array(W * H), objects = [];
      if (!this.prevGray) return { speed, objects };
      const s = this.cfg.flow_scale, size = new cv.Size(Math.trunc(W * s), Math.trunc(H * s));
      const p0 = new cv.Mat(), p1 = new cv.Mat(), f = new cv.Mat(), fu = new cv.Mat();
      cv.resize(this.prevGray, p0, size);
      cv.resize(gray, p1, size);
      cv.calcOpticalFlowFarneback(p0, p1, f, 0.5, 3, 15, 3, 5, 1.2, 0);
      cv.resize(f, fu, new cv.Size(W, H));
      const flow = fu.data32F, k = this.fps / s;
      const merged = new cv.Mat(), lab = new cv.Mat();
      morph(mask, merged, cv.MORPH_CLOSE, this.p.kMerge);
      const n = cv.connectedComponents(merged, lab, 8, cv.CV_32S);
      const L = lab.data32S, md = mask.data;
      const cnt = new Float64Array(n), vx = new Float64Array(n), vy = new Float64Array(n);
      for (let i = 0; i < L.length; i++) {
        if (md[i]) { const l = L[i]; cnt[l]++; vx[l] += flow[i * 2]; vy[l] += flow[i * 2 + 1]; }
      }
      const obj = new Float32Array(n);
      for (let l = 1; l < n; l++) {
        obj[l] = (Math.hypot(vx[l], vy[l]) / Math.max(cnt[l], 1)) * k;
        if (cnt[l] > 0) objects.push({ speed: obj[l], area: cnt[l] });
      }
      const sm = new cv.Mat(H, W, cv.CV_32F);
      const sd = sm.data32F;
      for (let i = 0; i < L.length; i++) sd[i] = obj[L[i]];
      dilate(sm, sm, this.p.kRing);   // 광류 칸의 테두리도 같은 색으로
      speed.set(sm.data32F);
      del(p0, p1, f, fu, merged, lab, sm);
      return { speed, objects };
    }

    /** RGBA Mat 1장 → { diff, bgsub(마스크), flow·result(RGB), tracks, stats } */
    process(rgba) {
      const cfg = this.cfg, W = this.W, H = this.H, N = W * H;
      const rgb = new cv.Mat(), gray = new cv.Mat(), hsv = new cv.Mat();
      cv.cvtColor(rgba, rgb, cv.COLOR_RGBA2RGB);
      cv.cvtColor(rgb, gray, cv.COLOR_RGB2GRAY);
      cv.cvtColor(rgb, hsv, cv.COLOR_RGB2HSV);
      const { diff, final } = this.segment(rgb, gray);
      const { speed, objects } = this.flowSpeed(gray, final);
      del(this.prevGray);
      this.prevGray = gray;
      this.tracker.step(hsv, final);

      // ⑤ 잔상: stamp_every 프레임마다 실루엣을 속도색으로 찍고, 전체를 trail_decay 배로 흐리게
      const color = new Uint8Array(N * 3), lut = jetLUT, v = 255 / cfg.vmax;
      for (let i = 0; i < N; i++) {
        const c = Math.min(255, Math.max(0, Math.trunc(speed[i] * v))) * 3;
        color[i * 3] = lut[c]; color[i * 3 + 1] = lut[c + 1]; color[i * 3 + 2] = lut[c + 2];
      }
      const fd = final.data, tr = this.trail, decay = cfg.trail_decay;
      for (let i = 0; i < tr.length; i++) tr[i] *= decay;
      if (this.i >= 3 && this.i % cfg.stamp_every === 0) {
        const edge = new cv.Mat();
        morph(final, edge, cv.MORPH_GRADIENT, this.p.k3);
        const ed = edge.data;
        for (let i = 0; i < N; i++) {
          if (fd[i]) for (let ch = 0; ch < 3; ch++) tr[i * 3 + ch] = tr[i * 3 + ch] * 0.25 + color[i * 3 + ch] * 0.75;
          if (ed[i]) for (let ch = 0; ch < 3; ch++) tr[i * 3 + ch] = Math.min(color[i * 3 + ch] * 1.25 + 40, 255);
        }
        edge.delete();
      }
      const result = new Uint8Array(N * 3);
      for (let i = 0; i < N; i++) {
        for (let ch = 0; ch < 3; ch++) result[i * 3 + ch] = fd[i] ? color[i * 3 + ch] : tr[i * 3 + ch];
      }
      // ③ 광류 화면: 마스크를 조금 넓힌 칸만 속도색
      const ring = new cv.Mat();
      dilate(final, ring, this.p.kRing);
      const rd = ring.data, flowRGB = new Uint8Array(N * 3);
      for (let i = 0; i < N; i++) if (rd[i]) { flowRGB[i * 3] = color[i * 3]; flowRGB[i * 3 + 1] = color[i * 3 + 1]; flowRGB[i * 3 + 2] = color[i * 3 + 2]; }
      ring.delete();

      const tracks = this.tracker.active().map((t) => {
        this.trackIds.add(t.id);
        return { id: t.id, cx: t.center[0], cy: t.center[1], speed: t.velocity, box: { ...t.win }, color: t.color };
      });
      let diffPx = 0, finalPx = 0;
      const dd = diff.data;
      for (let i = 0; i < N; i++) { if (dd[i]) diffPx++; if (fd[i]) finalPx++; }
      const out = {
        diff: dd.slice(), bgsub: fd.slice(), flow: flowRGB, result, tracks, objects,
        stats: { frame: this.i, diffRatio: diffPx / N, finalRatio: finalPx / N, tracksMade: this.trackIds.size },
      };
      del(rgb, hsv, diff, final);
      this.i += 1;
      return out;
    }

    /** 마지막 잔상 (RGB) */
    afterimage() { return Uint8Array.from(this.trail, (x) => Math.min(255, x)); }

    delete() { del(this.prevGray, this.mog); this.tracker.delete(); this.p.delete(); }
  }

  return { MotionTrace, DEFAULTS, jetLUT };
})();
