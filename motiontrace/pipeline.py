"""
MotionTrace 핵심 처리 파이프라인 (웹·CLI 공용, 화면 텍스트 없음)

프레임 1장을 넣으면 5개 패널을 돌려줌:
  input   : 입력 영상 + 추적 박스(칼만 필터 + CamShift)
  result  : 검은 배경 위 속도색 잔상
  diff    : 프레임 차분 마스크
  bgsub   : 배경 차분(MOG2) + 그림자 제거 + 모폴로지 + 면적 필터 마스크
  flow    : 광류(Farneback) 속도 색 (마스크 안에서만, 기본은 물체마다 벡터 평균 → 물체 하나 = 한 색)
"""
from dataclasses import dataclass, field
import numpy as np
import cv2

K3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
K7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
K25 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))


@dataclass
class Config:
    diff_threshold: int = 20          # 프레임 차분 임계값
    mog_history: int = 300            # MOG2 학습 프레임 수
    mog_var_threshold: float = 16     # MOG2 분산 임계값 (높일수록 둔감 → 잡음·흔들리는 잎을 덜 잡음)
    pre_blur: int = 0                 # MOG2 에 넣기 전 가우시안 흐림 커널 (0 = 안 함). 압축 잡음 같은 작은 점을 줄임
    shadow_removal: bool = True       # MOG2 가 그림자로 판정한 픽셀(127)을 뺄지. 해가 높아 그림자가 작고
                                      # 어두운 차가 많은 장면에선 차체를 그림자로 지워 오히려 손해 (highway 실험)
    shadow_threshold: float = 0.5     # MOG2 그림자 판정(OpenCV 기본 0.5): 배경 밝기의 이 비율~1배 사이로 어두워진
                                      # 픽셀을 그림자로 봄. 높일수록 "조금만 어두워진" 픽셀만 그림자 → 어두운 차를 덜 지움
    vmax: float = 420.0               # 컬러맵 최대 속도(px/s): 이보다 빠르면 빨강
    stamp_every: int = 4              # 잔상을 찍는 프레임 간격
    trail_decay: float = 0.996        # 잔상 감쇠(1에 가까울수록 오래 남음)
    flow_scale: float = 0.5           # 광류 계산 해상도 배율(속도 ↔ 정확도)
    speed_mode: str = "object"        # 속도 색: "object"=물체(덩어리)마다 광류 벡터 평균 → 실루엣 전체 한 색
                                      #          "pixel" =픽셀 주변(21×21) 속력 평균 (이전 방식, 비교 실험용)
    max_lost: int = 12                # 이 프레임 수 이상 놓치면 트랙 종료

    # ---- 크기 매개변수: 가로 ref_width(px) 영상 기준 값. 처리 영상의 가로가 다르면 비례해서 바꿈
    #      (길이 × W/ref_width, 면적 × (W/ref_width)²). ref_width = 0 이면 바꾸지 않음 (예전 동작)
    ref_width: int = 960
    open_ksize: int = 3               # 후처리 열림 커널 (작은 잡음 제거)
    close_ksize: int = 7              # 후처리 닫힘 커널 (구멍·틈 메우기)
    close_iter: int = 2               # 닫힘 반복 횟수
    fill_holes: bool = True           # 덩어리 바깥 윤곽 안을 모두 채움 (False 면 닫힘으로 못 메운 구멍은 그대로)
    min_area: int = 600               # 최종 마스크에 남길 최소 면적(px)
    merge_ksize: int = 25             # 추적·물체별 속도에서 조각을 한 물체로 묶는 닫힘 커널
    det_min_area: int = 700           # 추적 대상 블롭 최소 면적(px)
    gate_px: float = 90               # 추적-검출 매칭 거리
    dup_px: float = 45                # 이보다 가까운 두 트랙은 중복으로 보고 하나만 남김
    new_track_margin: float = 20      # 기존 트랙 상자에서 이만큼 안에 있는 검출로는 새 트랙을 만들지 않음
    cam_min_px: int = 50              # CamShift 를 믿을 최소 역투영 픽셀 수


def _odd(n):
    n = max(1, int(round(n)))
    return n if n % 2 else n + 1


def _ellipse(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


class Scaled:
    """Config 의 크기 매개변수를 처리 영상 가로(width)에 맞춘 값. 960px 이면 Config 값 그대로"""

    def __init__(self, cfg: Config, width):
        s = width / cfg.ref_width if cfg.ref_width else 1.0
        self.s = s
        self.k_open = _ellipse(_odd(cfg.open_ksize * s))
        self.k_close = _ellipse(_odd(cfg.close_ksize * s))
        self.k_merge = _ellipse(_odd(cfg.merge_ksize * s))
        self.k_ring = _ellipse(_odd(7 * s))          # 움직임 영역 넓히기·광류 칸 테두리
        self.min_area = cfg.min_area * s * s
        self.det_min_area = cfg.det_min_area * s * s
        self.gate_px = cfg.gate_px * s
        self.dup_px = cfg.dup_px * s
        self.margin_px = cfg.new_track_margin * s
        self.cam_min_px = cfg.cam_min_px * s * s
        self.font = max(0.35, s)                      # 화면 글자 크기·선 굵기
        self.thick = max(1, round(2 * s))
        self.box_thick = max(1, round(3 * s))


# ------------------------------------------------------------------ 1. 움직임 분리
def frame_diff(gray, prev, thr):
    d = cv2.absdiff(cv2.GaussianBlur(gray, (5, 5), 0), cv2.GaussianBlur(prev, (5, 5), 0))
    return (d > thr).astype(np.uint8) * 255


def clean_mask(mask, min_area, k_open=K3, k_close=K7, close_iter=2, fill_holes=True):
    """열림(잡음 제거) → 닫힘(틈 메우기) → 작은 덩어리 제거.
    fill_holes=True 면 덩어리 바깥 윤곽 안을 모두 칠함 (차들이 한 번 이어지면 그 둘레 안의 도로까지 칠해지는 원인)"""
    m = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k_close, iterations=close_iter)
    if fill_holes:
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = np.zeros_like(m)
        cv2.drawContours(out, [c for c in cnts if cv2.contourArea(c) >= min_area], -1, 255, -1)
        return out
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros(n, np.uint8)
    keep[1:] = np.where(stats[1:, cv2.CC_STAT_AREA] >= min_area, 255, 0)
    return keep[lab]


class Segmenter:
    """비교 실험용으로 네 단계 마스크를 모두 계산"""
    NAMES = ["frame_diff", "mog2", "mog2_noshadow", "final"]

    def __init__(self, cfg: Config, p: Scaled = None):
        self.cfg = cfg
        self.p = p or Scaled(cfg, cfg.ref_width or 960)
        self.mog_raw = cv2.createBackgroundSubtractorMOG2(cfg.mog_history, cfg.mog_var_threshold, False)
        self.mog_sh = cv2.createBackgroundSubtractorMOG2(cfg.mog_history, cfg.mog_var_threshold, True)
        self.mog_sh.setShadowThreshold(cfg.shadow_threshold)
        self.prev = None

    def __call__(self, frame, gray):
        fd = frame_diff(gray, self.prev if self.prev is not None else gray, self.cfg.diff_threshold)
        self.prev = gray
        k = self.cfg.pre_blur
        src = cv2.GaussianBlur(frame, (_odd(k), _odd(k)), 0) if k > 1 else frame
        raw = self.mog_raw.apply(src)
        sh = self.mog_sh.apply(src)
        keep = (sh == 255) if self.cfg.shadow_removal else (sh > 0)     # 127 = 그림자
        no_shadow = keep.astype(np.uint8) * 255
        p = self.p
        final = clean_mask(no_shadow, p.min_area, p.k_open, p.k_close, self.cfg.close_iter, self.cfg.fill_holes)
        return {"frame_diff": fd, "mog2": raw, "mog2_noshadow": no_shadow, "final": final}


# ------------------------------------------------------------------ 3. 객체 추적
PALETTE = [(255, 200, 80), (120, 255, 140), (255, 120, 255), (90, 220, 255), (200, 200, 255)]


class Track:
    def __init__(self, tid, hsv, mask, rect, fps):
        self.id, self.lost, self.age, self.fps = tid, 0, 0, fps
        x, y, w, h = rect
        self.win = (x, y, w, h)
        roi = np.zeros(mask.shape, np.uint8)
        roi[y:y + h, x:x + w] = mask[y:y + h, x:x + w]
        sat_ok = cv2.inRange(hsv, (0, 50, 30), (180, 255, 255))
        self.hist = cv2.calcHist([hsv], [0], cv2.bitwise_and(roi, sat_ok), [32], [0, 180])
        cv2.normalize(self.hist, self.hist, 0, 255, cv2.NORM_MINMAX)
        kf = cv2.KalmanFilter(4, 2)
        kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
        kf.measurementMatrix = np.eye(2, 4, dtype=np.float32)
        kf.processNoiseCov = np.diag([1, 1, 4, 4]).astype(np.float32)
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 4
        kf.errorCovPost = np.eye(4, dtype=np.float32) * 100
        kf.statePost = np.array([[x + w / 2], [y + h / 2], [0], [0]], np.float32)
        self.kf = kf
        self.center = (x + w / 2, y + h / 2)
        self.velocity = 0.0
        self.speeds = []

    @property
    def color(self):
        return PALETTE[(self.id - 1) % len(PALETTE)]

    def predict(self):
        p = self.kf.predict()
        x, y, w, h = self.win
        self.win = (int(p[0, 0] - w / 2), int(p[1, 0] - h / 2), w, h)
        return float(p[0, 0]), float(p[1, 0])

    def camshift(self, hsv, motion, min_px=50):
        H, W = motion.shape
        x, y, w, h = self.win
        if w < 5 or h < 5:
            return None
        x, y = max(0, min(x, W - w - 1)), max(0, min(y, H - h - 1))
        bp = cv2.bitwise_and(cv2.calcBackProject([hsv], [0], self.hist, [0, 180], 1), motion)
        if bp[y:y + h, x:x + w].sum() < 255 * min_px:
            return None
        box, win = cv2.CamShift(bp, (x, y, w, h), (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 1))
        return box[0], win

    def update(self, meas, rect=None):
        self.age += 1
        if meas is None:
            self.lost += 1
        else:
            self.lost = 0
            self.kf.correct(np.array([[meas[0]], [meas[1]]], np.float32))
            if rect is not None:
                self.win = (int(meas[0] - rect[2] / 2), int(meas[1] - rect[3] / 2), rect[2], rect[3])
        s = self.kf.statePost
        self.center = (float(s[0, 0]), float(s[1, 0]))
        self.velocity = float(np.hypot(s[2, 0], s[3, 0]) * self.fps)
        if meas is not None and self.age > 3:
            self.speeds.append(self.velocity)


class Tracker:
    """칼만 필터로 위치 예측 → CamShift로 색 기반 보정 → 검출 블롭과 매칭"""

    def __init__(self, cfg: Config, fps, p: Scaled = None):
        self.cfg, self.fps = cfg, fps
        self.p = p or Scaled(cfg, cfg.ref_width or 960)
        self.tracks, self.finished, self.next_id = [], [], 1

    def step(self, hsv, mask):
        p = self.p
        merged = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, p.k_merge)   # 머리·몸통·다리 조각을 한 물체로
        cnts, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets = []
        for c in cnts:
            if cv2.contourArea(c) >= p.det_min_area:
                m = cv2.moments(c)
                dets.append((cv2.boundingRect(c), (m["m10"] / m["m00"], m["m01"] / m["m00"])))
        motion = cv2.dilate(mask, p.k_ring, iterations=2)
        used = set()
        for tr in self.tracks:
            pred = tr.predict()
            cs = tr.camshift(hsv, motion, p.cam_min_px)
            ref = cs[0] if cs is not None else pred
            best, bd = None, p.gate_px
            for k, (_, c) in enumerate(dets):
                d = np.hypot(c[0] - ref[0], c[1] - ref[1])
                if k not in used and d < bd:
                    best, bd = k, d
            if best is not None:
                used.add(best)
                tr.update(dets[best][1], dets[best][0])
            elif cs is not None:
                tr.update(cs[0])
            else:
                tr.update(None)
        g = p.margin_px
        for k, (r, c) in enumerate(dets):
            if k in used or any(t.win[0] - g < c[0] < t.win[0] + t.win[2] + g and
                                t.win[1] - g < c[1] < t.win[1] + t.win[3] + g for t in self.tracks):
                continue
            self.tracks.append(Track(self.next_id, hsv, mask, r, self.fps))
            self.next_id += 1
        drop = set()                                                  # 중복 트랙 제거
        for a in self.tracks:
            for b in self.tracks:
                if a is not b and a.age >= b.age and id(a) not in drop and \
                        np.hypot(a.center[0] - b.center[0], a.center[1] - b.center[1]) < p.dup_px:
                    drop.add(id(b))
        alive = []
        for t in self.tracks:
            if id(t) in drop:
                continue
            (alive if t.lost <= self.cfg.max_lost else self.finished).append(t)
        self.tracks = alive

    def active(self):
        return [t for t in self.tracks if t.lost == 0 and t.age > 3]


# ------------------------------------------------------------------ 메인 처리기
def speed_to_color(mag, vmax):
    return cv2.applyColorMap(np.clip(mag / vmax * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)


class MotionTrace:
    def __init__(self, width, height, fps, cfg: Config = None):
        self.cfg = cfg or Config()
        self.W, self.H, self.fps = width, height, fps
        self.p = Scaled(self.cfg, width)                 # 영상 크기에 맞춘 커널·면적·거리
        self.seg = Segmenter(self.cfg, self.p)
        self.tracker = Tracker(self.cfg, fps, self.p)
        self.trail = np.zeros((height, width, 3), np.float32)
        self.prev_gray = None
        self.i = 0

    def _flow_vectors(self, prev, gray):
        """Farneback 광류 벡터 (H×W×2, px/s). 첫 프레임이면 None"""
        if prev is None:
            return None
        s = self.cfg.flow_scale
        size = (int(self.W * s), int(self.H * s))
        f = cv2.calcOpticalFlowFarneback(cv2.resize(prev, size), cv2.resize(gray, size),
                                         None, 0.5, 3, 15, 3, 5, 1.2, 0)
        return cv2.resize(f, (self.W, self.H)) / s * self.fps

    @staticmethod
    def _speed_pixel(flow, mask):
        """이전 방식: 픽셀마다 속력(벡터 길이)을 구해 주변 21×21 안에서 평균.
        걷는 사람은 흔들리는 팔다리의 속력까지 더해져 몸 전체보다 빠르게 잰다."""
        if flow is None:
            return np.zeros(mask.shape, np.float32)
        mag = np.linalg.norm(flow, axis=2)
        m = (mask > 0).astype(np.float32)
        return cv2.blur(mag * m, (21, 21)) / (cv2.blur(m, (21, 21)) + 1e-6)

    @staticmethod
    def _speed_object(flow, mask, k_merge=K25, k_ring=K7):
        """물체별 벡터 평균: 조각을 닫힘(기본 25×25, 추적기와 같은 커널)으로 묶은 덩어리마다 광류 벡터를 평균한 뒤
        길이를 잰다. 방향이 엇갈린 움직임(팔다리 흔들림, 잡음)이 서로 지워져 몸 전체의 이동 속도에 가까워지고,
        실루엣 전체가 한 색이 된다."""
        speed = np.zeros(mask.shape, np.float32)
        if flow is None or not mask.any():
            return speed
        n, lab = cv2.connectedComponents(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_merge))
        sel = mask > 0
        idx = lab[sel]
        cnt = np.bincount(idx, minlength=n)
        vx = np.bincount(idx, weights=flow[..., 0][sel], minlength=n)
        vy = np.bincount(idx, weights=flow[..., 1][sel], minlength=n)
        obj_speed = np.hypot(vx, vy) / np.maximum(cnt, 1)
        obj_speed[0] = 0                                               # 0 = 배경
        speed = obj_speed[lab].astype(np.float32)
        return cv2.dilate(speed, k_ring)                               # 광류 칸의 테두리도 같은 색으로

    def speed_object(self, flow, mask):
        """_speed_object 를 이 영상 크기에 맞춘 커널로 (analyze.py 도 이것을 씀)"""
        return self._speed_object(flow, mask, self.p.k_merge, self.p.k_ring)

    def _flow_speed(self, gray, mask, prev=None):
        """화면 색에 쓰는 속도 지도 (px/s). Config.speed_mode 에 따라 방식 선택"""
        flow = self._flow_vectors(self.prev_gray if prev is None else prev, gray)
        if self.cfg.speed_mode == "pixel":
            return self._speed_pixel(flow, mask)
        return self.speed_object(flow, mask)

    def process(self, frame):
        """프레임 1장 처리 → (panels dict, masks dict, tracks list)"""
        cfg = self.cfg
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        masks = self.seg(frame, gray)
        final = masks["final"]
        speed = self._flow_speed(gray, final)
        self.prev_gray = gray
        self.tracker.step(hsv, final)

        color = speed_to_color(speed, cfg.vmax).astype(np.float32)
        sel = final > 0
        self.trail *= cfg.trail_decay
        if self.i >= 3 and self.i % cfg.stamp_every == 0:
            self.trail[sel] = self.trail[sel] * 0.25 + color[sel] * 0.75
            edge = cv2.morphologyEx(final, cv2.MORPH_GRADIENT, K3) > 0
            self.trail[edge] = np.minimum(color[edge] * 1.25 + 40, 255)
        result = self.trail.copy()
        result[sel] = color[sel]                                       # 현재 실루엣은 가장 선명하게
        result = result.astype(np.uint8)

        inp = frame.copy()
        tracks = []
        p = self.p
        for t in self.tracker.active():
            x, y, w, h = t.win
            cv2.rectangle(inp, (x, y), (x + w, y + h), t.color, p.box_thick)
            cv2.putText(inp, f"ID{t.id}", (x, y - round(8 * p.s)), cv2.FONT_HERSHEY_SIMPLEX, 1.0 * p.font, t.color,
                        p.thick)
            cv2.putText(result, f"ID{t.id} {t.velocity:.0f}px/s", (int(t.center[0] - 60 * p.s), y - round(10 * p.s)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6 * p.font, t.color, p.thick)
            tracks.append({"id": t.id, "cx": t.center[0], "cy": t.center[1], "speed": t.velocity,
                           "box": [int(v) for v in t.win]})

        flow_vis = (speed_to_color(speed, cfg.vmax) * (cv2.dilate(final, p.k_ring) > 0)[..., None]).astype(np.uint8)
        panels = {
            "input": inp,
            "result": result,
            "diff": cv2.cvtColor(masks["frame_diff"], cv2.COLOR_GRAY2BGR),
            "bgsub": cv2.cvtColor(final, cv2.COLOR_GRAY2BGR),
            "flow": flow_vis,
        }
        self.i += 1
        return panels, masks, tracks

    def afterimage(self):
        return self.trail.astype(np.uint8)
