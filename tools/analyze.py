"""
성능 검증·실패 사례 분석 (정답 마스크·정답 물체 위치가 있는 예시만)

run_video()와 같은 크기·설정으로 영상을 다시 처리하면서, 요약 지표로는 안 보이는 것을 기록한다.
  - 프레임별 F1 (방법 4가지)            → 배경 학습 초반에 정확도가 낮은 구간
  - 물체별·프레임별 추적 성공/실패와 실패 원인(겹침·일부만 보임·중심 어긋남·놓침)
  - 사람 마스크 조각 수 (후처리 전/후)    → 사람이 쪼개지는 문제와 닫힘 연산의 효과
  - 물체별 속도: 정답 vs ③ 광류 두 방식(물체별 벡터 평균 / 픽셀 속력 평균) vs ④ 칼만 → 광류 검증, ⑤ 색 구간 일치율
  - 실패 사례 이미지 (오류를 색으로 표시) → 웹 "실패 사례" 화면

출력: <out_dir>/analysis.json, <out_dir>/*.jpg
사용: python tools/analyze.py synthetic -o outputs/analysis   (보통은 build_site.py가 자동으로 호출)
"""
import argparse
import dataclasses
import csv
import glob
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from motiontrace.pipeline import MotionTrace, Config, Segmenter, speed_to_color   # noqa: E402
from motiontrace.metrics import MaskScorer, gt_split, object_category, EVAL_DEFAULTS   # noqa: E402

# 합성 영상의 정답 마스크 값 (0=배경). CDnet 처럼 gt_objects.csv 에 label 열이 있으면 그 값을 씀
LABELS = {"person": 1, "car": 2, "ball": 3}
# 추적 성공 기준(hit_px)·평가할 최소 면적(min_area)은 metrics.evaluate_tracking 과 같은 값을 예시마다 받음.
# hit_px ~ 2×hit_px 이면 "트랙은 있지만 중심이 어긋남"
PARTIAL_RATIO = 0.9     # 정답 면적이 최대 면적의 90% 미만이면 "일부만 보임"(화면 가장자리·가림)
MERGE_PX = 13           # 추적기의 25×25 닫힘은 약 25px 간격까지 붙여 버림 → 물체마다 13px씩 넓혀 닿으면 "겹침"
CAUSES = ["overlap", "partial", "offset", "lost"]   # 추적 실패 원인 (앞쪽이 우선)
PIECE_MIN_AREA = 50     # 조각으로 셀 최소 면적(px)
IMG_WIDTH = 480         # 사례 이미지 가로

# 오류 표시 색 (BGR): 맞게 잡음=흰색, 잘못 잡음(배경을 물체로)=빨강, 놓침=하늘색
TP_COLOR, FP_COLOR, FN_COLOR = (255, 255, 255), (48, 59, 255), (255, 200, 0)


def error_image(mask, gt):
    g, valid = gt_split(gt)
    p = mask > 0
    img = np.zeros((*mask.shape, 3), np.uint8)
    img[p & ~valid] = (70, 70, 70)                       # 채점 제외 픽셀은 회색
    p = p & valid
    img[p & g], img[p & ~g], img[~p & g] = TP_COLOR, FP_COLOR, FN_COLOR
    return img


def pieces_image(mask, region):
    """region(사람 주변) 안의 마스크 조각을 서로 다른 색으로 칠함 → 조각 수"""
    m = ((mask > 0) & region).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    keep = [k for k in range(1, n) if stats[k, cv2.CC_STAT_AREA] >= PIECE_MIN_AREA]
    img = np.zeros((*mask.shape, 3), np.uint8)
    img[(mask > 0) & ~region] = (70, 70, 70)
    for j, k in enumerate(keep):
        hue = 25 + int(130 * j / max(1, len(keep)))   # 빨강(오검출 표시색)은 피함: 노랑→초록→파랑→보라
        color = cv2.cvtColor(np.uint8([[[hue, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
        img[lab == k] = color
    return img, len(keep)


def _save(path, img, box=None):
    """box=(x0,y0,x1,y1)이면 그 부분만 잘라서, 가로 IMG_WIDTH로 저장"""
    if box is not None:
        x0, y0, x1, y1 = box
        img = img[y0:y1, x0:x1]
    h, w = img.shape[:2]
    out = cv2.resize(img, (IMG_WIDTH, round(h * IMG_WIDTH / w)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(path, out, [cv2.IMWRITE_JPEG_QUALITY, 88])


def _crop_around(cx, cy, W, H, half_w, half_h):
    x0 = int(min(max(0, cx - half_w), W - 2 * half_w))
    y0 = int(min(max(0, cy - half_h), H - 2 * half_h))
    return x0, y0, x0 + 2 * half_w, y0 + 2 * half_h


def load_gt_objects(path):
    """→ objs[이름][프레임] = (cx, cy, 면적), meta[이름][프레임] = {partial, merged, speed} (열이 있을 때만),
         labels[이름] = 정답 마스크 값"""
    objs, meta, labels = {}, {}, {}
    with open(path) as f:
        for r in csv.DictReader(f):
            name, fr = r["name"], int(r["frame"])
            objs.setdefault(name, {})[fr] = (float(r["cx"]), float(r["cy"]), int(r["area"]))
            if "partial" in r:
                meta.setdefault(name, {})[fr] = {"partial": r["partial"] == "1", "merged": r.get("merged") == "1",
                                                 "speed": float(r["speed"]) if r.get("speed") else None}
            if r.get("label"):
                labels[name] = int(r["label"])
            elif name in LABELS:
                labels[name] = LABELS[name]
    return objs, meta, labels


def analyze(video, gt_dir, gt_objects, out_dir, cfg=None, warmup=30, max_width=960, max_frames=None,
            eval_opts=None, baseline_cfg=None):
    """baseline_cfg: 비교 기준 설정 (예: 개선 전 설정). 주면 같은 영상을 그 설정으로도 처리해
    개선 전/후 사례 이미지(잡음·그림자 제거 손해·여러 물체 묶임)와 숫자(baseline)를 함께 만든다"""
    opts = {**EVAL_DEFAULTS, **(eval_opts or {})}
    HIT_PX, MIN_AREA = opts["hit_px"], opts["min_area"]
    OFFSET_PX = 2 * HIT_PX
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise ValueError(f"영상을 열 수 없음: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W0, H0 = int(cap.get(3)), int(cap.get(4))
    scale = min(1.0, max_width / W0)                       # run_video 와 같은 크기
    W, H = int(W0 * scale) // 2 * 2, int(H0 * scale) // 2 * 2
    sx, sy = W / W0, H / H0
    mt = MotionTrace(W, H, fps, cfg)
    gts = sorted(glob.glob(os.path.join(gt_dir, "*.png")))
    objs, meta, labels = load_gt_objects(gt_objects)
    max_area = {n: max(a for _, _, a in o.values()) for n, o in objs.items()}
    has_person = "person" in labels

    def is_partial(name, fr, area):
        """일부만 보임: CSV 에 partial 열이 있으면 그 값(화면 가장자리에 닿음), 없으면 최대 면적의 90% 미만"""
        if name in meta and fr in meta[name]:
            return meta[name][fr]["partial"]
        return area < PARTIAL_RATIO * max_area[name]

    f1 = {n: [] for n in Segmenter.NAMES}
    track_state = {n: [] for n in objs}                   # 프레임마다 "hit" / "miss" / "partial_hit" / "partial_miss" / None
    miss_cause = {n: [] for n in objs}                    # 실패한 프레임의 원인 (CAUSES 중 하나), 성공·안 보임은 None
    pieces = {"mog2_noshadow": [], "final": [], "merged": []}
    best = {"shadow": (-1, None), "split": (-1, None), "overlap": (-1, None)}
    # 추적기 닫힘 커널 크기에 맞춤 (960px·커널 25 에서 13px)
    merge_px = max(1, round(MERGE_PX * mt.p.s * mt.cfg.merge_ksize / 25))
    kernel_merge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * merge_px + 1, 2 * merge_px + 1))
    warm = {}
    vmax = mt.cfg.vmax
    # 속도 (원본 해상도 px/s): 정답 / ③ 광류 두 방식(object=물체별 벡터 평균, pixel=픽셀 속력 평균) / ④ 칼만
    # bins_*: ⑤ 색 구간(10칸)이 정답 속도의 색 구간과 같은지(ok) / 한 칸 이내인지(near)
    speed = {n: {"gt": [], "object": [], "pixel": [], "kalman": [],
                 "bins_object": [], "bins_pixel": []} for n in objs}
    flow_img = None   # 사람 주변 광류 색 이미지: 이전 방식(다리가 빨강) vs 지금 방식(한 색)

    # ---- 비교 기준(개선 전) 설정으로 같은 영상을 함께 처리
    mt0 = MotionTrace(W, H, fps, baseline_cfg) if baseline_cfg is not None else None
    base_scorer = MaskScorer(Segmenter.NAMES)
    base_trk = {"full": [0, 0], "partial": [0, 0], "misses": {c: 0 for c in CAUSES}}   # [성공, 평가 프레임]
    fp_far = {"base": [0, 0], "now": [0, 0]}             # 잘못 잡은 픽셀 [물체에서 먼 곳, 전체]
    far_px = max(3, round(30 * mt.p.s))                   # "먼 곳" = 정답 물체에서 960px 기준 30px(320px 에서 10px) 넘게
    bcase = {k: (-1, None) for k in ("noise", "shadow_hurt", "merge", "edge")}
    compare_best = (-1, None)                             # ① vs ② 같은 장면: 정답 물체가 가장 많이 보이는 프레임
    marker = max(6, round(36 * mt.p.s))
    # "겹침" = 그 설정의 추적기 닫힘이 붙여 버릴 만큼 가까움 → 개선 전 설정은 개선 전 커널 크기로 판정
    kernel_merge0 = None
    if mt0 is not None:
        m0 = max(1, round(MERGE_PX * mt0.p.s * mt0.cfg.merge_ksize / 25))
        kernel_merge0 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * m0 + 1, 2 * m0 + 1))

    def mark_gt(img, fr):
        """정답 물체 중심에 노란 십자 (평가하는 물체만)"""
        out = img.copy()
        for nm, ob in objs.items():
            o_ = ob.get(fr)
            if o_ and o_[2] >= MIN_AREA:
                cv2.drawMarker(out, (int(o_[0] * sx), int(o_[1] * sy)), (0, 255, 255), cv2.MARKER_CROSS, marker,
                               max(1, round(3 * mt.p.s)))
        return out

    i = 0
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and i >= max_frames):
            break
        if scale != 1.0:
            frame = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
        prev_gray = mt.prev_gray
        panels, masks, tracks = mt.process(frame)
        if mt0 is not None:
            panels0, masks0, tracks0 = mt0.process(frame)
        # ③ 광류 속도 지도 (처리 해상도 px/s): 파이프라인 함수를 같은 입력으로 다시 불러 두 방식을 모두 계산
        #    "object" = 물체별 벡터 평균(지금 기본), "pixel" = 픽셀 속력 평균(이전 방식)
        flow = mt._flow_vectors(prev_gray, mt.prev_gray)
        speed_maps = {"object": mt.speed_object(flow, masks["final"]), "pixel": mt._speed_pixel(flow, masks["final"])}
        gt = cv2.imread(gts[i], 0) if i < len(gts) else None
        if gt is not None and scale != 1.0:
            gt = cv2.resize(gt, (W, H), interpolation=cv2.INTER_NEAREST)

        # 1) 프레임별 F1 (정답에 물체가 없는 프레임은 계산하지 않음)
        for n in Segmenter.NAMES:
            f1[n].append(MaskScorer.frame_f1(masks[n], gt) if gt is not None and gt.any() else None)

        if gt is not None:
            # 2) 그림자: MOG2 원본이 배경을 물체로 잘못 잡은 픽셀이 그림자 제거로 가장 많이 줄어든 프레임
            if i >= warmup:
                g, valid = gt_split(gt)
                bg = valid & ~g
                gain = int(np.sum((masks["mog2"] > 0) & bg)) - int(np.sum((masks["mog2_noshadow"] > 0) & bg))
                if gain > best["shadow"][0]:
                    best["shadow"] = (gain, dict(i=i, src=frame.copy(), raw=error_image(masks["mog2"], gt),
                                                 fixed=error_image(masks["mog2_noshadow"], gt),
                                                 diff=error_image(masks["frame_diff"], gt),
                                                 final=error_image(masks["final"], gt)))
                if int(g.sum()) > compare_best[0]:
                    compare_best = (int(g.sum()), dict(i=i, diff=error_image(masks["frame_diff"], gt),
                                                       final=error_image(masks["final"], gt)))
                if mt0 is not None:
                    base_scorer.add(masks0, gt)
                    # 잘못 잡은 픽셀 중 물체에서 먼 곳(나뭇잎·점 잡음)의 비율, 개선 전후 차이가 가장 큰 장면
                    far = bg & (cv2.distanceTransform((~g).astype(np.uint8), cv2.DIST_L2, 3) > far_px)
                    fp_b, fp_n = (masks0["final"] > 0) & bg, (masks["final"] > 0) & bg
                    fb, fn_ = int(np.sum(fp_b & far)), int(np.sum(fp_n & far))
                    fp_far["base"][0] += fb
                    fp_far["base"][1] += int(fp_b.sum())
                    fp_far["now"][0] += fn_
                    fp_far["now"][1] += int(fp_n.sum())
                    if fb - fn_ > bcase["noise"][0]:
                        bcase["noise"] = (fb - fn_, dict(i=i, src=frame.copy(), before=error_image(masks0["final"], gt),
                                                         after=error_image(masks["final"], gt)))
                    # 그림자 제거가 지운 "실제 물체" 픽셀이 가장 많은 장면 (개선 전 설정)
                    lost = int(np.sum((masks0["mog2"] > 0) & g)) - int(np.sum((masks0["mog2_noshadow"] > 0) & g))
                    if lost > bcase["shadow_hurt"][0]:
                        bcase["shadow_hurt"] = (lost, dict(i=i, before=error_image(masks0["mog2"], gt),
                                                           after=error_image(masks0["mog2_noshadow"], gt)))
            # 3) 사람 조각 수: 후처리 전(그림자만 제거) / 최종 마스크 / 추적기가 쓰는 25×25 닫힘 후
            person = (gt == labels["person"]) if has_person else None
            if has_person and i >= warmup and person.sum() > 300:
                region = cv2.dilate(person.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
                merged = cv2.morphologyEx(masks["final"], cv2.MORPH_CLOSE, mt.p.k_merge)
                img_before, n_before = pieces_image(masks["mog2_noshadow"], region)
                _, n_final = pieces_image(masks["final"], region)
                img_after, n_after = pieces_image(merged, region)
                pieces["mog2_noshadow"].append(n_before)
                pieces["final"].append(n_final)
                pieces["merged"].append(n_after)
                if n_before - n_after > best["split"][0]:
                    ys, xs = np.nonzero(person)
                    best["split"] = (n_before - n_after, dict(i=i, before=img_before, after=img_after,
                                                              n_before=n_before, n_after=n_after,
                                                              center=(xs.mean(), ys.mean())))
            # 6) 배경 학습 초반 vs 이후 (같은 장면 비교용)
            if gt.any():
                if i == 10:
                    warm["early"] = dict(i=i, img=error_image(masks["final"], gt), f1=f1["final"][-1])
                if i == warmup + 15:
                    warm["late"] = dict(i=i, img=error_image(masks["final"], gt), f1=f1["final"][-1])

        # 7) 속도 비교: 정답(앞 프레임과의 중심 이동) vs ③ 광류(정답 영역 ∧ 최종 마스크 평균) vs ④ 칼만
        for name, obs in objs.items():
            o, p = obs.get(i), obs.get(i - 1)
            if name in meta:      # CSV 에 정답 속도가 있음 (앞뒤 프레임 중심 이동, import_cdnet.py)
                m_i = meta[name].get(i)
                g_sp = m_i["speed"] if (m_i and i >= warmup) else None
            else:
                full = o and p and o[2] >= 0.8 * max_area[name] and p[2] >= 0.8 * max_area[name]
                g_sp = float(np.hypot(o[0] - p[0], o[1] - p[1]) * fps) if (full and i >= warmup) else None
            meas = {"object": None, "pixel": None}
            k_sp = None
            if g_sp is not None and gt is not None and name in labels:
                region = (gt == labels[name]) & (masks["final"] > 0)
                if region.sum() >= 50:
                    for mode, smap in speed_maps.items():                    # 그 물체 영역에 칠해진 속도의 평균
                        meas[mode] = float(smap[region].mean()) / sx
                    if name == "person" and flow_img is None and i >= warmup + 20:
                        ys, xs = np.nonzero(gt == labels[name])
                        ring = (cv2.dilate(masks["final"], mt.p.k_ring) > 0)[..., None]   # 파이프라인의 광류 칸과 같은 모양
                        flow_img = dict(i=i, center=(xs.mean(), ys.mean()),
                                        **{mode: (speed_to_color(smap, vmax) * ring).astype(np.uint8)
                                           for mode, smap in speed_maps.items()})
                near = [(np.hypot(t["cx"] / sx - o[0], t["cy"] / sy - o[1]), t["speed"] / sx) for t in tracks]
                near = [v for d, v in near if d < HIT_PX]
                k_sp = float(near[0]) if near else None
            sp = speed[name]
            sp["gt"].append(None if g_sp is None else round(g_sp, 1))
            for mode in ("object", "pixel"):
                v = meas[mode]
                sp[mode].append(None if v is None else round(v, 1))
                # ⑤ 색 구간(10칸) 일치: 화면 색 = 처리 해상도 속도/vmax → 정답 속도로 칠했어야 할 칸과 비교
                if g_sp is not None and v is not None:
                    b_gt, b_me = min(9, int(g_sp * sx / vmax * 10)), min(9, int(v * sx / vmax * 10))
                    sp[f"bins_{mode}"].append(abs(b_gt - b_me))
            sp["kalman"].append(None if k_sp is None else round(k_sp, 1))

        # 4) 추적: metrics.evaluate_tracking 과 같은 기준(가장 가까운 트랙이 40px 이내면 성공)
        cands = [(t["cx"] / sx, t["cy"] / sy) for t in tracks]
        grown = {}
        if gt is not None:
            for name, lab in labels.items():
                if i not in objs.get(name, {}):            # 이 프레임에 없는 물체는 건너뜀 (차 수십 대일 때 빠르게)
                    continue
                m = (gt == lab).astype(np.uint8)
                if m.any():
                    grown[name] = cv2.dilate(m, kernel_merge) > 0
        for name, obs in objs.items():
            o = obs.get(i)
            if o is None or i < warmup or o[2] < MIN_AREA:
                track_state[name].append(None)
                miss_cause[name].append(None)
                continue
            cx, cy, area = o
            d = min((np.hypot(tx - cx, ty - cy) for tx, ty in cands), default=1e9)
            hit = d < HIT_PX
            partial = is_partial(name, i, area)
            track_state[name].append(("partial_" if partial else "") + ("hit" if hit else "miss"))
            cause = None
            if not hit:
                touching = [k for k in grown if k != name and name in grown and np.any(grown[name] & grown[k])]
                merged_gt = meta.get(name, {}).get(i, {}).get("merged", False)   # 정답에서도 붙어 한 덩어리
                cause = ("overlap" if touching or merged_gt else "partial" if partial else
                         "offset" if d < OFFSET_PX else "lost")
                # 5) 겹침 실패 장면: 다른 물체와 붙어 한 덩어리가 된 프레임 중 두 물체가 가장 넓게 맞닿은 장면
                if touching:
                    contact = int(np.sum(grown[name] & grown[touching[0]]))
                    if contact > best["overlap"][0]:
                        merged = cv2.morphologyEx(masks["final"], cv2.MORPH_CLOSE, mt.p.k_merge)
                        region = cv2.dilate((grown[name] | grown[touching[0]]).astype(np.uint8),
                                            np.ones((31, 31), np.uint8)) > 0
                        img_m, n_m = pieces_image(merged, region)
                        img_in = panels["input"].copy()
                        for k in (name, touching[0]):          # 겹친 두 물체의 실제(정답) 중심 표시
                            if i in objs.get(k, {}):
                                gx, gy = int(objs[k][i][0] * sx), int(objs[k][i][1] * sy)
                                cv2.drawMarker(img_in, (gx, gy), (0, 255, 255), cv2.MARKER_CROSS, 36, 3)
                                cv2.circle(img_in, (gx, gy), int(HIT_PX * sx), (0, 255, 255), 2)
                        ys, xs = np.nonzero(grown[name] | grown[touching[0]])
                        best["overlap"] = (contact, dict(i=i, name=name, other=touching[0], input=img_in,
                                                         merged=img_m, pieces=n_m,
                                                         center=(xs.mean(), ys.mean())))
            miss_cause[name].append(cause)

        # 8) 화면 가장자리 실패 장면 (지금 설정): 일부만 보이는데 놓친 물체 중 가장 크게 보이는 것
        if gt is not None and i >= warmup:
            for name in objs:
                if track_state[name][-1] == "partial_miss":
                    area = objs[name][i][2]
                    if area > bcase["edge"][0]:
                        bcase["edge"] = (area, dict(i=i, input=mark_gt(panels["input"], i),
                                                    mask=error_image(masks["final"], gt)))

        # 9) 개선 전 설정의 추적: 같은 기준으로 성공/실패·원인. 개선 전엔 겹침으로 실패했는데 지금은 성공한
        #    물체가 가장 많은 장면 = "여러 물체를 상자 하나로 묶음" 사례
        if mt0 is not None and gt is not None and i >= warmup:
            cands0 = [(t["cx"] / sx, t["cy"] / sy) for t in tracks0]
            grown0 = {}
            for name, lab in labels.items():
                if i in objs.get(name, {}):
                    m = (gt == lab).astype(np.uint8)
                    if m.any():
                        grown0[name] = cv2.dilate(m, kernel_merge0) > 0
            fixed = 0
            for name, obs in objs.items():
                o = obs.get(i)
                if o is None or o[2] < MIN_AREA:
                    continue
                cx, cy, area = o
                key = "partial" if is_partial(name, i, area) else "full"
                base_trk[key][1] += 1
                d0 = min((np.hypot(tx - cx, ty - cy) for tx, ty in cands0), default=1e9)
                if d0 < HIT_PX:
                    base_trk[key][0] += 1
                    continue
                touching = [k for k in grown0 if k != name and name in grown0 and np.any(grown0[name] & grown0[k])]
                merged_gt = meta.get(name, {}).get(i, {}).get("merged", False)
                cause = ("overlap" if touching or merged_gt else "partial" if key == "partial" else
                         "offset" if d0 < OFFSET_PX else "lost")
                base_trk["misses"][cause] += 1
                if cause == "overlap" and (track_state[name][-1] or "").endswith("hit"):
                    fixed += 1
            if fixed > bcase["merge"][0]:
                bcase["merge"] = (fixed, dict(i=i, before=mark_gt(panels0["input"], i),
                                              after=mark_gt(panels["input"], i)))
        i += 1
    cap.release()

    # ---- 사례 이미지 저장
    cases = {}
    if best["shadow"][1]:
        b = best["shadow"][1]
        _save(os.path.join(out_dir, "shadow_src.jpg"), b["src"])
        _save(os.path.join(out_dir, "shadow_before.jpg"), b["raw"])
        _save(os.path.join(out_dir, "shadow_after.jpg"), b["fixed"])
        _save(os.path.join(out_dir, "diff_error.jpg"), b["diff"])      # ① 프레임 차분 (같은 장면)
        _save(os.path.join(out_dir, "final_error.jpg"), b["final"])    # ② 최종 마스크 (같은 장면)
        cases["shadow"] = {"frame": b["i"], "fp_removed_px": best["shadow"][0]}
        cases["compare"] = {"frame": b["i"]}
    if (best["shadow"][0] <= 0 or not mt.cfg.shadow_removal) and compare_best[1]:
        # 그림자 제거로 줄어든 잘못 잡은 픽셀이 없음(그림자 제거를 껐거나 효과 없음) → 물체가 가장 많이 보이는 장면으로
        b = compare_best[1]
        _save(os.path.join(out_dir, "diff_error.jpg"), b["diff"])
        _save(os.path.join(out_dir, "final_error.jpg"), b["final"])
        cases.pop("shadow", None)
        cases["compare"] = {"frame": b["i"]}
    for key, files in (("noise", ("before", "after")), ("shadow_hurt", ("before", "after")),
                       ("merge", ("before", "after")), ("edge", ("input", "mask"))):
        val, b = bcase[key]
        if b is None or val <= 0:
            continue
        for f in files:
            _save(os.path.join(out_dir, f"{key}_{f}.jpg"), b[f])
        cases[key] = {"frame": b["i"], "value": int(val)}
    if best["split"][1]:
        b = best["split"][1]
        box = _crop_around(*b["center"], W, H, 120, 90)
        _save(os.path.join(out_dir, "split_before.jpg"), b["before"], box)
        _save(os.path.join(out_dir, "split_after.jpg"), b["after"], box)
        cases["split"] = {"frame": b["i"], "pieces_before": b["n_before"], "pieces_after": b["n_after"]}
    if best["overlap"][1]:
        b = best["overlap"][1]
        box = _crop_around(*b["center"], W, H, 200, 150)
        _save(os.path.join(out_dir, "overlap_input.jpg"), b["input"], box)
        _save(os.path.join(out_dir, "overlap_merged.jpg"), b["merged"], box)
        cases["overlap"] = {"frame": b["i"], "object": b["name"], "other": b["other"], "pieces": b["pieces"]}
    if flow_img:
        box = _crop_around(*flow_img["center"], W, H, 90, 70)
        _save(os.path.join(out_dir, "flow_person_pixel.jpg"), flow_img["pixel"], box)     # 이전: 다리가 빨강
        _save(os.path.join(out_dir, "flow_person_object.jpg"), flow_img["object"], box)   # 지금: 한 색
        cases["flow_person"] = {"frame": flow_img["i"]}
    if "early" in warm and "late" in warm:
        _save(os.path.join(out_dir, "warmup_early.jpg"), warm["early"]["img"])
        _save(os.path.join(out_dir, "warmup_late.jpg"), warm["late"]["img"])
        cases["warmup"] = {"early_frame": warm["early"]["i"], "late_frame": warm["late"]["i"],
                           "early_f1": warm["early"]["f1"], "late_f1": warm["late"]["f1"]}

    # ---- 요약 숫자
    def mean(xs):
        xs = [x for x in xs if x is not None]
        return float(np.mean(xs)) if xs else None

    tracking = {}
    for name, states in track_state.items():
        full = [s for s in states if s in ("hit", "miss")]
        part = [s for s in states if s and s.startswith("partial_")]
        tracking[name] = {
            "full_frames": len(full), "full_success": (full.count("hit") / len(full)) if full else None,
            "partial_frames": len(part), "partial_success": (part.count("partial_hit") / len(part)) if part else None,
            "misses": {c: miss_cause[name].count(c) for c in CAUSES},
        }
    # 속도 요약: 같은 프레임(정답·광류·칼만이 모두 있는 프레임)끼리 비교
    def speed_summary(sp):
        keys = ("object", "pixel", "kalman")
        rows = [r for r in zip(sp["gt"], *(sp[k] for k in keys)) if r[0] and None not in r]
        if not rows:
            return None
        g = np.array([r[0] for r in rows])
        out = {"frames": len(rows), "gt_mean": float(g.mean())}
        for j, key in enumerate(keys, start=1):
            v = np.array([r[j] for r in rows])
            out[key] = {
                "median": float(np.median(v)),
                "median_error": float(abs(np.median(v) - g.mean()) / g.mean()),   # metrics.py 와 같은 정의
                "frame_error": float(np.mean(np.abs(v - g) / g)),                 # 프레임별 상대 오차의 평균
            }
        for mode in ("object", "pixel"):                                          # ⑤ 색 구간 일치율
            d = sp[f"bins_{mode}"]
            out[mode]["color_same"] = sum(1 for x in d if x == 0) / len(d) if d else None
            out[mode]["color_near"] = sum(1 for x in d if x <= 1) / len(d) if d else None
        return out

    speed_compare = {}
    for name, sp in speed.items():
        s = speed_summary(sp)
        if s:
            speed_compare[name] = s

    # ---- 종류별로 묶기 (CDnet 처럼 "car001", "car002" … 여러 대 → "car" 하나로. 합성 영상은 그대로)
    groups = {}
    for name in objs:
        groups.setdefault(object_category(name), []).append(name)
    single = all(len(v) == 1 for v in groups.values())
    if single:
        g_speeds = {n: {k: v for k, v in sp.items() if k in ("gt", "object", "pixel", "kalman")} for n, sp in speed.items()}
        g_compare, g_states, g_causes, g_tracking = speed_compare, track_state, miss_cause, tracking
        rename = {n: c for c, ns in groups.items() for n in ns}
        g_speeds = {rename[n]: v for n, v in g_speeds.items()}
        g_compare = {rename[n]: v for n, v in g_compare.items()}
        g_states = {rename[n]: v for n, v in g_states.items()}
        g_causes = {rename[n]: v for n, v in g_causes.items()}
        g_tracking = {rename[n]: v for n, v in g_tracking.items()}
    else:
        g_speeds, g_compare, g_states, g_causes, g_tracking = {}, {}, {}, {}, {}
        for cat, names in groups.items():
            # 프레임별 속도 그래프: 정답 속도가 있는 물체들의 평균 (같은 물체들끼리 평균해 비교가 맞게)
            series = {k: [] for k in ("gt", "object", "pixel", "kalman")}
            for t in range(i):
                have = [n for n in names if speed[n]["gt"][t] is not None]
                for k in series:
                    vals = [speed[n][k][t] for n in have if speed[n][k][t] is not None]
                    series[k].append(round(float(np.mean(vals)), 1) if vals else None)
            g_speeds[cat] = series
            # 속도 요약: 프레임 비교는 모두 모아서, "오차"는 물체마다 계산한 뒤 중앙값 (빠른 차·느린 차를 섞지 않음)
            per = [speed_compare[n] for n in names if n in speed_compare and speed_compare[n]["frames"] >= 10]
            if per:
                pooled = {"frames": sum(p["frames"] for p in per), "objects": len(per),
                          "gt_mean": float(np.mean([p["gt_mean"] for p in per]))}
                for key in ("object", "pixel", "kalman"):
                    pooled[key] = {
                        "median": float(np.median([p[key]["median"] for p in per])),
                        "median_error": float(np.median([p[key]["median_error"] for p in per])),
                        "frame_error": float(np.average([p[key]["frame_error"] for p in per],
                                                        weights=[p["frames"] for p in per])),
                    }
                for mode in ("object", "pixel"):
                    d = [x for n in names for x in speed[n][f"bins_{mode}"]]
                    pooled[mode]["color_same"] = sum(1 for x in d if x == 0) / len(d) if d else None
                    pooled[mode]["color_near"] = sum(1 for x in d if x <= 1) / len(d) if d else None
                g_compare[cat] = pooled
            # 프레임별 추적 결과: 평가한 차가 모두 성공이면 성공, 하나라도 실패면 실패(원인 = 그 차의 원인)
            states, causes = [], []
            for t in range(i):
                st = [(track_state[n][t], miss_cause[n][t]) for n in names if track_state[n][t] is not None]
                if not st:
                    states.append(None)
                    causes.append(None)
                    continue
                miss = [c for s, c in st if s.endswith("miss")]
                part = any(s.startswith("partial_") for s, _ in st)
                states.append(("partial_" if part else "") + ("miss" if miss else "hit"))
                causes.append(miss[0] if miss else None)
            g_states[cat], g_causes[cat] = states, causes
            # 보이는 정도별 성공률: 차-프레임 단위로 모두 합침
            full_n = sum(tracking[n]["full_frames"] for n in names)
            part_n = sum(tracking[n]["partial_frames"] for n in names)
            g_tracking[cat] = {
                "full_frames": full_n,
                "full_success": (sum((tracking[n]["full_success"] or 0) * tracking[n]["full_frames"] for n in names)
                                 / full_n) if full_n else None,
                "partial_frames": part_n,
                "partial_success": (sum((tracking[n]["partial_success"] or 0) * tracking[n]["partial_frames"]
                                        for n in names) / part_n) if part_n else None,
                "misses": {c: sum(tracking[n]["misses"][c] for n in names) for c in CAUSES},
                "objects": len(names),
            }

    summary = {
        "frames": i, "fps": fps, "warmup": warmup, "size": [W, H], "vmax": vmax,
        "speed_mode": mt.cfg.speed_mode,      # 화면 색에 실제로 쓰인 방식
        "eval": opts,
        "config": dataclasses.asdict(mt.cfg),          # 이 분석에 쓴 설정 (웹 설명 문구가 읽음)
        "scale": mt.p.s,                               # 크기 매개변수 배율 (처리 가로 / 960)
        "speeds": g_speeds,
        "speed_compare": g_compare,
        "per_frame_f1": {n: [None if v is None else round(v, 4) for v in vs] for n, vs in f1.items()},
        "warmup_f1": {"before": mean(f1["final"][:warmup]), "after": mean(f1["final"][warmup:])},
        "track_states": g_states,
        "miss_causes": g_causes,
        "tracking_by_visibility": g_tracking,
        "baseline": None if mt0 is None else {   # 비교 기준(개선 전) 설정으로 같은 기준으로 잰 값
            "config": dataclasses.asdict(mt0.cfg),
            "segmentation": base_scorer.summary(),
            "tracking": {
                "success": ((base_trk["full"][0] + base_trk["partial"][0]) /
                            max(1, base_trk["full"][1] + base_trk["partial"][1])),
                "full_success": base_trk["full"][0] / base_trk["full"][1] if base_trk["full"][1] else None,
                "partial_success": base_trk["partial"][0] / base_trk["partial"][1] if base_trk["partial"][1] else None,
                "misses": base_trk["misses"],
                "tracks_made": len({t.id for t in mt0.tracker.tracks + mt0.tracker.finished}),
            },
        },
        "fp_far": None if mt0 is None else {     # 잘못 잡은 픽셀 중 물체에서 먼 곳의 비율 (개선 전 → 지금)
            k: (v[0] / v[1] if v[1] else None) for k, v in fp_far.items()},
        "fp_far_px": far_px,
        "tracks_made": len({t.id for t in mt.tracker.tracks + mt.tracker.finished}),
        "instances": None if single else {     # 물체(차) 한 대씩의 값
            n: {"category": object_category(n), "tracking": tracking[n], "speed": speed_compare.get(n)} for n in objs},
        "person_pieces": {k: mean(v) for k, v in pieces.items()},
        "person_pieces_multi": {k: (sum(1 for x in v if x > 1) / len(v) if v else None) for k, v in pieces.items()},
        "cases": cases,
        "colors": {"tp": "흰색", "fp": "빨강", "fn": "하늘색"},
    }
    with open(os.path.join(out_dir, "analysis.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False)
    return summary


def main():
    ap = argparse.ArgumentParser(description="성능 검증·실패 사례 분석")
    ap.add_argument("name", help="examples.json 의 예시 이름")
    ap.add_argument("-o", "--out", default=None, help="출력 폴더 (기본: outputs/analysis/<이름>)")
    args = ap.parse_args()
    with open(os.path.join(ROOT, "examples.json"), encoding="utf-8") as f:
        ex = next(e for e in json.load(f)["examples"] if e["name"] == args.name)
    if not (ex.get("gt") and ex.get("gt_objects")):
        sys.exit("정답 마스크(gt)와 정답 물체 CSV(gt_objects)가 있는 예시만 분석할 수 있습니다")
    out = args.out or os.path.join(ROOT, "outputs", "analysis", args.name)
    s = analyze(os.path.join(ROOT, ex["video"]), os.path.join(ROOT, ex["gt"]), os.path.join(ROOT, ex["gt_objects"]),
                out, Config(**ex.get("config", {})), warmup=ex.get("warmup", 30), eval_opts=ex.get("eval"))
    show = {k: v for k, v in s.items() if k not in ("per_frame_f1", "track_states", "miss_causes", "speeds")}
    print(json.dumps(show, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
