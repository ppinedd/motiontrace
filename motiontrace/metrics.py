"""성능 검증: 마스크 정확도(정밀도·재현율·F1·IoU)와 추적 성능(성공률·ID 스위치·속도 오차)"""
import csv
import re
import numpy as np

# 정답 마스크 값: 0 = 배경, 1~254 = 물체(합성 영상은 1 사람, 2 자동차, 3 공), 255 = 채점에서 뺄 픽셀
# (CDnet의 "평가 영역 밖"·"경계 불확실" 픽셀을 tools/import_cdnet.py가 255로 바꿔 둠)
GT_IGNORE = 255


def gt_split(gt):
    """정답 마스크 → (물체 여부, 채점할 픽셀 여부)"""
    valid = gt != GT_IGNORE
    return (gt > 0) & valid, valid


class MaskScorer:
    """여러 방법의 마스크를 정답 마스크와 픽셀 단위로 누적 비교 (채점 제외 픽셀은 세지 않음)"""

    def __init__(self, names):
        self.names = list(names)
        self.c = {n: np.zeros(3) for n in self.names}        # TP, FP, FN

    def add(self, masks, gt):
        g, valid = gt_split(gt)
        for n in self.names:
            p = (masks[n] > 0) & valid
            self.c[n] += (np.sum(p & g), np.sum(p & ~g), np.sum(~p & g))

    @staticmethod
    def frame_f1(mask, gt):
        g, valid = gt_split(gt)
        p = (mask > 0) & valid
        tp = np.sum(p & g)
        return float(2 * tp / (2 * tp + np.sum(p & ~g) + np.sum(~p & g) + 1e-9))

    def summary(self):
        out = {}
        for n, (tp, fp, fn) in self.c.items():
            pr, rc = tp / (tp + fp + 1e-9), tp / (tp + fn + 1e-9)
            out[n] = {"precision": pr, "recall": rc, "f1": 2 * pr * rc / (pr + rc + 1e-9),
                      "iou": tp / (tp + fp + fn + 1e-9)}
        return out


EVAL_DEFAULTS = {"hit_px": 40, "min_area": 800}    # 정답 중심에서 hit_px 안이면 성공, min_area 미만은 평가 안 함


def object_category(name):
    """물체 이름 → 종류: "car007" → "car", "person" → "person" (끝의 숫자를 뗌)"""
    return re.sub(r"\d+$", "", name) or name


def evaluate_tracking(track_log, gt_csv, fps, start_frame=30, min_area=800, hit_px=40):
    """track_log: [(frame, id, cx, cy, speed)], gt_csv: frame,id,name,cx,cy,area[,speed]
    speed 열이 있으면 그 값(정답 속도, px/s)을 쓰고, 없으면 크게 보이는 프레임의 중심 이동으로 계산.
    결과는 물체 종류별로 묶음 (합성 영상처럼 종류마다 물체가 하나면 그 물체의 값 그대로)."""
    with open(gt_csv) as f:
        rows = list(csv.DictReader(f))
    by_frame = {}
    for fr, tid, cx, cy, v in track_log:
        by_frame.setdefault(fr, []).append((tid, cx, cy, v))
    objs, gt_speed = {}, {}
    for r in rows:
        objs.setdefault((r["id"], r["name"]), []).append(
            (int(r["frame"]), float(r["cx"]), float(r["cy"]), int(r["area"])))
        if r.get("speed"):
            gt_speed.setdefault((r["id"], r["name"]), []).append(float(r["speed"]))
    per_obj, switches = {}, 0
    for (oid, name), obs in objs.items():
        if (oid, name) in gt_speed:
            sp = gt_speed[(oid, name)]
        else:
            full = [o for o in obs if o[3] > 0.8 * max(x[3] for x in obs)]
            sp = [np.hypot(b[1] - a[1], b[2] - a[2]) * fps for a, b in zip(full[:-1], full[1:]) if b[0] == a[0] + 1]
        hit = vis = 0
        last, vs = None, []
        for fr, cx, cy, area in obs:
            if fr < start_frame or area < min_area:
                continue
            vis += 1
            cands = by_frame.get(fr, [])
            if not cands:
                continue
            tid, tx, ty, v = min(cands, key=lambda c: np.hypot(c[1] - cx, c[2] - cy))
            if np.hypot(tx - cx, ty - cy) < hit_px:
                hit += 1
                vs.append(v)
                if last is not None and tid != last:
                    switches += 1
                last = tid
        gt_v = float(np.mean(sp)) if sp else float("nan")
        mv = float(np.median(vs)) if vs else float("nan")
        per_obj[name] = {"success_rate": hit / vis if vis else float("nan"), "speed_px_s": mv,
                         "gt_speed_px_s": gt_v, "speed_error": abs(mv - gt_v) / gt_v if vs and sp else float("nan"),
                         "hits": hit, "frames": vis}

    # 종류별로 묶기: 성공률 = 모든 물체의 (성공 프레임 합 / 평가 프레임 합), 속도 오차 = 물체별 오차의 중앙값
    result = {}
    for cat in dict.fromkeys(object_category(n) for n in per_obj):
        members = {n: o for n, o in per_obj.items() if object_category(n) == cat}
        if len(members) == 1:
            o = next(iter(members.values()))
            result[cat] = {k: o[k] for k in ("success_rate", "speed_px_s", "gt_speed_px_s", "speed_error")}
            continue
        vis = sum(o["frames"] for o in members.values())
        errs = [o["speed_error"] for o in members.values() if not np.isnan(o["speed_error"])]
        result[cat] = {
            "success_rate": sum(o["hits"] for o in members.values()) / vis if vis else float("nan"),
            "speed_px_s": float(np.nanmedian([o["speed_px_s"] for o in members.values()])) if errs else float("nan"),
            "gt_speed_px_s": float(np.nanmedian([o["gt_speed_px_s"] for o in members.values()])) if errs else float("nan"),
            "speed_error": float(np.median(errs)) if errs else float("nan"),
            "count": len(members), "evaluated": sum(1 for o in members.values() if o["frames"]),
        }
    out = {"objects": result, "id_switches": switches}
    if len(per_obj) > len(result):                       # 종류 하나에 물체가 여럿이면 물체별 값도 남김
        out["instances"] = per_obj
    return _nan_to_none(out)


def _nan_to_none(x):
    """JSON에 NaN을 쓰면 브라우저가 읽지 못하므로 null 로"""
    if isinstance(x, dict):
        return {k: _nan_to_none(v) for k, v in x.items()}
    if isinstance(x, float) and np.isnan(x):
        return None
    return x
