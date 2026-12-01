"""
CDnet 2014 영상 1개(프레임 JPG + 정답 PNG 폴더) → MotionTrace 입력 형식으로 변환

  출력: <out>/video.mp4        프레임을 이어 붙인 영상 (H.264, 거의 무손실)
        <out>/gt/0000.png ...  정답 마스크: 0 = 배경, 1~253 = 물체 번호(차 한 대마다 다른 값),
                               254 = 번호 없는 작은 물체, 255 = 채점 제외
        <out>/gt_objects.csv   물체별 정답 위치·면적·속도 (추적 성공률·속도 오차 계산용)
        <out>/info.json        원본 프레임 구간·채점 구간·값 변환 규칙

CDnet 정답 값 → 변환 값
  0 (배경), 50 (그림자)            → 0   그림자는 물체가 아님 (CDnet 규칙)
  255 (움직이는 물체)              → 물체 번호 (아래)
  85 (평가 영역 밖), 170 (경계 불확실) → 255  채점에서 뺌 (CDnet 공식 채점과 같음)
  temporalROI 밖 프레임             → 전부 255  (정답이 없는 배경 학습 구간)

물체 위치·속도 정답 (CDnet에는 없으므로 정답 마스크에서 만듦)
  - 프레임마다 정답 물체 픽셀을 덩어리로 나눔 (면적 min_area 이상)
  - 앞 프레임 덩어리의 중심 + 속도로 예측한 위치에 가장 가까운 덩어리와 이음 (gate px 이내, 1:1)
  - 앞 프레임의 물체 2개 이상이 한 덩어리 근처에 있으면 merged=1 (정답에서도 차가 붙어 한 덩어리)
  - 덩어리 상자가 화면 가장자리에 닿으면 partial=1 (일부만 보임)
  - 정답 속도 = 중심이 앞뒤 2프레임 사이(4프레임 간격) 움직인 거리 × fps / 4 (px/s)
    그 5프레임이 모두 merged·partial 이 아니고 면적이 프레임마다 25% 넘게 바뀌지 않을 때만 계산
    (중심 흔들림을 줄이려고 4프레임 간격. 멀리서 붙은 채 들어온 두 차가 갈라질 때 중심이 튀는 것을 뺌)
  한계: 처음부터 붙어 있던 두 차는 한 물체로 잡힘 (정답 마스크 자체가 한 덩어리)

사용: python tools/import_cdnet.py data/cdnet/highway -o data/cdnet/highway_clip --start 410 --frames 600
출처: Y. Wang et al., "CDnet 2014: An Expanded Change Detection Benchmark Dataset", CVPRW 2014 (changedetection.net)
"""
import argparse
import csv
import json
import os
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from motiontrace.metrics import GT_IGNORE          # noqa: E402
from motiontrace.run import _ffmpeg_path           # noqa: E402

LUT = np.full(256, GT_IGNORE, np.uint8)
LUT[0] = LUT[50] = 0
LUT[255] = 1
SMALL_LABEL = 254           # 번호를 붙이지 않은 작은 물체 (그래도 물체로 채점)
MAX_LABEL = 253             # 물체 번호는 1~253 을 돌려 씀
SPEED_HALF = 2              # 정답 속도: 앞뒤 2프레임 (4프레임 간격)


def extract_objects(masks, fps, min_area=40, gate=20.0, min_frames=10, border=2):
    """정답 마스크(0/1/255) 목록 → (물체 번호를 칠한 마스크 목록, 물체 행 목록)"""
    H, W = masks[0].shape
    tracks, next_id = {}, 1
    ids_img, rows = [], []
    for t, m in enumerate(masks):
        fg = (m == 1).astype(np.uint8)
        n, cc, stats, cent = cv2.connectedComponentsWithStats(fg, connectivity=8)
        comps = [k for k in range(1, n) if stats[k, cv2.CC_STAT_AREA] >= min_area]
        alive = {i: tr for i, tr in tracks.items() if tr["last"] == t - 1}
        pairs = []
        for k in comps:
            for i, tr in alive.items():
                d = np.hypot(cent[k][0] - (tr["cx"] + tr["vx"]), cent[k][1] - (tr["cy"] + tr["vy"]))
                if d < gate:
                    pairs.append((d, k, i))
        near_count = {}
        for _, k, _ in pairs:
            near_count[k] = near_count.get(k, 0) + 1
        assign, used = {}, set()
        for d, k, i in sorted(pairs):
            if k not in assign and i not in used:
                assign[k] = i
                used.add(i)
        ids = np.zeros((H, W), np.int32)
        ids[fg > 0] = -1                                    # 번호 없는 작은 물체
        for k in comps:
            cx, cy = float(cent[k][0]), float(cent[k][1])
            i = assign.get(k)
            if i is None:
                i, next_id = next_id, next_id + 1
                tracks[i] = dict(cx=cx, cy=cy, vx=0.0, vy=0.0, last=t)
            else:
                tr = tracks[i]
                tr.update(vx=0.5 * tr["vx"] + 0.5 * (cx - tr["cx"]), vy=0.5 * tr["vy"] + 0.5 * (cy - tr["cy"]),
                          cx=cx, cy=cy, last=t)
            x, y, w, h, a = stats[k]
            partial = x <= border or y <= border or x + w >= W - border or y + h >= H - border
            ids[cc == k] = i
            rows.append(dict(frame=t, id=i, cx=cx, cy=cy, area=int(a), partial=int(partial),
                             merged=int(near_count.get(k, 0) >= 2)))
        ids_img.append(ids)

    # 너무 짧은 물체(잡음·잠깐 갈라진 조각)는 번호 없이 "작은 물체"로
    count = {}
    for r in rows:
        count[r["id"]] = count.get(r["id"], 0) + 1
    keep = sorted(i for i, c in count.items() if c >= min_frames)
    new_id = {i: j + 1 for j, i in enumerate(keep)}         # 1, 2, 3 ... 로 다시 번호
    rows = [dict(r, id=new_id[r["id"]]) for r in rows if r["id"] in new_id]

    # 정답 속도 (앞뒤 SPEED_HALF 프레임 중심 이동)
    by_obj = {}
    for r in rows:
        by_obj.setdefault(r["id"], {})[r["frame"]] = r
    for obs in by_obj.values():
        for t, r in obs.items():
            win = [obs.get(t + d) for d in range(-SPEED_HALF, SPEED_HALF + 1)]
            ok = all(w is not None and not w["partial"] and not w["merged"] for w in win)
            # 면적이 한 프레임에 25% 넘게 바뀌면 붙어 있던 차가 갈라지거나 붙은 것 → 중심이 튐 → 빼기
            ok = ok and all(0.8 <= b["area"] / a["area"] <= 1.25 for a, b in zip(win[:-1], win[1:]))
            r["speed"] = (round(float(np.hypot(win[-1]["cx"] - win[0]["cx"], win[-1]["cy"] - win[0]["cy"])
                                     * fps / (2 * SPEED_HALF)), 2) if ok else "")

    labels = []
    for m, ids in zip(masks, ids_img):
        out = m.copy()
        out[ids == -1] = SMALL_LABEL
        for i in np.unique(ids[ids > 0]):
            out[ids == i] = (new_id[i] - 1) % MAX_LABEL + 1 if i in new_id else SMALL_LABEL
        labels.append(out)
    for r in rows:
        r["label"] = (r["id"] - 1) % MAX_LABEL + 1
        r["name"] = f"car{r['id']:03d}"
    return labels, rows


def convert(src, out, start=1, frames=None, fps=30.0, min_area=40, gate=20.0):
    with open(os.path.join(src, "temporalROI.txt")) as f:
        roi_start, roi_end = map(int, f.read().split()[:2])
    names = sorted(n for n in os.listdir(os.path.join(src, "input")) if n.endswith(".jpg"))
    last = len(names) if frames is None else min(len(names), start + frames - 1)
    idx = list(range(start, last + 1))                     # CDnet 프레임 번호는 1부터
    os.makedirs(os.path.join(out, "gt"), exist_ok=True)

    scored, masks = 0, []
    for n in idx:
        g = cv2.imread(os.path.join(src, "groundtruth", f"gt{n:06d}.png"), 0)
        if g is None:
            raise FileNotFoundError(f"정답 없음: gt{n:06d}.png")
        masks.append(LUT[g] if roi_start <= n <= roi_end else np.full_like(g, GT_IGNORE))
        scored += roi_start <= n <= roi_end
    labels, rows = extract_objects(masks, fps, min_area=min_area, gate=gate)
    for k, g in enumerate(labels):
        cv2.imwrite(os.path.join(out, "gt", f"{k:04d}.png"), g)
    cols = ["frame", "id", "name", "cx", "cy", "area", "label", "partial", "merged", "speed"]
    with open(os.path.join(out, "gt_objects.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        for r in sorted(rows, key=lambda r: (r["frame"], r["id"])):
            wr.writerow({c: (round(r[c], 2) if isinstance(r[c], float) else r[c]) for c in cols})

    # 프레임 번호가 이어진 JPG → ffmpeg로 영상 (crf 12: 압축 잡음이 배경 차분에 끼지 않게)
    ffmpeg = _ffmpeg_path()
    if not ffmpeg:
        raise RuntimeError("ffmpeg를 찾지 못함 (pip install imageio-ffmpeg)")
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", str(fps), "-start_number", str(start),
                    "-i", os.path.join(src, "input", "in%06d.jpg"), "-frames:v", str(len(idx)),
                    "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", os.path.join(out, "video.mp4")],
                   check=True)
    info = {"source": os.path.basename(os.path.normpath(src)), "frames": [idx[0], idx[-1]], "fps": fps,
            "temporal_roi": [roi_start, roi_end], "scored_frames": scored,
            "objects": len({r["id"] for r in rows}), "object_rows": len(rows),
            "speed_rows": sum(1 for r in rows if r["speed"] != ""),
            "merged_rows": sum(r["merged"] for r in rows), "partial_rows": sum(r["partial"] for r in rows),
            "object_params": {"min_area": min_area, "gate": gate},
            "gt_values": "0=배경(원래 0·50 그림자), 1~253=물체 번호(원래 255), 254=번호 없는 작은 물체, "
                         "255=채점 제외(원래 85·170, 채점 구간 밖)"}
    with open(os.path.join(out, "info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    return info


def main():
    ap = argparse.ArgumentParser(description="CDnet 2014 영상 → MotionTrace 입력 형식")
    ap.add_argument("src", help="CDnet 영상 폴더 (input/, groundtruth/, temporalROI.txt)")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--start", type=int, default=1, help="시작 프레임 번호 (1부터)")
    ap.add_argument("--frames", type=int, default=None, help="사용할 프레임 수")
    ap.add_argument("--fps", type=float, default=30.0, help="CDnet은 fps를 따로 적지 않음 → 기본 30")
    ap.add_argument("--min-area", type=int, default=40, help="물체로 셀 정답 덩어리 최소 면적(px)")
    ap.add_argument("--gate", type=float, default=20.0, help="프레임 사이 같은 물체로 이을 최대 거리(px)")
    a = ap.parse_args()
    print(json.dumps(convert(a.src, a.out, a.start, a.frames, a.fps, a.min_area, a.gate),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
