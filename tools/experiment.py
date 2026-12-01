"""
설정(Config)을 바꿔 가며 같은 예시를 처리하고 지표를 표로 비교 (보고서 "성능 평가·개선" 근거)

  python tools/experiment.py highway --preset fix
  python tools/experiment.py highway --variants my_variants.json   # {"이름": {Config 바꿀 값}, ...}

영상 파일은 만들지 않고 지표만 계산한다. 결과는 docs/experiments/YYYYMMDD-exp-<예시>-<preset>.json 에 저장.
비교 지표: 움직임 분리 4단계의 정밀도·재현율·F1·IoU, 추적 성공률·트랙 수·ID 스위치, 칼만 속도 오차, 처리 fps
"""
import argparse
import datetime
import json
import os
import sys
import time

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from motiontrace.pipeline import MotionTrace, Config, Segmenter      # noqa: E402
from motiontrace.metrics import MaskScorer, evaluate_tracking, EVAL_DEFAULTS   # noqa: E402

# highway 움직임 분리 개선 결과 (recall 묶음의 M): 열림 9, MOG2 임계값 32, 흐림 5, 그림자 제거 끔
SEG_P = {"open_ksize": 9, "mog_var_threshold": 32, "pre_blur": 5, "shadow_removal": False}

# 미리 정한 실험 묶음. 앞쪽 변형부터 하나씩 바꿈 (무엇이 효과를 냈는지 구분하려고)
PRESETS = {
    "fix": {
        "A 이전 설정 (크기 고정)": {"ref_width": 0},
        "B 크기 맞춤": {},
        "C 크기 맞춤 + 구멍 채우기 끔": {"fill_holes": False},
        "D C + 그림자 기준 0.7": {"fill_holes": False, "shadow_threshold": 0.7},
        "E C + 그림자 기준 0.8": {"fill_holes": False, "shadow_threshold": 0.8},
    },
    # 잘못 잡은 픽셀의 74%가 차에서 먼 곳(나무 잎, 도로의 작은 점 잡음) → 잡음 줄이기
    "noise": {
        "B 크기 맞춤": {},
        "F B + 열림 커널 9 (320px에서 3)": {"open_ksize": 9},
        "G F + MOG2 임계값 32": {"open_ksize": 9, "mog_var_threshold": 32},
        "H F + MOG2 임계값 50": {"open_ksize": 9, "mog_var_threshold": 50},
        "I G + 흐림 5": {"open_ksize": 9, "mog_var_threshold": 32, "pre_blur": 5},
        "J H + 흐림 5": {"open_ksize": 9, "mog_var_threshold": 50, "pre_blur": 5},
    },
    # I 에서 재현율이 0.71 로 떨어짐 → 어두운 차체를 그림자로 지우는지, 닫힘이 모자란지 확인
    "recall": {
        "I 잡음 줄이기": {"open_ksize": 9, "mog_var_threshold": 32, "pre_blur": 5},
        "K I + 그림자 기준 0.7": {"open_ksize": 9, "mog_var_threshold": 32, "pre_blur": 5, "shadow_threshold": 0.7},
        "L I + 그림자 기준 0.8": {"open_ksize": 9, "mog_var_threshold": 32, "pre_blur": 5, "shadow_threshold": 0.8},
        "M I + 그림자 제거 안 함": {"open_ksize": 9, "mog_var_threshold": 32, "pre_blur": 5, "shadow_threshold": 0.99},
        "N K + 닫힘 커널 13": {"open_ksize": 9, "mog_var_threshold": 32, "pre_blur": 5, "shadow_threshold": 0.7,
                           "close_ksize": 13},
        "O K + 구멍 채우기 끔": {"open_ksize": 9, "mog_var_threshold": 32, "pre_blur": 5, "shadow_threshold": 0.7,
                           "fill_holes": False},
    },
    # 움직임 분리는 P(=M)로 고정하고 추적기 매개변수 조정 (값은 960px 기준, 320px 에서는 1/3)
    "track": {
        "P 분리 개선 (그림자 제거 끔)": {**SEG_P},
        "Q P + 묶는 닫힘 13": {**SEG_P, "merge_ksize": 13},
        "R P + 묶는 닫힘 1 (안 묶음)": {**SEG_P, "merge_ksize": 1},
        "S P + 추적 최소 면적 300": {**SEG_P, "det_min_area": 300},
        "T Q + 최소 면적 300": {**SEG_P, "merge_ksize": 13, "det_min_area": 300},
        "U T + 중복 거리 24": {**SEG_P, "merge_ksize": 13, "det_min_area": 300, "dup_px": 24},
    },
}


def run_variant(video, gt_dir, gt_objects, cfg, warmup, max_width, eval_opts, max_frames=None):
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W0, H0 = int(cap.get(3)), int(cap.get(4))
    scale = min(1.0, max_width / W0)
    W, H = int(W0 * scale) // 2 * 2, int(H0 * scale) // 2 * 2
    mt = MotionTrace(W, H, fps, cfg)
    gts = sorted(os.path.join(gt_dir, f) for f in os.listdir(gt_dir) if f.endswith(".png")) if gt_dir else []
    scorer = MaskScorer(Segmenter.NAMES)
    log, i, t0 = [], 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and i >= max_frames):
            break
        if scale != 1.0:
            frame = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
        _, masks, tracks = mt.process(frame)
        for t in tracks:
            log.append((i, t["id"], t["cx"] / scale, t["cy"] / scale, t["speed"] / scale))
        if i < len(gts) and i >= warmup:
            gt = cv2.imread(gts[i], 0)
            if scale != 1.0:
                gt = cv2.resize(gt, (W, H), interpolation=cv2.INTER_NEAREST)
            scorer.add(masks, gt)
        i += 1
    elapsed = time.time() - t0
    out = {"frames": i, "processing_fps": i / elapsed, "segmentation": scorer.summary() if gts else None,
           "tracks_made": len({r[1] for r in log})}
    if gt_objects:
        out["tracking"] = evaluate_tracking(log, gt_objects, fps, start_frame=warmup, **eval_opts)
    return out


def main():
    ap = argparse.ArgumentParser(description="설정을 바꿔 가며 지표 비교")
    ap.add_argument("name", help="examples.json 의 예시 이름")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--preset", choices=sorted(PRESETS))
    g.add_argument("--variants", help='JSON 파일: {"이름": {Config 바꿀 값}, ...}')
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--no-archive", action="store_true")
    a = ap.parse_args()

    with open(os.path.join(ROOT, "examples.json"), encoding="utf-8") as f:
        ex = next(e for e in json.load(f)["examples"] if e["name"] == a.name)
    if a.preset:
        variants, tag = PRESETS[a.preset], a.preset
    else:
        with open(a.variants, encoding="utf-8") as f:
            variants = json.load(f)
        tag = os.path.splitext(os.path.basename(a.variants))[0]
    p = lambda k: os.path.join(ROOT, ex[k]) if ex.get(k) else None
    eval_opts = {**EVAL_DEFAULTS, **ex.get("eval", {})}
    base_cfg = ex.get("config", {})

    results = {}
    head = f"{'변형':<28} {'정밀도':>6} {'재현율':>6} {'F1':>6} {'IoU':>6} | {'추적':>5} {'트랙':>4} {'ID스위치':>6} {'fps':>6}"
    print(head)
    print("-" * len(head))
    for vname, over in variants.items():
        cfg = Config(**{**base_cfg, **over})
        r = run_variant(p("video"), p("gt"), p("gt_objects"), cfg, ex.get("warmup", 30), 960, eval_opts,
                        a.max_frames)
        r["config"] = over
        results[vname] = r
        s = (r["segmentation"] or {}).get("final", {})
        trk = r.get("tracking") or {}
        objs = trk.get("objects", {})
        succ = "/".join(f"{o['success_rate'] * 100:.0f}" for o in objs.values() if o.get("success_rate") is not None)
        print(f"{vname:<28} {s.get('precision', 0):6.3f} {s.get('recall', 0):6.3f} {s.get('f1', 0):6.3f} "
              f"{s.get('iou', 0):6.3f} | {succ:>5} {r['tracks_made']:>4} {trk.get('id_switches', '-'):>6} "
              f"{r['processing_fps']:6.1f}", flush=True)

    if not a.no_archive:
        d = os.path.join(ROOT, "docs", "experiments")
        os.makedirs(d, exist_ok=True)
        base = os.path.join(d, f"{datetime.date.today():%Y%m%d}-exp-{a.name}-{tag}")
        dst, n = base + ".json", 2
        while os.path.exists(dst):
            dst, n = f"{base}-{n}.json", n + 1
        with open(dst, "w", encoding="utf-8") as f:
            json.dump({"example": a.name, "eval": eval_opts, "results": results}, f, ensure_ascii=False, indent=2)
        print(f"저장: {os.path.relpath(dst, ROOT)}")


if __name__ == "__main__":
    main()
