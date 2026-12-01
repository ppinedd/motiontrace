"""
영상 1개를 처리해 결과 폴더를 만드는 함수 + CLI (웹 백엔드도 이 함수를 호출)

출력 폴더:
  input.mp4  result.mp4  diff.mp4  bgsub.mp4  flow.mp4   (브라우저 재생용 H.264)
  afterimage.png   metrics.json   tracks.csv
사용: python -m motiontrace.run samples/scene.mp4 -o outputs/demo --gt samples/gt --gt-objects samples/gt_objects.csv
"""
import argparse
import csv
import glob
import json
import os
import shutil
import subprocess
import time
import cv2

from .pipeline import MotionTrace, Config, Segmenter
from .metrics import MaskScorer, evaluate_tracking, EVAL_DEFAULTS

PANELS = ["input", "result", "diff", "bgsub", "flow"]


def _ffmpeg_path():
    """시스템에 설치된 ffmpeg → 없으면 pip 패키지 imageio-ffmpeg에 들어 있는 ffmpeg 사용"""
    path = shutil.which("ffmpeg")
    if path:
        return path
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _to_h264(src, dst):
    """OpenCV의 mp4v는 브라우저에서 재생이 안 되므로 ffmpeg로 H.264 변환"""
    ffmpeg = _ffmpeg_path()
    if ffmpeg:
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", src, "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", dst], check=True)
        os.remove(src)
    else:
        print("경고: ffmpeg를 찾지 못해 변환 없이 저장합니다 (브라우저에서 재생이 안 될 수 있음)")
        os.replace(src, dst)


def run_video(video_path, out_dir, cfg=None, gt_dir=None, gt_objects=None, warmup=30,
              max_width=960, progress=None, eval_opts=None):
    """eval_opts: 추적 채점 기준 {"hit_px": 성공 거리, "min_area": 평가할 최소 정답 면적} (원본 해상도 px)"""
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"영상을 열 수 없음: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    W, H = int(cap.get(3)), int(cap.get(4))
    scale = min(1.0, max_width / W)                # 큰 영상은 줄여서 처리 (속도)
    W, H = int(W * scale) // 2 * 2, int(H * scale) // 2 * 2

    mt = MotionTrace(W, H, fps, cfg)
    writers = {p: cv2.VideoWriter(os.path.join(out_dir, f"_{p}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
               for p in PANELS}
    gts = sorted(glob.glob(os.path.join(gt_dir, "*.png"))) if gt_dir else []
    scorer = MaskScorer(Segmenter.NAMES)
    track_log, i, t0 = [], 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if scale != 1.0:
            frame = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
        panels, masks, tracks = mt.process(frame)
        for p in PANELS:
            writers[p].write(panels[p])
        for t in tracks:
            track_log.append((i, t["id"], t["cx"] / scale, t["cy"] / scale, t["speed"] / scale))
        if i < len(gts) and i >= warmup:
            gt = cv2.imread(gts[i], 0)
            if scale != 1.0:
                gt = cv2.resize(gt, (W, H), interpolation=cv2.INTER_NEAREST)
            scorer.add(masks, gt)
        i += 1
        if progress and total:
            progress(i / total)
    elapsed = time.time() - t0
    for w in writers.values():
        w.release()
    for p in PANELS:
        _to_h264(os.path.join(out_dir, f"_{p}.mp4"), os.path.join(out_dir, f"{p}.mp4"))
    cv2.imwrite(os.path.join(out_dir, "afterimage.png"), mt.afterimage())

    with open(os.path.join(out_dir, "tracks.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "id", "cx", "cy", "speed_px_s"])
        wr.writerows([(a, b, round(c, 1), round(d, 1), round(e, 1)) for a, b, c, d, e in track_log])
    ids = sorted({r[1] for r in track_log})
    metrics = {
        "frames": i, "fps": fps, "size": [W, H], "processing_fps": i / elapsed if elapsed else None,
        "tracks": [{"id": tid, "frames": sum(r[1] == tid for r in track_log),
                    "mean_speed_px_s": sum(r[4] for r in track_log if r[1] == tid) /
                    max(1, sum(r[1] == tid for r in track_log))} for tid in ids],
    }
    if gts:
        metrics["segmentation"] = scorer.summary()
    if gt_objects:
        metrics["tracking"] = evaluate_tracking(track_log, gt_objects, fps, start_frame=warmup,
                                                **{**EVAL_DEFAULTS, **(eval_opts or {})})
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    return metrics


def main():
    ap = argparse.ArgumentParser(description="MotionTrace: 움직이는 물체를 속도색 잔상으로")
    ap.add_argument("video")
    ap.add_argument("-o", "--out", default="outputs/run")
    ap.add_argument("--gt", help="정답 마스크 폴더 (0000.png ...)")
    ap.add_argument("--gt-objects", help="정답 물체 중심 CSV")
    args = ap.parse_args()
    m = run_video(args.video, args.out, gt_dir=args.gt, gt_objects=args.gt_objects,
                  progress=lambda p: print(f"\r처리 중 {p * 100:5.1f}%", end=""))
    print()
    print(json.dumps(m, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
