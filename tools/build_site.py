"""
예시 영상들을 처리해 웹(Firebase Hosting 정적 사이트)에 올릴 결과를 만든다.

  examples.json 의 예시마다 motiontrace.run.run_video() 호출
    → outputs/site/<name>/  source.mp4(원본, 추적 상자 없음)
                           input.mp4(원본+추적) result.mp4 diff.mp4 bgsub.mp4 flow.mp4
                           afterimage.png thumb.jpg metrics.json tracks.csv
                           analysis/ (정답이 있는 예시만: analysis.json + 실패 사례 이미지, tools/analyze.py)
    → outputs/site/index.json (예시 목록)
    → docs/experiments/YYYYMMDD-site-<name>.json (지표 사본, 덮어쓰지 않음)

사용:
  python tools/build_site.py                 # 모든 예시 처리
  python tools/build_site.py --only synthetic # 한 예시만 다시 처리 (index.json은 전체로 갱신)
  python tools/build_site.py --index-only     # 처리 없이 index.json만 다시 만들기

examples.json 항목:
  name        폴더 이름 (영문 소문자·숫자·-·_)        필수
  title       화면에 보일 이름                          필수
  description 설명                                      필수
  video       입력 영상 경로 (프로젝트 폴더 기준)        필수
  gt          프레임별 정답 마스크 폴더 (있으면 F1 계산)  선택
  gt_objects  정답 물체 중심 CSV (있으면 추적 성능 계산)  선택
  warmup      평가에서 뺄 앞부분 프레임 수 (기본 30)      선택
  config      Config 값 바꾸기 예: {"stamp_every": 6}    선택
  eval        추적 채점 기준 (원본 해상도 px) 예: {"hit_px": 10, "min_area": 40}  선택
              기본 hit_px 40, min_area 800 (합성 영상 1280px 기준)
  baseline    비교 기준(개선 전) Config 예: {"ref_width": 0}  선택 — 주면 분석이 개선 전/후 사례를 함께 만듦
"""
import argparse
import dataclasses
import datetime
import json
import os
import re
import shutil
import subprocess
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from motiontrace.pipeline import Config          # noqa: E402
from motiontrace.run import run_video, _ffmpeg_path  # noqa: E402
from motiontrace.metrics import EVAL_DEFAULTS     # noqa: E402
from analyze import analyze                       # noqa: E402  (tools/analyze.py)

DEFAULT_EXAMPLES = os.path.join(ROOT, "examples.json")
DEFAULT_RESULTS = os.path.join(ROOT, "outputs", "site")   # 웹은 이제 브라우저에서 직접 처리 → 보고서용 결과·분석만 여기에
DEFAULT_ARCHIVE = os.path.join(ROOT, "docs", "experiments")
MAX_WIDTH = 960        # 웹 영상 가로 최대 (무료 요금제 전송량 고려)
MAX_SECONDS = 20       # 예시당 최대 길이(초)
THUMB_WIDTH = 320      # 예시 선택 버튼 썸네일 가로
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
REQUIRED = ("name", "title", "description", "video")


def _abs(path):
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


def load_examples(path):
    """examples.json 을 읽고 항목을 검사한다 (잘못되면 ValueError)"""
    with open(path, encoding="utf-8") as f:
        examples = json.load(f)["examples"]
    cfg_fields = {f.name for f in dataclasses.fields(Config)}
    seen = set()
    for ex in examples:
        missing = [k for k in REQUIRED if not ex.get(k)]
        if missing:
            raise ValueError(f"예시 {ex.get('name', '?')}: 필수 항목 없음 {missing}")
        if not NAME_RE.match(ex["name"]):
            raise ValueError(f"예시 이름은 영문 소문자·숫자·-·_ 만: {ex['name']!r}")
        if ex["name"] in seen:
            raise ValueError(f"예시 이름 중복: {ex['name']}")
        seen.add(ex["name"])
        bad = set(ex.get("config", {})) - cfg_fields
        if bad:
            raise ValueError(f"예시 {ex['name']}: Config에 없는 값 {sorted(bad)}")
        bad = set(ex.get("baseline", {})) - cfg_fields
        if bad:
            raise ValueError(f"예시 {ex['name']}: baseline에 Config에 없는 값 {sorted(bad)}")
        bad = set(ex.get("eval", {})) - set(EVAL_DEFAULTS)
        if bad:
            raise ValueError(f"예시 {ex['name']}: eval에 없는 값 {sorted(bad)} (가능: {sorted(EVAL_DEFAULTS)})")
        for key in ("video", "gt", "gt_objects"):
            if ex.get(key) and not os.path.exists(_abs(ex[key])):
                raise ValueError(f"예시 {ex['name']}: 파일/폴더 없음 {key}={ex[key]}")
    return examples


def video_info(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"영상을 열 수 없음: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    cap.release()
    return fps, frames


def trim_video(src, dst, seconds):
    """앞에서부터 seconds초만 잘라 저장 (프레임 번호가 그대로라 정답 마스크와 맞음)"""
    ffmpeg = _ffmpeg_path()
    if not ffmpeg:
        raise RuntimeError("영상을 자르려면 ffmpeg가 필요합니다 (pip install imageio-ffmpeg)")
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", src, "-t", str(seconds), "-an",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", dst],
                   check=True)


def make_source(src, dst, width, height):
    """웹 비교용 원본 영상: 처리 결과와 같은 크기의 H.264 (소리 제거)"""
    ffmpeg = _ffmpeg_path()
    if not ffmpeg:
        raise RuntimeError("원본 영상을 변환하려면 ffmpeg가 필요합니다 (pip install imageio-ffmpeg)")
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", src, "-an", "-vf", f"scale={width}:{height}",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", dst], check=True)


def archive_metrics(metrics_path, name, archive_dir):
    """지표를 docs/experiments/YYYYMMDD-site-<name>.json 으로 복사 (이미 있으면 -2, -3 …)"""
    os.makedirs(archive_dir, exist_ok=True)
    base = f"{datetime.date.today():%Y%m%d}-site-{name}"
    dst, n = os.path.join(archive_dir, base + ".json"), 2
    while os.path.exists(dst):
        dst, n = os.path.join(archive_dir, f"{base}-{n}.json"), n + 1
    shutil.copyfile(metrics_path, dst)
    return dst


def build_example(ex, results_dir, max_seconds=MAX_SECONDS, archive_dir=DEFAULT_ARCHIVE, quiet=False):
    """예시 1개 처리. 임시 폴더에 만든 뒤 성공하면 outputs/site/<name>/ 을 교체한다."""
    name = ex["name"]
    final_dir = os.path.join(results_dir, name)
    tmp_dir = os.path.join(results_dir, f".{name}.tmp")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir)
    try:
        video = _abs(ex["video"])
        fps, frames = video_info(video)
        if frames / fps > max_seconds + 1e-6:
            if not quiet:
                print(f"  {frames / fps:.1f}초 → 앞 {max_seconds}초만 사용")
            trimmed = os.path.join(tmp_dir, "_source.mp4")
            trim_video(video, trimmed, max_seconds)
            video = trimmed

        cfg = Config(**ex.get("config", {}))
        progress = None if quiet else (lambda p: print(f"\r  처리 중 {p * 100:5.1f}%", end="", flush=True))
        run_video(video, tmp_dir, cfg=cfg,
                  gt_dir=_abs(ex["gt"]) if ex.get("gt") else None,
                  gt_objects=_abs(ex["gt_objects"]) if ex.get("gt_objects") else None,
                  warmup=ex.get("warmup", 30), max_width=MAX_WIDTH, progress=progress,
                  eval_opts=ex.get("eval"))
        if not quiet:
            print()
        # input.mp4 에는 추적 상자가 그려져 있으므로, 비교용 원본(상자 없음)을 같은 크기로 따로 저장
        with open(os.path.join(tmp_dir, "metrics.json"), encoding="utf-8") as f:
            w, h = json.load(f)["size"]
        make_source(video, os.path.join(tmp_dir, "source.mp4"), w, h)

        # 정답이 있으면 성능 검증·실패 사례 분석 (웹 "성능 검증"·"실패 사례" 화면용)
        # 잘라 낸 임시 영상(_source.mp4)을 지우기 전에 실행해야 함
        if ex.get("gt") and ex.get("gt_objects"):
            if not quiet:
                print("  성능 검증·실패 사례 분석 중…")
            analyze(video, _abs(ex["gt"]), _abs(ex["gt_objects"]), os.path.join(tmp_dir, "analysis"),
                    cfg, warmup=ex.get("warmup", 30), max_width=MAX_WIDTH, eval_opts=ex.get("eval"),
                    baseline_cfg=Config(**ex["baseline"]) if "baseline" in ex else None)
        if os.path.exists(os.path.join(tmp_dir, "_source.mp4")):
            os.remove(os.path.join(tmp_dir, "_source.mp4"))

        # 잔상 이미지를 줄여 썸네일로 사용
        after = cv2.imread(os.path.join(tmp_dir, "afterimage.png"))
        h, w = after.shape[:2]
        thumb = cv2.resize(after, (THUMB_WIDTH, round(h * THUMB_WIDTH / w)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(tmp_dir, "thumb.jpg"), thumb, [cv2.IMWRITE_JPEG_QUALITY, 85])
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    shutil.rmtree(final_dir, ignore_errors=True)
    os.replace(tmp_dir, final_dir)
    if archive_dir:
        saved = archive_metrics(os.path.join(final_dir, "metrics.json"), name, archive_dir)
        if not quiet:
            print(f"  지표 사본: {os.path.relpath(saved, ROOT)}")
        analysis_json = os.path.join(final_dir, "analysis", "analysis.json")
        if os.path.exists(analysis_json):
            saved = archive_metrics(analysis_json, f"{name}-analysis", archive_dir)
            if not quiet:
                print(f"  분석 사본: {os.path.relpath(saved, ROOT)}")
    with open(os.path.join(final_dir, "metrics.json"), encoding="utf-8") as f:
        return json.load(f)


def write_index(examples, results_dir):
    """결과 폴더가 있는 예시만 모아 outputs/site/index.json 작성 (examples.json 순서 유지)"""
    items = []
    for ex in examples:
        metrics_path = os.path.join(results_dir, ex["name"], "metrics.json")
        if not os.path.exists(metrics_path):
            continue
        with open(metrics_path, encoding="utf-8") as f:
            m = json.load(f)
        # 화면 색 = (처리 해상도 속도 / vmax), tracks.csv 속도 = 원본 해상도 기준 → 웹에서 맞추려면 둘 다 필요
        cap = cv2.VideoCapture(_abs(ex["video"]))
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or m["size"][0]
        cap.release()
        items.append({
            "name": ex["name"],
            "title": ex["title"],
            "description": ex["description"],
            "folder": ex["name"],
            "thumbnail": f"{ex['name']}/thumb.jpg",
            "afterimage": f"{ex['name']}/afterimage.png",
            "frames": m["frames"],
            "fps": m["fps"],
            "duration_s": round(m["frames"] / m["fps"], 2),
            "size": m["size"],
            "scale": round(m["size"][0] / src_w, 6),
            "vmax": Config(**ex.get("config", {})).vmax,
            "has_segmentation": "segmentation" in m,
            "has_tracking": "tracking" in m,
            "has_analysis": os.path.exists(os.path.join(results_dir, ex["name"], "analysis", "analysis.json")),
        })
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "index.json"), "w", encoding="utf-8") as f:
        json.dump({"examples": items}, f, ensure_ascii=False, indent=2)
    return items


def print_summary(name, m):
    print(f"  {m['frames']}프레임, {m['size'][0]}×{m['size'][1]}, 처리 {m['processing_fps']:.1f} fps")
    if "segmentation" in m:
        print("  방법               F1     IoU")
        for method, s in m["segmentation"].items():
            print(f"  {method:<16} {s['f1']:.3f}  {s['iou']:.3f}")
    if "tracking" in m:
        objs = ", ".join(f"{k} {v['success_rate'] * 100:.0f}%" for k, v in m["tracking"]["objects"].items())
        print(f"  추적 성공률: {objs} / ID 스위치 {m['tracking']['id_switches']}회")


def main():
    ap = argparse.ArgumentParser(description="예시 영상을 처리해 outputs/site/ 에 결과·분석 생성 (보고서용)")
    ap.add_argument("--examples", default=DEFAULT_EXAMPLES, help="예시 목록 JSON")
    ap.add_argument("--results", default=DEFAULT_RESULTS, help="결과 폴더 (기본 outputs/site)")
    ap.add_argument("--only", nargs="+", metavar="NAME", help="이 예시들만 다시 처리")
    ap.add_argument("--index-only", action="store_true", help="처리 없이 index.json만 갱신")
    ap.add_argument("--max-seconds", type=float, default=MAX_SECONDS, help="예시당 최대 길이(초)")
    ap.add_argument("--no-archive", action="store_true", help="docs/experiments 에 지표 사본을 남기지 않음")
    args = ap.parse_args()

    examples = load_examples(args.examples)
    if args.only:
        unknown = set(args.only) - {ex["name"] for ex in examples}
        if unknown:
            ap.error(f"examples.json에 없는 예시: {sorted(unknown)}")

    if not args.index_only:
        targets = [ex for ex in examples if not args.only or ex["name"] in args.only]
        for ex in targets:
            print(f"[{ex['name']}] {ex['title']} ← {ex['video']}")
            m = build_example(ex, args.results, args.max_seconds,
                              archive_dir=None if args.no_archive else DEFAULT_ARCHIVE)
            print_summary(ex["name"], m)

    items = write_index(examples, args.results)
    print(f"index.json: 예시 {len(items)}개 → {os.path.relpath(os.path.join(args.results, 'index.json'), ROOT)}")
    print("주의: 공개 사이트입니다. 다른 사람 얼굴이 알아보이는 영상은 올리지 마세요.")


if __name__ == "__main__":
    main()
