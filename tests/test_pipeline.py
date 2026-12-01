"""기본 동작 확인: 샘플 앞부분을 처리해 패널 5개와 지표가 나오는지, 최종 마스크가 프레임 차분보다 나은지"""
import os
import cv2
import numpy as np
from motiontrace.pipeline import MotionTrace
from motiontrace.metrics import MaskScorer

ROOT = os.path.dirname(os.path.dirname(__file__))


def test_sample_runs_and_bgsub_beats_frame_diff():
    cap = cv2.VideoCapture(os.path.join(ROOT, "samples", "scene.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = 640, 360
    mt = MotionTrace(W, H, fps)
    scorer = MaskScorer(["frame_diff", "final"])
    for i in range(90):
        ok, frame = cap.read()
        assert ok
        panels, masks, tracks = mt.process(cv2.resize(frame, (W, H)))
        assert set(panels) == {"input", "result", "diff", "bgsub", "flow"}
        if i >= 30:
            gt = cv2.imread(os.path.join(ROOT, "samples", "gt", f"{i:04d}.png"), 0)
            scorer.add(masks, cv2.resize(gt, (W, H), interpolation=cv2.INTER_NEAREST))
    s = scorer.summary()
    assert s["final"]["f1"] > 0.7      # 640px·앞 90프레임 기준 약 0.79
    assert s["final"]["f1"] > s["frame_diff"]["f1"]
    assert np.any(mt.afterimage() > 0)


def test_object_speed_cancels_swinging_parts():
    """물체별 벡터 평균: 몸 전체가 오른쪽으로 50px/s, 그중 절반은 +100, 절반은 -100 만큼 더 흔들림
    → 속력 평균(이전 방식)은 크게 나오지만, 벡터 평균은 흔들림이 지워져 50에 가깝고 물체 전체가 한 값"""
    H, W = 120, 160
    mask = np.zeros((H, W), np.uint8)
    mask[40:80, 40:120] = 255
    flow = np.zeros((H, W, 2), np.float32)
    flow[..., 0] = 50
    flow[40:60, 40:120, 0] += 100      # 앞으로 흔들리는 부분
    flow[60:80, 40:120, 0] -= 100      # 뒤로 흔들리는 부분
    obj = MotionTrace._speed_object(flow, mask)
    pix = MotionTrace._speed_pixel(flow, mask)
    inside = mask > 0
    assert np.allclose(obj[inside], 50, atol=1)            # 물체 전체가 같은 속도 = 몸 전체 이동
    assert pix[inside].mean() > 90                          # 이전 방식은 흔들림까지 더해 크게 잼
    assert obj[0, 0] == 0                                   # 배경은 0
