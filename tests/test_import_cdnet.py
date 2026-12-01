"""CDnet 정답 마스크 → 물체별 위치·속도 정답 (tools/import_cdnet.py)"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "tools"))
from import_cdnet import extract_objects   # noqa: E402
from motiontrace.metrics import GT_IGNORE, MaskScorer   # noqa: E402


def _scene(n=30, H=120, W=200):
    """차 두 대: A는 오른쪽으로 프레임당 3px, B는 아래로 프레임당 2px. 위쪽 띠는 채점 제외(255)"""
    masks = []
    for t in range(n):
        m = np.zeros((H, W), np.uint8)
        m[:5] = GT_IGNORE
        m[20:30, 20 + 3 * t:32 + 3 * t] = 1
        m[30 + 2 * t:40 + 2 * t, 150:162] = 1
        masks.append(m)
    return masks


def test_extract_objects_ids_and_speed():
    labels, rows = extract_objects(_scene(), fps=30, min_area=40, gate=20, min_frames=10)
    ids = {r["id"] for r in rows}
    assert ids == {1, 2}                                     # 두 대, 끝까지 같은 번호
    by = {i: [r for r in rows if r["id"] == i] for i in ids}
    speeds = {i: [r["speed"] for r in v if r["speed"] != ""] for i, v in by.items()}
    a = next(i for i in ids if by[i][0]["cy"] < 30)          # 위쪽에서 시작한 차 = A
    b = 3 - a
    assert np.allclose(speeds[a], 90, atol=0.5)              # 3px × 30fps
    assert np.allclose(speeds[b], 60, atol=0.5)              # 2px × 30fps
    # 물체 픽셀은 서로 다른 번호, 채점 제외 픽셀은 그대로 255
    assert set(np.unique(labels[5])) == {0, by[a][0]["label"], by[b][0]["label"], GT_IGNORE}


def test_scorer_ignores_255():
    gt = np.zeros((10, 10), np.uint8)
    gt[:5] = GT_IGNORE                                       # 위쪽 절반은 채점 제외
    gt[6:8, 6:8] = 1
    pred = np.zeros_like(gt)
    pred[:5] = 255                                           # 채점 제외 영역을 잘못 잡아도 감점 없음
    pred[6:8, 6:8] = 255
    s = MaskScorer(["final"])
    s.add({"final": pred}, gt)
    assert s.summary()["final"]["f1"] > 0.999
