"""build_site: 예시 검사, 길이 자르기, 결과 폴더·index.json 생성 확인 (2초만 처리해 빠르게)"""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import build_site  # noqa: E402

EX = {"name": "t", "title": "테스트", "description": "짧은 테스트", "video": "samples/scene.mp4",
      "gt": "samples/gt", "gt_objects": "samples/gt_objects.csv", "warmup": 30}


def _write(tmp_path, examples):
    p = tmp_path / "examples.json"
    p.write_text(json.dumps({"examples": examples}, ensure_ascii=False), encoding="utf-8")
    return str(p)


@pytest.mark.parametrize("bad, msg", [
    ({"name": "Bad Name"}, "영문 소문자"),
    ({"config": {"no_such": 1}}, "Config에 없는"),
    ({"video": "samples/none.mp4"}, "없음"),
    ({"title": ""}, "필수"),
])
def test_load_examples_rejects_bad_entries(tmp_path, bad, msg):
    with pytest.raises(ValueError, match=msg):
        build_site.load_examples(_write(tmp_path, [{**EX, **bad}]))


def test_build_trims_and_writes_index(tmp_path):
    examples = build_site.load_examples(_write(tmp_path, [EX, {**EX, "name": "not-built"}]))
    results = tmp_path / "results"
    m = build_site.build_example(examples[0], str(results), max_seconds=2,
                                 archive_dir=str(tmp_path / "exp"), quiet=True)
    assert m["frames"] == 60                       # 6초 영상 → 앞 2초(30fps)
    assert m["size"][0] <= build_site.MAX_WIDTH
    assert "segmentation" in m
    out = results / "t"
    for f in ["source.mp4", "input.mp4", "result.mp4", "diff.mp4", "bgsub.mp4", "flow.mp4",
              "afterimage.png", "thumb.jpg", "metrics.json"]:
        assert (out / f).exists(), f
    assert not (out / "_source.mp4").exists()
    import cv2
    src = cv2.VideoCapture(str(out / "source.mp4"))   # 원본도 처리 결과와 같은 크기·프레임 수
    assert [int(src.get(cv2.CAP_PROP_FRAME_WIDTH)), int(src.get(cv2.CAP_PROP_FRAME_HEIGHT))] == m["size"]
    assert int(src.get(cv2.CAP_PROP_FRAME_COUNT)) == m["frames"]
    src.release()
    assert not (results / ".t.tmp").exists()
    assert len(list((tmp_path / "exp").glob("*-site-t.json"))) == 1
    assert len(list((tmp_path / "exp").glob("*-site-t-analysis.json"))) == 1

    # 정답이 있는 예시는 분석 결과도 생김: 프레임별 F1이 프레임 수만큼, 앞 30프레임은 추적 평가 제외
    a = json.loads((out / "analysis" / "analysis.json").read_text(encoding="utf-8"))
    assert a["frames"] == 60
    assert all(len(v) == 60 for v in a["per_frame_f1"].values())
    assert all(s is None for s in a["track_states"]["person"][:30])
    for name, t in a["tracking_by_visibility"].items():
        misses = sum(t["misses"].values())
        states = [s for s in a["track_states"][name] if s]
        assert misses == sum(1 for s in states if s.endswith("miss"))   # 실패마다 원인이 하나씩
    # 속도 검증: 프레임마다 정답·광류·광류 벡터·칼만 값이 같은 길이로 기록됨
    for name, sp in a["speeds"].items():
        assert {len(v) for v in sp.values()} == {60}, name

    items = build_site.write_index(examples, str(results))
    assert [it["name"] for it in items] == ["t"]   # 처리 안 한 예시는 목록에서 빠짐
    saved = json.loads((results / "index.json").read_text(encoding="utf-8"))
    assert saved["examples"][0]["thumbnail"] == "t/thumb.jpg"
    assert saved["examples"][0]["duration_s"] == 2.0
    assert saved["examples"][0]["scale"] == 0.75   # 1280px → 960px
    assert saved["examples"][0]["vmax"] == 420.0
    assert saved["examples"][0]["has_analysis"] is True
