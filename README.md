# MotionTrace

영상 속 움직이는 물체를 **검은 배경 위 속도색 잔상**으로 바꾸는 OpenCV 프로젝트 (컴퓨터비전응용 개인 과제)

- 사용 기법: 프레임 차분 · 배경 차분(MOG2) · 광류(Farneback) · 칼만 필터 + CamShift 추적
- 성능 검증: 정답 마스크 대비 정밀도·재현율·F1·IoU, 추적 성공률, 속도 오차

## 빠른 시작
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                          # ffmpeg도 함께 설치됨 (imageio-ffmpeg)
python -m motiontrace.run samples/scene.mp4 -o outputs/demo --gt samples/gt --gt-objects samples/gt_objects.csv
```
`outputs/demo/`에 패널 영상 5개(input, result, diff, bgsub, flow), `afterimage.png`, `metrics.json`이 생깁니다.

## 웹 버전 (Firebase Hosting)
https://motiontrace-495ec.web.app — 영상을 고르고 ▶를 누르면 **브라우저 안에서 OpenCV.js로** ①~⑤(프레임 차분, 배경 차분, 광류 속도, 추적, 속도색 잔상)를 처리합니다. 영상은 서버로 올라가지 않습니다.
처리 코드는 `motiontrace/pipeline.py`(Python)를 옮긴 `web/motiontrace.js`이며, `tools/verify_web.py`로 두 버전의 결과(F1)가 같은지 확인합니다.
로컬 미리보기: `python -m http.server 8000 --directory web`

## 출처
- OpenCV (Apache 2.0), OpenCV.js 4.10.0 (Apache 2.0), NumPy (BSD-3), imageio-ffmpeg (BSD-2), pytest (MIT)
- 샘플 영상 `samples/scene.mp4`: `tools/synth_scene.py`로 직접 생성한 합성 영상
- 실제 도로 영상 실험: CDnet 2014 baseline/highway (changedetection.net — Y. Wang 외, CVPR Workshops 2014). 데이터는 저장소에 포함하지 않음 (`tools/import_cdnet.py`로 변환)
