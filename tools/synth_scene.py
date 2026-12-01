"""
복잡한 배경 + 여러 물체가 움직이는 합성 영상 생성기 (정답 마스크 포함)

배경 난이도 요소: 건물·창문 질감, 흔들리는 나무(동적 배경), 전체 밝기 깜빡임, 카메라 노이즈
움직이는 물체: 걷는 사람(팔다리 흔들림), 튀는 공, 반대 방향으로 달리는 자동차 — 각자 그림자 있음
출력: scene.mp4, gt/0000.png ... (픽셀값 0=배경, 1=사람, 2=자동차, 3=공), gt_objects.csv
"""
import csv
import os
import numpy as np
import cv2

W, H, FPS, N = 1280, 720, 30, 180
rng = np.random.default_rng(3)


def build_background():
    bg = np.zeros((H, W, 3), np.float32)
    # 하늘
    for y in range(330):
        bg[y] = (200 - y * 0.15, 170 - y * 0.1, 140 - y * 0.05)
    # 건물들
    x = 0
    while x < W:
        w = int(rng.integers(90, 200))
        top = int(rng.integers(60, 220))
        col = rng.integers(70, 150, 3).astype(np.float32)
        bg[top:330, x:x + w] = col
        for wy in range(top + 15, 320, 28):
            for wx in range(x + 10, x + w - 20, 26):
                lit = rng.random() < 0.4
                bg[wy:wy + 14, wx:wx + 14] = (90, 200, 230) if lit else col * 0.55
        x += w + int(rng.integers(0, 15))
    # 인도 + 도로
    bg[330:H] = (120, 125, 128)
    bg[600:H] = (70, 72, 74)
    for sx in range(0, W, 120):
        bg[658:664, sx:sx + 60] = (200, 210, 215)
    bg += rng.normal(0, 6, (H, W, 3)).astype(np.float32)   # 질감
    return bg


# 나무 잎: (중심, 반지름, 색, 흔들림 위상)
LEAVES = [((int(1060 + rng.normal(0, 55)), int(220 + rng.normal(0, 50))), int(rng.integers(14, 28)),
           tuple(int(c) for c in (40 + rng.integers(0, 40), 120 + rng.integers(0, 60), 40 + rng.integers(0, 30))),
           rng.random() * 6.28) for _ in range(70)]


def draw_tree(img, t):
    cv2.rectangle(img, (1050, 250), (1072, 470), (40, 60, 80), -1)
    for (cx, cy), r, col, ph in LEAVES:
        dx = 6 * np.sin(2 * np.pi * 1.3 * t + ph)
        dy = 2 * np.cos(2 * np.pi * 1.1 * t + ph)
        cv2.circle(img, (int(cx + dx), int(cy + dy)), r, col, -1, cv2.LINE_AA)


def shadow(img, center, axes, strength):
    m = np.zeros((H, W), np.float32)
    cv2.ellipse(m, center, axes, 0, 0, 360, 1.0, -1, cv2.LINE_AA)
    m = cv2.GaussianBlur(m, (15, 15), 0) * strength
    img *= (1 - m)[..., None]


def person(t):
    """걷는 사람: 반환 (중심 x, 그리기 함수)"""
    x = 120 + 110 * t
    sw = np.radians(32) * np.sin(2 * np.pi * 1.6 * t)
    hip, sh = (x, 470), (x, 408)

    def draw(img, val=None):
        c = lambda bgr: val if val is not None else bgr
        for a, col in ((sw, (70, 45, 35)), (-sw, (90, 55, 40))):       # 다리
            foot = (x + 92 * np.sin(a), 470 + 92 * np.cos(a))
            cv2.line(img, (int(hip[0]), hip[1]), (int(foot[0]), int(foot[1])), c(col), 16, cv2.LINE_AA)
        cv2.ellipse(img, (int(x), 440), (22, 42), 0, 0, 360, c((170, 90, 40)), -1, cv2.LINE_AA)  # 몸통
        for a, col in ((-sw, (160, 85, 40)), (sw, (150, 80, 35))):      # 팔
            hand = (x + 72 * np.sin(a), 408 + 72 * np.cos(a))
            cv2.line(img, (int(sh[0]), sh[1]), (int(hand[0]), int(hand[1])), c(col), 12, cv2.LINE_AA)
        cv2.circle(img, (int(x), 382), 17, c((120, 150, 200)), -1, cv2.LINE_AA)  # 머리
    return x, 470, draw, ((int(x + 25), 563), (40, 8))


def car(t):
    x = 1420 - 330 * t
    y = 650

    def draw(img, val=None):
        c = lambda bgr: val if val is not None else bgr
        body = np.array([[x - 120, y - 15], [x - 115, y - 55], [x - 60, y - 60], [x - 30, y - 95], [x + 55, y - 95],
                         [x + 85, y - 58], [x + 120, y - 52], [x + 122, y - 15]], np.int32)
        cv2.fillPoly(img, [body], c((40, 40, 190)), cv2.LINE_AA)
        if val is None:
            win = np.array([[x - 22, y - 62], [x - 2, y - 88], [x + 48, y - 88], [x + 70, y - 60]], np.int32)
            cv2.fillPoly(img, [win], (90, 70, 60), cv2.LINE_AA)
        for wx in (x - 70, x + 72):
            cv2.circle(img, (int(wx), y - 12), 22, c((25, 25, 25)), -1, cv2.LINE_AA)
            if val is None:
                cv2.circle(img, (int(wx), y - 12), 9, (150, 150, 150), -1, cv2.LINE_AA)
    return x, y - 50, draw, ((int(x + 15), y + 10), (125, 10))


def ball(t):
    x = 320 + 150 * t
    hgt = 210 * abs(np.sin(np.pi * t / 0.9))
    y = 580 - hgt

    def draw(img, val=None):
        cv2.circle(img, (int(x), int(y)), 20, val if val is not None else (40, 210, 245), -1, cv2.LINE_AA)
    s = 1 - hgt / 300
    return x, y, draw, ((int(x + 12), 600), (int(24 * s) + 4, 5))


def main():
    os.makedirs("gt", exist_ok=True)
    bg0 = build_background()
    out = cv2.VideoWriter("scene.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    with open("gt_objects.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "id", "name", "cx", "cy", "area"])
        for i in range(N):
            t = i / FPS
            img = bg0.copy()
            draw_tree(img, t)
            objs = [("person", 1, person(t)), ("car", 2, car(t)), ("ball", 3, ball(t))]
            for _, _, (_, _, _, sh) in objs:
                shadow(img, sh[0], sh[1], 0.45)                 # 그림자 (정답 마스크에는 포함 안 됨)
            gt = np.zeros((H, W), np.uint8)
            # 그리는 순서: 사람 → 공 → 자동차 (자동차가 맨 앞)
            for name, oid, (_, _, draw, _) in [objs[0], objs[2], objs[1]]:
                draw(img)
                m = np.zeros((H, W), np.uint8)
                draw(m, 255)
                gt[m > 127] = oid                               # 안티앨리어싱 경계값이 다른 ID로 섞이지 않게
            img *= 1 + 0.04 * np.sin(2 * np.pi * 0.6 * t)       # 조명 깜빡임
            img += rng.normal(0, 3.5, img.shape)
            out.write(np.clip(img, 0, 255).astype(np.uint8))
            cv2.imwrite(f"gt/{i:04d}.png", gt)
            for name, oid, _ in objs:
                ys, xs = np.nonzero(gt == oid)
                if len(xs):
                    wr.writerow([i, oid, name, f"{xs.mean():.2f}", f"{ys.mean():.2f}", len(xs)])
    out.release()
    print("scene.mp4 + gt/ 생성:", N, "frames")


if __name__ == "__main__":
    main()
