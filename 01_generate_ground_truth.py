"""
01_generate_ground_truth.py

실제 건물처럼 보이는 "참값(ground truth)" occupancy grid 도면을 생성한다.
이 도면은 실제로는 존재하지 않지만, 두 로봇이 각자 SLAM으로 만들어낸
'로봇1 맵', '로봇2 맵'을 시뮬레이션하기 위한 소스로 사용된다.

해상도 r0 = 0.02 m/px 로 비교적 선명하게 만든 뒤,
02번 스크립트에서 이걸 각기 다른 crop/회전/해상도로 리샘플링해서
"서로 다른 origin/resolution을 가진 두 로봇 맵"을 만든다.
"""

import cv2
import numpy as np
from map_utils import FREE, OCCUPIED

np.random.seed(7)

RESOLUTION0 = 0.02   # m/px  (ground truth 해상도)
W, H = 1000, 800     # px  -> 20m x 16m 건물

WALL = OCCUPIED
BG = FREE


def draw_wall(img, pt1, pt2, thickness=6):
    cv2.line(img, pt1, pt2, WALL, thickness, lineType=cv2.LINE_8)


def main():
    img = np.full((H, W), BG, dtype=np.uint8)

    # 건물 외곽
    draw_wall(img, (20, 20), (W - 20, 20))
    draw_wall(img, (W - 20, 20), (W - 20, H - 20))
    draw_wall(img, (W - 20, H - 20), (20, H - 20))
    draw_wall(img, (20, H - 20), (20, 20))

    # 내부 복도 (가운데 세로 복도) + 방 구획
    mid_x = W // 2

    # 세로 복도 벽 (문 간격을 남기며)
    def wall_with_doors(pt1, pt2, doors, thickness=6):
        # doors: list of (start_ratio, end_ratio) along the segment to skip (문)
        pt1 = np.array(pt1, dtype=float)
        pt2 = np.array(pt2, dtype=float)
        segs = []
        cuts = sorted(doors)
        prev = 0.0
        for a, b in cuts:
            segs.append((prev, a))
            prev = b
        segs.append((prev, 1.0))
        for a, b in segs:
            if b - a <= 0.001:
                continue
            p1 = pt1 + (pt2 - pt1) * a
            p2 = pt1 + (pt2 - pt1) * b
            draw_wall(img, tuple(p1.astype(int)), tuple(p2.astype(int)), thickness)

    # 왼쪽 방들을 나누는 가로 벽 3개 (문 하나씩)
    wall_with_doors((20, 220), (mid_x - 80, 220), doors=[(0.35, 0.5)])
    wall_with_doors((20, 420), (mid_x - 80, 420), doors=[(0.35, 0.5)])
    wall_with_doors((20, 600), (mid_x - 80, 600), doors=[(0.35, 0.5)])

    # 복도 좌우 세로 벽 (문 여러 개)
    wall_with_doors((mid_x - 80, 20), (mid_x - 80, H - 20),
                     doors=[(0.24, 0.30), (0.49, 0.55), (0.74, 0.80)])
    wall_with_doors((mid_x + 80, 20), (mid_x + 80, H - 20),
                     doors=[(0.24, 0.30), (0.49, 0.55), (0.74, 0.80)])

    # 오른쪽 큰 방을 나누는 가로 벽 2개 (문 하나씩)
    wall_with_doors((mid_x + 80, 300), (W - 20, 300), doors=[(0.6, 0.72)])
    wall_with_doors((mid_x + 80, 540), (W - 20, 540), doors=[(0.6, 0.72)])

    # --- 가구 / 집기 (특징점을 풍부하게 만들기 위한 사각형/원형 장애물) ---
    furniture_rects = [
        (60, 60, 150, 130), (60, 260, 170, 340), (60, 460, 160, 520),
        (60, 640, 200, 700), (mid_x + 140, 60, mid_x + 260, 140),
        (mid_x + 320, 60, mid_x + 420, 160), (mid_x + 140, 360, mid_x + 260, 460),
        (mid_x + 340, 380, mid_x + 460, 480), (mid_x + 140, 600, mid_x + 280, 700),
        (mid_x + 360, 600, mid_x + 480, 680),
    ]
    for (x1, y1, x2, y2) in furniture_rects:
        cv2.rectangle(img, (x1, y1), (x2, y2), OCCUPIED, -1)

    furniture_circles = [
        (mid_x - 40, 120, 22), (mid_x - 40, 500, 18),
        (mid_x + 300, 250, 20), (150, 550, 16),
    ]
    for (cx, cy, r) in furniture_circles:
        cv2.circle(img, (cx, cy), r, OCCUPIED, -1)

    cv2.imwrite("ground_truth_map.png", img)
    print(f"Ground truth map 생성 완료: {W}x{H}px, resolution={RESOLUTION0} m/px")
    print(f"실제 크기: {W*RESOLUTION0:.1f}m x {H*RESOLUTION0:.1f}m")
    print("저장: ground_truth_map.png")

    with open("ground_truth_meta.txt", "w") as f:
        f.write(f"resolution={RESOLUTION0}\nwidth={W}\nheight={H}\n")


if __name__ == "__main__":
    main()
