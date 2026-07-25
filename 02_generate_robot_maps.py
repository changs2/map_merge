"""
02_generate_robot_maps.py

ground_truth_map.png 를 소스로 삼아 "서로 다른 두 로봇이 각자 SLAM으로 만든 맵"을 시뮬레이션한다.

각 로봇 맵은 ground truth에서:
  1) 서로 다른(그러나 겹치는) 영역을 크롭 (탐색한 구역이 다름)
  2) 서로 다른 각도로 회전 (SLAM 시작 방향이 다름 -> 맵 프레임 자체가 다른 방향)
  3) 서로 다른 resolution 으로 리샘플링 (센서/설정 차이)
  4) 임의의 origin 좌표 부여 (맵 프레임 원점은 로봇마다 별개)
  5) 크롭 밖 영역은 "unknown"(회색, 205)으로 채움 (미탐색 영역)

그리고 이렇게 생성에 사용한 실제 변환 파라미터로부터
"로봇1 맵 프레임 -> 로봇2 맵 프레임" 의 참값(ground-truth) SE(2) 변환(F_true)을
직접 계산하여 저장해둔다. 이후 03번 스크립트에서 이미지 정합으로 추정한 값과 비교하는 데 사용한다.
"""

import json
import cv2
import numpy as np

from map_utils import (
    RobotMap, FREE, UNKNOWN,
    mat_translate, mat_rotate, mat_scale, mat_to_2x3, decompose_se2,
)

np.random.seed(11)

GT_RESOLUTION = 0.02  # 01번 스크립트와 동일해야 함


def make_forward_matrix(crop_center, theta_deg, scale, out_center):
    """
    GT 픽셀 좌표 -> 로봇 맵 픽셀 좌표로 가는 3x3 forward 변환.
    (crop_center 를 원점으로 옮기고, 회전, scale 적용 후 출력 캔버스 중심으로 이동)
    """
    cx, cy = crop_center
    ocx, ocy = out_center
    M = (mat_translate(ocx, ocy)
         @ mat_rotate(np.radians(theta_deg))
         @ mat_scale(scale)
         @ mat_translate(-cx, -cy))
    return M


def generate_robot_map(gt_img, gt_resolution, crop_center, crop_half_size,
                        theta_deg, resolution, out_size, origin_xy, name):
    """
    gt_img 에서 로봇 맵 하나를 생성.
    - crop_center, crop_half_size: GT 픽셀 좌표 기준으로 탐색한 영역(정사각형 절반 크기)
    - theta_deg: 이 로봇 맵 프레임이 GT(참 세계) 대비 회전된 각도
    - resolution: 이 로봇 맵의 해상도 (m/px)
    - out_size: 출력 이미지 크기 (W, H) px
    - origin_xy: 이 로봇 맵 프레임의 origin (x, y) — 임의로 지정 (yaw=0으로 저장)
    """
    scale = gt_resolution / resolution  # GT px -> 로봇맵 px 스케일 (해상도가 작을수록(더 정밀) 확대)
    out_w, out_h = out_size
    out_center = (out_w / 2.0, out_h / 2.0)

    M_forward = make_forward_matrix(crop_center, theta_deg, scale, out_center)  # GT_px -> robotK_px

    warped = cv2.warpAffine(
        gt_img, mat_to_2x3(M_forward), (out_w, out_h),
        flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=UNKNOWN,
    )

    # 크롭 범위 밖(로봇이 실제로 탐색하지 않은 먼 영역)은 이미 UNKNOWN으로 채워지지만,
    # crop_half_size 로 지정한 사각형 밖의 GT 내용까지 캔버스에 그려질 수 있으므로
    # 별도 마스크로 한 번 더 unknown 처리해서 "이 로봇은 이 구역만 탐색했다"를 명확히 한다.
    mask = np.zeros(gt_img.shape, dtype=np.uint8)
    cx, cy = crop_center
    hs = crop_half_size
    cv2.rectangle(mask, (int(cx - hs), int(cy - hs)), (int(cx + hs), int(cy + hs)), 255, -1)
    mask_warped = cv2.warpAffine(
        mask, mat_to_2x3(M_forward), (out_w, out_h),
        flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    warped[mask_warped == 0] = UNKNOWN

    robot_map = RobotMap(
        image=warped,
        resolution=resolution,
        origin=(origin_xy[0], origin_xy[1], 0.0),
        name=name,
    )
    return robot_map, M_forward


def main():
    gt_img = cv2.imread("ground_truth_map.png", cv2.IMREAD_GRAYSCALE)
    gt_h, gt_w = gt_img.shape

    # GT 프레임(참 세계 좌표)을 정의: GT 이미지 자체도 resolution=GT_RESOLUTION, origin=(0,0) 인
    # 하나의 '맵'이라고 보고 pixel_to_world 행렬을 만든다 (검증에만 사용, 실제 로봇은 이걸 모른다는 설정).
    from map_utils import pixel_to_world_matrix
    M_gt_world = pixel_to_world_matrix(GT_RESOLUTION, (0.0, 0.0), gt_h)  # GT_px -> GT_world

    # --- 로봇 1: 왼쪽~중앙 위주 탐색, 약간 회전, resolution 0.05, origin 임의 ---
    robot1_map, M1_forward = generate_robot_map(
        gt_img, GT_RESOLUTION,
        crop_center=(430, 400), crop_half_size=340,
        theta_deg=12.0,
        resolution=0.05,
        out_size=(360, 300),
        origin_xy=(-3.7, -2.9),
        name="robot1_map",
    )

    # --- 로봇 2: 중앙~오른쪽 위주 탐색 (로봇1과 겹치는 구간 존재), 다른 회전, 다른 resolution ---
    robot2_map, M2_forward = generate_robot_map(
        gt_img, GT_RESOLUTION,
        crop_center=(620, 380), crop_half_size=360,
        theta_deg=-27.0,
        resolution=0.033,
        out_size=(600, 500),
        origin_xy=(1.4, -5.8),
        name="robot2_map",
    )

    pgm1, yaml1 = robot1_map.save(".", "robot1_map")
    pgm2, yaml2 = robot2_map.save(".", "robot2_map")

    print(f"로봇1 맵 저장: {pgm1}, {yaml1}")
    print(f"  size={robot1_map.width}x{robot1_map.height}px, resolution={robot1_map.resolution} m/px, origin={robot1_map.origin}")
    print(f"로봇2 맵 저장: {pgm2}, {yaml2}")
    print(f"  size={robot2_map.width}x{robot2_map.height}px, resolution={robot2_map.resolution} m/px, origin={robot2_map.origin}")

    # --- Ground-truth SE(2) 변환 계산: robot1_world -> robot2_world ---
    # robot1_world = M1_world @ robot1_px
    # robot1_px = inv(M1_forward) @ GT_px   (M1_forward: GT_px -> robot1_px)
    # GT_px = inv(M_gt_world) @ GT_world
    # 이런 식으로 체인을 연결해 최종적으로 robot1_world -> robot2_world 를 얻는다.
    M1_world = robot1_map.pixel_to_world_mat()  # robot1_px -> robot1_world
    M2_world = robot2_map.pixel_to_world_mat()  # robot2_px -> robot2_world

    # robot1_world -> robot1_px -> GT_px -> robot2_px -> robot2_world
    F_true = M2_world @ M2_forward @ np.linalg.inv(M1_forward) @ np.linalg.inv(M1_world)

    theta_true, tx_true, ty_true = decompose_se2(F_true)
    print("\n[참값] 로봇1 맵 프레임 -> 로봇2 맵 프레임 변환 (F_true):")
    print(F_true)
    print(f"  회전 = {theta_true:.3f} deg, 이동 = ({tx_true:.4f}, {ty_true:.4f}) m")

    with open("ground_truth_transform.json", "w") as f:
        json.dump({
            "F_true": F_true.tolist(),
            "theta_deg": theta_true,
            "tx": tx_true,
            "ty": ty_true,
        }, f, indent=2)
    print("\n저장: ground_truth_transform.json (검증용 참값)")


if __name__ == "__main__":
    main()
