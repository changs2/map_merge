"""
08_generate_multi_robot_maps.py

로봇1(기준/허브)은 그대로 두고, 같은 ground_truth_map.png에서 서로 다른 crop/회전/resolution/origin을
가진 로봇3, 로봇4, 로봇5 맵을 추가로 생성한다. 5대 로봇이 "허브(로봇1) 하나를 기준으로 각자 다른
구역을 탐색"하는 상황을 흉내낸다 — 로봇3~5끼리는 서로 안 겹쳐도 되고, 각자 로봇1과만 겹치면 된다.

02_generate_robot_maps.py 의 generate_robot_map() 함수를 그대로 재사용한다.
"""

import json
import importlib.util
import sys

import cv2
import numpy as np

from map_utils import pixel_to_world_matrix, decompose_se2

# 02번 스크립트를 모듈로 불러와서 generate_robot_map() 재사용 (파일명이 숫자로 시작해 일반 import 불가)
spec = importlib.util.spec_from_file_location("gen02", "02_generate_robot_maps.py")
gen02 = importlib.util.module_from_spec(spec)
sys.modules["gen02"] = gen02
spec.loader.exec_module(gen02)

GT_RESOLUTION = gen02.GT_RESOLUTION


def main():
    gt_img = cv2.imread("ground_truth_map.png", cv2.IMREAD_GRAYSCALE)

    # 로봇1(기준/허브)을 다시 만들지는 않고, 이미 있는 robot1_map.yaml/.pgm 을 그대로 기준으로 삼는다.
    # (02번 스크립트에서 만든 것과 동일한 파라미터로 재생성해서 M1_forward를 다시 구해야 참값 계산 가능)
    robot1_map, M1_forward = gen02.generate_robot_map(
        gt_img, GT_RESOLUTION,
        crop_center=(430, 400), crop_half_size=340,
        theta_deg=12.0, resolution=0.05, out_size=(360, 300),
        origin_xy=(-3.7, -2.9), name="robot1_map",
    )

    # --- 로봇3~5: 로봇1과는 겹치되(로봇1이 건물 대부분을 커버하므로 대체로 겹침),
    #              서로 다른 구역/회전/해상도/origin ---
    robot_defs = {
        "robot3": dict(crop_center=(250, 550), crop_half_size=300, theta_deg=45.0,
                       resolution=0.04, out_size=(420, 360), origin_xy=(2.0, 3.0)),
        "robot4": dict(crop_center=(750, 250), crop_half_size=280, theta_deg=-10.0,
                       resolution=0.06, out_size=(260, 220), origin_xy=(-5.0, 4.0)),
        "robot5": dict(crop_center=(500, 600), crop_half_size=320, theta_deg=70.0,
                       resolution=0.025, out_size=(680, 580), origin_xy=(0.5, -3.0)),
    }

    M_gt_world = pixel_to_world_matrix(GT_RESOLUTION, (0.0, 0.0), gt_img.shape[0])
    M1_world = robot1_map.pixel_to_world_mat()

    gt_transforms = {}

    for name, params in robot_defs.items():
        robot_map, M_forward = gen02.generate_robot_map(
            gt_img, GT_RESOLUTION, name=f"{name}_map", **params,
        )
        pgm, yml = robot_map.save(".", f"{name}_map")
        print(f"{name} 맵 저장: {pgm}, {yml}")
        print(f"  size={robot_map.width}x{robot_map.height}px, resolution={robot_map.resolution} m/px, "
              f"origin={robot_map.origin}")

        # ground-truth 변환: robot1_world -> robotN_world (02번과 동일한 방식)
        M_N_world = robot_map.pixel_to_world_mat()
        F_true = M_N_world @ M_forward @ np.linalg.inv(M1_forward) @ np.linalg.inv(M1_world)
        theta_true, tx_true, ty_true = decompose_se2(F_true)
        gt_transforms[name] = {
            "F_true": F_true.tolist(), "theta_deg": theta_true, "tx": tx_true, "ty": ty_true,
        }
        print(f"  [참값] robot1 -> {name}: 회전={theta_true:.3f}deg, 이동=({tx_true:.4f}, {ty_true:.4f})m\n")

    with open("ground_truth_transforms_multi.json", "w") as f:
        json.dump(gt_transforms, f, indent=2)
    print("저장: ground_truth_transforms_multi.json (robot1 -> robot3/4/5 참값)")


if __name__ == "__main__":
    main()
