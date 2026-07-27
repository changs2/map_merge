"""
05_noise_robustness_test.py

robot2_map 에 여러 종류의 "실제 SLAM 맵에서 흔한" 노이즈를 강도별(약/중/강)로 주입한 뒤,
robot1_map(깨끗한 원본) 과 정합해서 정확도가 어떻게 변하는지 측정한다.

로봇1 맵은 그대로 두고, 로봇2 맵에만 노이즈를 준다 — "같은 공간이지만 각자 다른 시점에,
다른 조건에서 매핑해서 완전히 똑같지 않은 두 맵"을 시뮬레이션하는 것.
"""

import json
import csv
import numpy as np
import cv2

from map_utils import RobotMap
from map_noise import apply_noise, NOISE_PRESETS, noise_seed
from registration_core import register_maps, wall_iou_common_area

RNG_SEED = 2026


def main():
    map1 = RobotMap.load("robot1_map.yaml")
    map2_clean = RobotMap.load("robot2_map.yaml")

    with open("ground_truth_transform.json") as f:
        gt = json.load(f)
    theta_true, tx_true, ty_true = gt["theta_deg"], gt["tx"], gt["ty"]

    # --- 베이스라인 (노이즈 없음) ---
    rows = []
    baseline = register_maps(map1, map2_clean)
    iou_base, _, _ = wall_iou_common_area(map1, map2_clean, baseline["F_estimated"])
    rows.append({
        "noise_type": "baseline", "level": "-",
        "ok": baseline["ok"], "diverged": False, "method": baseline.get("method", "ORB"),
        "n_good": baseline["n_good"], "n_inliers": baseline["n_inliers"],
        "inlier_ratio": baseline["inlier_ratio"], "residual_scale": baseline["residual_scale"],
        "correlation_score": baseline.get("correlation_score"),
        "rot_err_deg": float(abs(baseline["theta_deg"] - theta_true)),
        "trans_err_cm": float(np.hypot(baseline["tx"] - tx_true, baseline["ty"] - ty_true) * 100),
        "wall_iou": float(iou_base) if iou_base is not None else None,
    })
    print(f"[baseline] rot_err={rows[0]['rot_err_deg']:.3f}deg  trans_err={rows[0]['trans_err_cm']:.2f}cm  "
          f"inliers={baseline['n_inliers']}/{baseline['n_good']}  IoU={iou_base:.3f}")

    example_images = {}  # 시각화용으로 대표 이미지 몇 개 저장

    for noise_type, levels in NOISE_PRESETS.items():
        for level in levels:
            rng = np.random.default_rng(noise_seed(RNG_SEED, noise_type, level))
            noisy_img = apply_noise(map2_clean.image, noise_type, level, rng)

            map2_noisy = RobotMap(
                image=noisy_img, resolution=map2_clean.resolution,
                origin=map2_clean.origin, name=f"robot2_{noise_type}_{level}",
            )

            res = register_maps(map1, map2_noisy)
            if not res["ok"]:
                rows.append({
                    "noise_type": noise_type, "level": level, "ok": False, "diverged": False,
                    "method": "-", "n_good": res.get("n_good", 0), "n_inliers": 0, "inlier_ratio": 0.0,
                    "residual_scale": None, "correlation_score": None,
                    "rot_err_deg": None, "trans_err_cm": None, "wall_iou": None,
                })
                print(f"[{noise_type}/{level}] 정합 실패 ({res['reason']})")
                continue

            method = res.get("method", "ORB")
            rot_err = float(abs(res["theta_deg"] - theta_true))
            trans_err = float(np.hypot(res["tx"] - tx_true, res["ty"] - ty_true) * 100)
            residual_scale = res.get("residual_scale")
            # ORB 경로는 해상도 정규화 후 RANSAC이 찾은 잔여 스케일이 1.0 근처여야 정상이다.
            # 매칭이 너무 적거나 나쁘면 이 스케일 자체가 엉뚱해지고(예: 수백 배), 그 오차가
            # world 좌표 환산 과정에서 그대로 곱해져 이동 오차가 수십~수백 미터로 폭발한다.
            # -> "발산"은 (1) 스케일이 1.0에서 크게 벗어나거나 (2) 그 결과 오차가 비정상적으로
            # 큰 경우로 판정한다 (둘 중 (1)이 근본 원인, (2)는 그 증상).
            # correlation 폴백 경로는 스케일을 이미 알려진 resolution 비율로 고정해서 쓰기 때문에
            # ORB 같은 "잔여 스케일 발산" 개념 자체가 없다 -> 이동/회전 오차 크기만으로 판단한다.
            if residual_scale is not None:
                diverged = bool(abs(residual_scale - 1.0) > 0.3 or trans_err > 1000 or rot_err > 45)
            else:
                diverged = bool(trans_err > 1000 or rot_err > 45)
            iou = None
            if not diverged:
                iou, _, _ = wall_iou_common_area(map1, map2_noisy, res["F_estimated"])

            rows.append({
                "noise_type": noise_type, "level": level, "ok": True, "diverged": diverged,
                "method": method, "n_good": res.get("n_good"), "n_inliers": res.get("n_inliers"),
                "inlier_ratio": res.get("inlier_ratio"), "residual_scale": residual_scale,
                "correlation_score": res.get("correlation_score"),
                "rot_err_deg": rot_err, "trans_err_cm": trans_err, "wall_iou": iou,
            })
            iou_str = f"{iou:.3f}" if iou is not None else "N/A"
            scale_str = f"{residual_scale:.2f}" if residual_scale is not None else "N/A"
            tag = f" [발산! scale={scale_str}]" if diverged else ""
            method_tag = f" method={method}" if method != "ORB" else ""
            print(f"[{noise_type}/{level}] rot_err={rot_err:.3f}deg  trans_err={trans_err:.2f}cm  "
                  f"inliers={res.get('n_inliers')}/{res.get('n_good')}  IoU={iou_str}{tag}{method_tag}")

            if level == "강":
                cv2.imwrite(f"noisy_example_{noise_type}.png", noisy_img)
                example_images[noise_type] = f"noisy_example_{noise_type}.png"

    # --- CSV로 저장 ---
    with open("noise_robustness_results.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "noise_type", "level", "ok", "diverged", "method", "n_good", "n_inliers", "inlier_ratio",
            "residual_scale", "correlation_score", "rot_err_deg", "trans_err_cm", "wall_iou",
        ])
        writer.writeheader()
        writer.writerows(rows)

    with open("noise_robustness_results.json", "w") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

    print("\n저장: noise_robustness_results.csv, noise_robustness_results.json")
    print(f"대표 노이즈 예시 이미지 {len(example_images)}개 저장됨: {list(example_images.values())}")

    return rows


if __name__ == "__main__":
    main()
