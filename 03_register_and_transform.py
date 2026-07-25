"""
03_register_and_transform.py

로봇1 맵과 로봇2 맵(서로 다른 resolution/origin/rotation)을 정합하여
"로봇1 맵 좌표계 -> 로봇2 맵 좌표계" SE(2) 변환(회전+이동)을 추정한다.

핵심 아이디어
------------
1. resolution은 이미 yaml에 알려진 값이므로, 먼저 두 이미지의 픽셀 밀도(px/m)를
   맞춰준다 (image2를 resize). 이러면 남은 미지수는 회전+이동뿐이라
   특징점 매칭이 훨씬 안정적이다.
2. ORB 특징점 매칭 + RANSAC 으로 두 (해상도 정규화된) 이미지 사이의
   픽셀 변환을 추정한다.
3. 각 맵의 origin/resolution 메타데이터를 이용해 픽셀 변환을 실제 world(미터) 좌표계
   변환으로 환산한다.
4. 02번 스크립트가 저장해둔 ground_truth_transform.json 과 비교해 정확도를 검증한다.
5. 실제 활용 예시: 로봇1이 받은 목표 좌표 (x1, y1)을 로봇2 프레임 좌표로 변환.
"""

import json
import cv2
import numpy as np

from map_utils import (
    RobotMap, UNKNOWN, mat_scale, decompose_se2, apply_mat,
)


def filter_keypoints_away_from_unknown(kps, des, image, margin=6):
    """UNKNOWN(미탐색, 205) 픽셀 근처에 있는 keypoint는 크롭 경계에서 생긴
    가짜 직선 특징일 가능성이 높으므로 제외한다."""
    h, w = image.shape
    good_kp, good_des = [], []
    for kp, d in zip(kps, des):
        x, y = int(round(kp.pt[0])), int(round(kp.pt[1]))
        x0, x1 = max(0, x - margin), min(w, x + margin + 1)
        y0, y1 = max(0, y - margin), min(h, y + margin + 1)
        patch = image[y0:y1, x0:x1]
        if np.any(patch == UNKNOWN):
            continue
        good_kp.append(kp)
        good_des.append(d)
    if not good_des:
        return good_kp, None
    return good_kp, np.array(good_des)


def main():
    map1 = RobotMap.load("robot1_map.yaml")
    map2 = RobotMap.load("robot2_map.yaml")

    print(f"로봇1 맵: {map1.width}x{map1.height}px, resolution={map1.resolution} m/px, origin={map1.origin}")
    print(f"로봇2 맵: {map2.width}x{map2.height}px, resolution={map2.resolution} m/px, origin={map2.origin}")

    # --- 1) 해상도 정규화: 로봇2 이미지를 로봇1 해상도에 맞춰 리사이즈 ---
    scale_factor = map2.resolution / map1.resolution  # img2 -> img2_resized 배율
    img2_resized = cv2.resize(
        map2.image, None, fx=scale_factor, fy=scale_factor,
        interpolation=cv2.INTER_LINEAR,
    )
    print(f"\n해상도 정규화 배율(scale_factor = res2/res1): {scale_factor:.4f}")
    print(f"robot2 이미지 리사이즈: {map2.width}x{map2.height} -> {img2_resized.shape[1]}x{img2_resized.shape[0]}")

    # --- 2) ORB 특징점 매칭 ---
    orb = cv2.ORB_create(nfeatures=4000, scaleFactor=1.2, nlevels=8, fastThreshold=5)
    kp1, des1 = orb.detectAndCompute(map1.image, None)
    kp2, des2 = orb.detectAndCompute(img2_resized, None)

    kp1, des1 = filter_keypoints_away_from_unknown(kp1, des1, map1.image)
    kp2, des2 = filter_keypoints_away_from_unknown(kp2, des2, img2_resized)

    print(f"\n특징점 수 (미탐색 경계 근처 제외 후) - robot1: {len(kp1)}, robot2(resized): {len(kp2)}")

    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    knn = bf.knnMatch(des2, des1, k=2)  # img2resized -> img1 방향
    good = [m for m, n in knn if m.distance < 0.8 * n.distance]
    good = sorted(good, key=lambda m: m.distance)
    print(f"ratio test 통과 매칭: {len(good)}")

    if len(good) < 4:
        raise RuntimeError("매칭이 너무 적어 변환을 추정할 수 없습니다. 두 맵의 탐색 영역이 겹치는지 확인하세요.")

    src_pts = np.float32([kp2[m.queryIdx].pt for m in good]).reshape(-1, 2)  # img2resized_px
    dst_pts = np.float32([kp1[m.trainIdx].pt for m in good]).reshape(-1, 2)  # img1_px

    # --- 3) RANSAC 으로 회전+이동(+미세 스케일) 추정 (img2resized_px -> img1_px) ---
    T_px, inlier_mask = cv2.estimateAffinePartial2D(
        src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=3.0, confidence=0.999,
    )
    if T_px is None:
        raise RuntimeError("변환 추정 실패 (RANSAC). 매칭 품질을 확인하세요.")
    T_px_3x3 = np.vstack([T_px, [0, 0, 1]])
    inlier_mask = inlier_mask.ravel().astype(bool)
    n_inliers = int(inlier_mask.sum())
    print(f"RANSAC 인라이어: {n_inliers}/{len(good)} ({n_inliers/len(good)*100:.1f}%)")

    est_scale = np.sqrt(T_px_3x3[0, 0] ** 2 + T_px_3x3[1, 0] ** 2)
    print(f"추정된 잔여 스케일(1.0 근접해야 정상): {est_scale:.4f}")

    # --- 4) 픽셀 변환 -> world(m) 변환 ---
    M1_world = map1.pixel_to_world_mat()          # img1_px -> robot1_world
    M2_world = map2.pixel_to_world_mat()          # img2_px -> robot2_world
    S = mat_scale(scale_factor)                    # img2_px -> img2resized_px

    F_estimated = M2_world @ np.linalg.inv(S) @ np.linalg.inv(T_px_3x3) @ np.linalg.inv(M1_world)

    theta_est, tx_est, ty_est = decompose_se2(F_estimated)
    print("\n[추정값] 로봇1 맵 프레임 -> 로봇2 맵 프레임 변환 (F_estimated):")
    print(F_estimated)
    print(f"  회전 = {theta_est:.3f} deg, 이동 = ({tx_est:.4f}, {ty_est:.4f}) m")

    # --- 5) ground truth와 비교 ---
    try:
        with open("ground_truth_transform.json") as f:
            gt = json.load(f)
        theta_true, tx_true, ty_true = gt["theta_deg"], gt["tx"], gt["ty"]
        print("\n[검증] ground truth 대비 오차:")
        print(f"  회전 오차   : {abs(theta_est - theta_true):.3f} deg  (true={theta_true:.3f}, est={theta_est:.3f})")
        print(f"  이동 오차 x : {abs(tx_est - tx_true)*100:.2f} cm  (true={tx_true:.4f}, est={tx_est:.4f})")
        print(f"  이동 오차 y : {abs(ty_est - ty_true)*100:.2f} cm  (true={ty_true:.4f}, est={ty_est:.4f})")
    except FileNotFoundError:
        print("\n(ground_truth_transform.json 없음 — 검증 생략, 합성 데이터가 아닌 실제 맵으로 보입니다)")

    # --- 6) 실제 활용 예시: 좌표 변환 함수 ---
    def transform_point_1_to_2(x1, y1):
        pt = apply_mat(F_estimated, [(x1, y1)])[0]
        return float(pt[0]), float(pt[1])

    def transform_pose_1_to_2(x1, y1, theta1_deg):
        x2, y2 = transform_point_1_to_2(x1, y1)
        theta2_deg = theta1_deg + theta_est
        return x2, y2, theta2_deg

    print("\n--- 사용 예시: 로봇1 좌표계의 목표 지점을 로봇2 좌표계로 변환 ---")
    sample_points_robot1 = [(0.0, 0.0), (2.0, 1.0), (-1.5, 3.0)]
    for (x1, y1) in sample_points_robot1:
        x2, y2 = transform_point_1_to_2(x1, y1)
        print(f"  robot1 frame ({x1:+.2f}, {y1:+.2f}) m  ->  robot2 frame ({x2:+.2f}, {y2:+.2f}) m")

    x2, y2, th2 = transform_pose_1_to_2(1.0, 0.5, 30.0)
    print(f"\n  예) robot1이 (1.00, 0.50, heading=30deg) 로 이동하라는 명령을 받았다면,")
    print(f"      robot2 프레임에서는 ({x2:.2f}, {y2:.2f}, heading={th2:.1f}deg) 에 해당합니다.")

    # 결과를 파일로 저장 (다른 스크립트/실제 로봇 코드에서 재사용 가능)
    with open("estimated_transform_robot1_to_robot2.json", "w") as f:
        json.dump({
            "F_estimated": F_estimated.tolist(),
            "theta_deg": theta_est,
            "tx": tx_est,
            "ty": ty_est,
            "n_matches": len(good),
            "n_inliers": n_inliers,
        }, f, indent=2)
    print("\n저장: estimated_transform_robot1_to_robot2.json")

    # --- 매칭 시각화용으로 결과 데이터를 반환 (04번 스크립트에서 사용) ---
    return {
        "map1": map1, "map2": map2, "img2_resized": img2_resized,
        "kp1": kp1, "kp2": kp2, "good": good, "inlier_mask": inlier_mask,
        "T_px_3x3": T_px_3x3, "F_estimated": F_estimated,
    }


if __name__ == "__main__":
    main()
