"""
04_visualize.py

03번 스크립트의 정합 결과를 시각화한다.
- match_visualization.png : ORB 인라이어 매칭 (해상도 정규화된 이미지 기준)
- merged_map_overlay.png  : 로봇1 맵과 로봇2 맵을 하나의 좌표계로 합친 오버레이
                            (겹치는 벽은 검정 = 정합이 잘 맞는다는 뜻, 빨강 = 로봇1만 탐색,
                             파랑 = 로봇2만 탐색)
"""

import importlib.util
import sys

import cv2
import numpy as np

from map_utils import OCCUPIED, apply_mat, mat_translate

# 03번 스크립트를 모듈로 로드해서 main()의 결과(dict)를 재사용
spec = importlib.util.spec_from_file_location("reg", "03_register_and_transform.py")
reg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reg)


def main():
    result = reg.main()
    map1 = result["map1"]
    map2 = result["map2"]
    img2_resized = result["img2_resized"]
    kp1, kp2 = result["kp1"], result["kp2"]
    good = result["good"]
    inlier_mask = result["inlier_mask"]
    T_px_3x3 = result["T_px_3x3"]

    # --- 매칭 시각화 (인라이어만) ---
    mask_list = inlier_mask.astype(np.uint8).tolist()
    match_vis = cv2.drawMatches(
        img2_resized, kp2, map1.image, kp1, good, None,
        matchesMask=mask_list,
        matchColor=(0, 255, 0),
        singlePointColor=None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    cv2.imwrite("match_visualization.png", match_vis)
    print("\n저장: match_visualization.png")

    # --- 로봇1 맵 픽셀좌표계를 기준으로, 로봇2 맵을 정합해서 오버레이 ---
    scale_factor = map2.resolution / map1.resolution
    from map_utils import mat_scale
    S = mat_scale(scale_factor)  # img2_px -> img2resized_px
    M_2to1 = T_px_3x3 @ S        # img2_px -> img1_px  (로봇2 픽셀을 로봇1 픽셀 좌표계로)

    h1, w1 = map1.image.shape
    h2, w2 = map2.image.shape

    corners1 = np.array([[0, 0], [w1, 0], [0, h1], [w1, h1]], dtype=np.float64)
    corners2_in_1 = apply_mat(M_2to1, [[0, 0], [w2, 0], [0, h2], [w2, h2]])
    all_corners = np.vstack([corners1, corners2_in_1])

    min_xy = all_corners.min(axis=0) - 10
    max_xy = all_corners.max(axis=0) + 10
    canvas_w = int(np.ceil(max_xy[0] - min_xy[0]))
    canvas_h = int(np.ceil(max_xy[1] - min_xy[1]))

    T_shift = mat_translate(-min_xy[0], -min_xy[1])

    map1_in_canvas = cv2.warpAffine(
        map1.image, (T_shift)[:2, :], (canvas_w, canvas_h),
        flags=cv2.INTER_NEAREST, borderValue=205,
    )
    M_2to1_canvas = T_shift @ M_2to1
    map2_in_canvas = cv2.warpAffine(
        map2.image, M_2to1_canvas[:2, :], (canvas_w, canvas_h),
        flags=cv2.INTER_NEAREST, borderValue=205,
    )

    occ1 = map1_in_canvas == OCCUPIED
    occ2 = map2_in_canvas == OCCUPIED
    known1 = map1_in_canvas != 205   # 로봇1이 실제로 탐색한(unknown이 아닌) 영역
    known2 = map2_in_canvas != 205   # 로봇2가 실제로 탐색한(unknown이 아닌) 영역
    both_known = known1 & known2      # 두 로봇이 공통으로 탐색한(겹치는) 영역

    overlay = np.full((canvas_h, canvas_w, 3), 255, dtype=np.uint8)  # 흰 배경(free/unknown 공통)
    overlay[occ1 & ~occ2] = (0, 0, 255)     # BGR: 빨강 = 로봇1만 탐색한 벽
    overlay[occ2 & ~occ1] = (255, 0, 0)     # BGR: 파랑 = 로봇2만 탐색한 벽
    overlay[occ1 & occ2] = (0, 0, 0)        # 겹침(정합 잘 맞음) = 검정

    # 두 로봇이 공통으로 탐색한 영역의 경계를 옅은 초록 테두리로 표시 (참고용)
    common_edge = cv2.morphologyEx(both_known.astype(np.uint8) * 255, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    overlay[common_edge > 0] = (0, 200, 0)

    # 범례 텍스트
    legend = overlay.copy()
    cv2.rectangle(legend, (0, 0), (canvas_w, 26), (255, 255, 255), -1)
    cv2.putText(legend, "black=both agree | red=robot1 only | blue=robot2 only | green outline=common area",
                (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)

    cv2.imwrite("merged_map_overlay.png", legend)
    print("저장: merged_map_overlay.png")

    # 전체 영역 기준(참고용)
    overlap_pixels = int((occ1 & occ2).sum())
    only1 = int((occ1 & ~occ2).sum())
    only2 = int((occ2 & ~occ1).sum())
    print(f"\n[전체 영역] 벽 픽셀: 일치 {overlap_pixels}px, 로봇1만 {only1}px, 로봇2만 {only2}px "
          f"(단, 이 중 상당수는 애초에 한쪽 로봇만 탐색한 영역이라 정합 오차가 아님)")

    # 두 로봇이 공통으로 탐색한 영역만으로 계산한 IoU (진짜 정합 정확도 지표)
    occ1_c = occ1 & both_known
    occ2_c = occ2 & both_known
    inter = int((occ1_c & occ2_c).sum())
    union = int((occ1_c | occ2_c).sum())
    if union > 0:
        iou = inter / union
        print(f"\n[공통 탐색 영역만] 벽 픽셀 IoU(교집합/합집합): {iou:.3f}  (1.0에 가까울수록 정합이 정확함)")
        print(f"  -> 공통 탐색 영역: {int(both_known.sum())}px, 그 중 벽 일치: {inter}px, 벽 불일치(둘 중 하나만): {union - inter}px")


if __name__ == "__main__":
    main()
