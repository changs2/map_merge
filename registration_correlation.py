"""
registration_correlation.py

사용자 요청: "correlation 개념이 들어간 정합성 테스트도 필요해. feature가 적은 맵에서는 그게
유용한걸 확인했어."

지금까지의 register_maps()는 전부 ORB(코너/모서리 특징점) + RANSAC 기반이다. ORB는 "국소적으로
뚜렷하게 구별되는 코너"가 여러 개 있어야 잘 동작하는데, 실제로는 다음 같은 경우 이 가정이
깨진다:
  - 크고 텅 빈 홀/창고처럼 벽 모서리 자체가 적은 맵
  - 원기둥(circular column)처럼 국소적으로 어디를 봐도 곡률이 똑같아서(회전 대칭) ORB
    디스크립터가 서로 구별이 안 되는(aliasing) 구조
  - 로봇이 겹치는 영역에서 우연히 코너를 거의 못 본 경우

이런 경우 ORB는 "특징점 부족"/"매칭 부족"으로 아예 실패하거나, 더 나쁘게는 서로 다른 코너를
혼동해서 그럴듯하지만 틀린 변환을 확신을 갖고 반환할 수 있다(앞서 로봇3 반복구조 앨리어싱과
같은 종류의 문제). 반면 상호상관(cross-correlation) 기반 매칭은 "국소적으로 구별되는 코너"가
없어도, 두 이미지의 OCCUPIED(벽) 실루엣 전체를 통째로 비교하기 때문에 이런 상황에 더 강하다 —
개별 지점은 다 비슷해 보여도, 전체 형태·위치가 맞아떨어지는 지점은 유일하게 정해지는 경우가
많기 때문이다.

이 모듈은 ORB+RANSAC의 대안/폴백으로 쓸 수 있는 회전 스윕 + 정규화 상호상관
(cv2.matchTemplate, TM_CCOEFF_NORMED) 기반 정합 함수 register_correlation()을 제공한다.
"""

import numpy as np
import cv2

from map_utils import mat_scale, decompose_se2, classify_occupancy, OCCUPIED


def _rotate_mask_no_crop(mask, angle_deg):
    """mask(2D, float32)를 중심 기준 angle_deg 만큼 회전하되, 회전으로 커진 내용이 잘리지
    않도록 캔버스 자체를 넉넉하게 키워서 반환한다.

    반환: (rotated, M) — M은 원본 mask 픽셀 좌표 -> rotated 캔버스 픽셀 좌표로 가는 2x3
    어파인 행렬(순방향, cv2.getRotationMatrix2D와 동일한 표준 규약). cv2.warpAffine은
    이 M을 이용해 내부적으로 역방향 샘플링을 하지만, M 자체는 항상 "원본 -> 목적지" 순방향
    매핑이다(다른 곳의 T_px 규약과 일치시키기 위해 이 방향으로 통일).
    """
    h, w = mask.shape
    cx, cy = w / 2.0, h / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)

    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    new_w = int(np.ceil(h * sin + w * cos))
    new_h = int(np.ceil(h * cos + w * sin))
    M[0, 2] += new_w / 2.0 - cx
    M[1, 2] += new_h / 2.0 - cy

    rotated = cv2.warpAffine(mask, M, (new_w, new_h), flags=cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    return rotated, M


def register_correlation(map1, map2, angle_step_coarse=2.0, angle_step_fine=0.2, fine_window=3.0,
                          margin_frac=0.6, min_occupied_px=30):
    """ORB 특징점이 부족할 때를 위한 상관관계 기반 정합 폴백.

    ORB+RANSAC과 달리 개별 특징점/디스크립터를 전혀 쓰지 않는다. 대신:
      1. 두 맵을 classify_occupancy()로 정리해서 OCCUPIED(벽) 이진 마스크만 뽑는다
         (가구/노이즈보다 구조적으로 안정적인 "벽 실루엣"을 매칭 대상으로 삼는다).
      2. map2 마스크를 해상도 정규화(scale_factor)로 map1과 같은 px 밀도로 리샘플링한다.
      3. 회전각을 성글게(angle_step_coarse) 훑으면서, 각 회전에서
         cv2.matchTemplate(..., TM_CCOEFF_NORMED)으로 map1 위에서 가장 잘 겹치는 위치와
         그때의 정규화 상관계수(-1~1, 1이 완벽 일치)를 구한다.
      4. 상관계수가 가장 높은 회전 근방을 촘촘하게(angle_step_fine) 다시 훑어 정밀화한다.
      5. 최종 (회전, 위치)로부터 ORB 경로와 동일한 T_px(픽셀 변환) 및 F_estimated(world SE(2))를
         계산한다 — 반환 형식은 register_maps()의 ORB 경로와 최대한 맞춰서 그대로 바꿔 끼울 수
         있게 했다.

    한계 (문서화해두는 게 중요):
      - map1과 map2가 완전히 어긋난 방향으로 비교돼도 "그중 가장 나은" 상관계수를 반환하므로,
        아예 안 겹치는 두 맵을 넣으면 낮은 상관계수의 그럴듯해 보이는 오답을 낼 수 있다 —
        correlation_score 자체를 반드시 신뢰도 확인에 써야 한다(대략 0.5 미만이면 의심).
      - 완전히 대칭적인 구조(정사각형 방, 원형 홀 전체가 다 보이는 경우 등)에서는 여러 회전이
        동일한 최고 상관계수를 가질 수 있다(회전 앨리어싱) — ORB의 반복 구조 앨리어싱과 유사한
        원리적 한계로, 이 함수도 완전히 자유롭지는 않다.
      - 두 맵이 서로 다른 방향의 "직선 벽 하나"만 겹치는 경우, 그 벽을 따라가는 방향의
        이동은 상관계수가 넓은 평지(ridge)를 이루어 유일해가 안 정해질 수 있다 — 이건 특정
        방법의 한계가 아니라 정보 자체가 부족한 상황(어떤 알고리즘도 못 푼다).
    """
    m1c = classify_occupancy(map1.image, map1.occupied_thresh, map1.free_thresh, map1.negate)
    m2c = classify_occupancy(map2.image, map2.occupied_thresh, map2.free_thresh, map2.negate)

    mask1 = (m1c == OCCUPIED).astype(np.float32)
    mask2_native = (m2c == OCCUPIED).astype(np.float32)

    scale_factor = map2.resolution / map1.resolution
    mask2 = cv2.resize(mask2_native, None, fx=scale_factor, fy=scale_factor,
                        interpolation=cv2.INTER_NEAREST)

    n1, n2 = int(mask1.sum()), int(mask2.sum())
    if n1 < min_occupied_px or n2 < min_occupied_px:
        return {"ok": False, "reason": "OCCUPIED 픽셀 부족(상관관계 계산 불가)",
                "n_occupied_px1": n1, "n_occupied_px2": n2}

    margin = int(margin_frac * max(mask1.shape + mask2.shape))
    padded1 = cv2.copyMakeBorder(mask1, margin, margin, margin, margin,
                                  cv2.BORDER_CONSTANT, value=0.0)

    def score_at_angle(angle_deg):
        rotated, M = _rotate_mask_no_crop(mask2, angle_deg)
        rh, rw = rotated.shape
        if rh > padded1.shape[0] or rw > padded1.shape[1] or rotated.max() == 0:
            return None
        result = cv2.matchTemplate(padded1, rotated, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        return max_val, max_loc, M, rotated.shape

    best = None
    n_evals = 0
    for angle in np.arange(0.0, 360.0, angle_step_coarse):
        res = score_at_angle(float(angle))
        n_evals += 1
        if res is None:
            continue
        if best is None or res[0] > best[0]:
            best = (res[0], float(angle)) + res[1:]

    if best is None:
        return {"ok": False, "reason": "회전 스윕 실패(템플릿이 검색영역보다 항상 큼)"}

    coarse_angle = best[1]
    for angle in np.arange(coarse_angle - fine_window, coarse_angle + fine_window + 1e-9,
                            angle_step_fine):
        res = score_at_angle(float(angle))
        n_evals += 1
        if res is None:
            continue
        if res[0] > best[0]:
            best = (res[0], float(angle)) + res[1:]

    corr_score, best_angle, max_loc, M_rot, rotated_shape = best

    top_left_in_map1 = (max_loc[0] - margin, max_loc[1] - margin)
    M_rot_3x3 = np.vstack([M_rot, [0.0, 0.0, 1.0]])
    T_shift = np.array([[1, 0, top_left_in_map1[0]],
                         [0, 1, top_left_in_map1[1]],
                         [0, 0, 1]], dtype=np.float64)
    # T_px: map2(리사이즈된) 픽셀 좌표 -> map1 픽셀 좌표 (ORB 경로의 T_px_3x3과 동일한 의미)
    T_px_3x3 = T_shift @ M_rot_3x3

    M1_world = map1.pixel_to_world_mat()
    M2_world = map2.pixel_to_world_mat()
    S = mat_scale(scale_factor)
    F_estimated = M2_world @ np.linalg.inv(S) @ np.linalg.inv(T_px_3x3) @ np.linalg.inv(M1_world)
    theta_est, tx_est, ty_est = decompose_se2(F_estimated)

    return {
        "ok": True,
        "method": "correlation",
        "F_estimated": F_estimated,
        "theta_deg": theta_est,
        "tx": tx_est,
        "ty": ty_est,
        "correlation_score": float(corr_score),
        "best_angle_deg": best_angle,
        "n_occupied_px1": n1,
        "n_occupied_px2": n2,
        "n_angle_evals": n_evals,
        "T_px_3x3": T_px_3x3,
        "scale_factor": scale_factor,
        "mask1": mask1,
        "mask2_resized": mask2,
    }
