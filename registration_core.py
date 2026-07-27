"""
registration_core.py

03_register_and_transform.py 의 핵심 로직을, 파일을 매번 새로 쓰지 않고
반복 호출할 수 있는 순수 함수로 뽑아낸 버전. 노이즈 강건성 테스트(05번 스크립트)처럼
같은 알고리즘을 다양한 입력에 대해 여러 번 돌려야 할 때 사용한다.
"""

import numpy as np
import cv2

from map_utils import UNKNOWN, mat_scale, decompose_se2, classify_occupancy
from registration_correlation import register_correlation

# residual_scale이 이 범위를 벗어나면 ORB+RANSAC 결과를 "신뢰 가능"으로 치지 않는다
# (다른 문서에서도 이미 이 [0.7, 1.3] 기준을 발산 감지에 쓰고 있음 — 여기서도 동일 기준 재사용).
_RESIDUAL_SCALE_OK_RANGE = (0.7, 1.3)
# 상관관계 폴백 결과도 무조건 믿지 않는다 — occupied 픽셀이 너무 적게 남은 극단적 침식(erosion)
# 케이스에서는 상관관계 자체도 낮은 점수로 엉뚱한 위치에 안착하는 걸 실측으로 확인했다
# (12_correlation_registration_test.py 참고). 이 임계값 미만이면 상관관계도 실패로 취급한다.
_MIN_CORRELATION_SCORE = 0.4


def _orb_result_reliable(res):
    """ok=True인 ORB 결과라도 residual_scale이 [0.7, 1.3] 밖이면 신뢰하지 않는다.
    코너를 둥글게 뭉개는 것 같은 노이즈에서는 RANSAC이 "그럴듯하지만 완전히 틀린"
    변환에 확신을 갖고 수렴해버리는 경우가 있는데(반복 구조 앨리어싱과 같은 종류의
    문제), 이때도 ok=True로 나오기 때문에 ok만으로는 구분이 안 된다."""
    if not res.get("ok"):
        return False
    lo, hi = _RESIDUAL_SCALE_OK_RANGE
    return lo <= res.get("residual_scale", -1.0) <= hi


def filter_keypoints_away_from_unknown(kps, des, image, margin=6):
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


def register_maps(map1, map2, ratio_thresh=0.8, ransac_thresh=3.0, nfeatures=4000, fast_threshold=5,
                   preprocess="auto"):
    """
    map1, map2: map_utils.RobotMap 객체
    preprocess:
        - True  : ORB 특징점 추출 전에 classify_occupancy()로 맵을 깨끗한
          OCCUPIED/FREE/UNKNOWN 3-value로 정리한 뒤에만 정합한다.
        - False : 원본 grayscale 그대로 정합한다 (기존 방식).
        - "auto"(기본값): 전처리 버전과 원본(raw) 버전을 둘 다 시도해서, 성공한(ok=True)
          것들 중 residual_scale이 1.0에 더 가까운 쪽을 채택한다. 실제 테스트에서
          확인한 바로는 전처리가 항상 이기는 게 아니다 — ORB 자체도 회색 영역에 꽤
          강건해서, 노이즈가 너무 커서 애매한 영역이 지도 경계와 이어진 "진짜 미탐색
          영역"과 뭉쳐버리면 전처리가 오히려 쓸만한 특징점까지 지워버릴 수 있고,
          반대로 raw는 통과하지만 전처리가 더 많은 인라이어로 확실히 이기는 경우도
          있었다. 결과가 어느 한쪽이라도 갈릴 수 있으므로 두 결과 다 계산해서
          "더 안전해 보이는" 쪽을 고르는 게 매번 한쪽만 믿는 것보다 안전하다.
          결과 dict의 "preprocess_used" 필드로 실제 어느 쪽이 채택됐는지 확인할 수
          있다. (자세한 내용은 실제_SLAM_비이진맵_처리.md 참고)
    반환: dict — 성공 시 F_estimated(3x3), theta/tx/ty, 매칭통계 등. 실패 시 ok=False.
    """
    if preprocess == "auto":
        res_pre = _register_maps_once(map1, map2, ratio_thresh, ransac_thresh, nfeatures, fast_threshold,
                                        preprocess=True)
        res_raw = _register_maps_once(map1, map2, ratio_thresh, ransac_thresh, nfeatures, fast_threshold,
                                        preprocess=False)
        res_pre["preprocess_used"] = True
        res_raw["preprocess_used"] = False

        ok_pre, ok_raw = res_pre["ok"], res_raw["ok"]
        if ok_pre and ok_raw:
            # 둘 다 성공하면 residual_scale이 1.0에 더 가까운(=RANSAC 피팅이 덜 degenerate한)
            # 쪽을 채택한다. 동률에 가까우면 인라이어가 더 많은 쪽을 우선한다.
            score_pre = abs(res_pre["residual_scale"] - 1.0)
            score_raw = abs(res_raw["residual_scale"] - 1.0)
            if abs(score_pre - score_raw) < 1e-6:
                best_orb = res_pre if res_pre["n_inliers"] >= res_raw["n_inliers"] else res_raw
            else:
                best_orb = res_pre if score_pre < score_raw else res_raw
        else:
            best_orb = res_pre if ok_pre else (res_raw if ok_raw else None)

        # "믿을 만한" ORB 결과가 하나라도 있으면(=ok이고 residual_scale이 정상 범위) 그걸 쓴다.
        if best_orb is not None and _orb_result_reliable(best_orb):
            return best_orb
        if _orb_result_reliable(res_pre):
            return res_pre
        if _orb_result_reliable(res_raw):
            return res_raw

        # 여기 도달했다는 건 raw/전처리 둘 다 "믿을 만한" 결과가 아니라는 뜻이다 — 아예
        # 실패(특징점/매칭 부족, RANSAC 실패, 특이 행렬)했거나, ok=True이긴 한데
        # residual_scale이 [0.7, 1.3] 밖이라 사실상 발산한 것과 같다(코너를 둥글게 뭉개는
        # 노이즈에서 실측: ok=True인데 residual_scale=0.0005, 이동 오차가 수십만 cm였음 —
        # "성공"이라고 자체 보고하는 조용한 오답이 제일 위험하다). 이럴 때 상관관계 폴백을
        # 시도한다 — ORB와 달리 국소 코너의 유일성에 의존하지 않고 벽 실루엣 전체를 비교하므로
        # 코너가 뭉개지거나(원형 기둥, 반복 구조) 부족한 상황에 상대적으로 강하다.
        res_corr = register_correlation(map1, map2)
        corr_reliable = res_corr["ok"] and res_corr.get("correlation_score", 0.0) >= _MIN_CORRELATION_SCORE
        if corr_reliable:
            res_corr["preprocess_used"] = "correlation_fallback"
            res_corr["orb_result_pre"] = {"ok": res_pre.get("ok"), "reason": res_pre.get("reason"),
                                           "residual_scale": res_pre.get("residual_scale")}
            res_corr["orb_result_raw"] = {"ok": res_raw.get("ok"), "reason": res_raw.get("reason"),
                                           "residual_scale": res_raw.get("residual_scale")}
            return res_corr

        # 상관관계도 못 믿겠으면(occupied 픽셀이 너무 적거나 점수가 낮음) 실패로 반환한다.
        # 셋 중 가장 정보가 많아 보이는 ORB 결과(전처리 쪽)를 대표로 삼되, 나머지 두 시도의
        # 사유도 다 남겨서 디버깅에 쓸 수 있게 한다.
        fallback_report = res_pre if res_pre.get("ok") is False else res_raw
        fallback_report = dict(fallback_report)
        fallback_report["ok"] = False
        fallback_report.setdefault("reason", "ORB 결과 신뢰 불가(residual_scale 범위 밖)")
        fallback_report["reason_raw_also_failed"] = res_raw.get("reason") if not ok_raw else \
            f"residual_scale={res_raw.get('residual_scale')} (범위 밖)"
        fallback_report["reason_correlation_also_failed"] = (
            res_corr.get("reason") if not res_corr["ok"]
            else f"correlation_score={res_corr.get('correlation_score'):.3f} (임계값 {_MIN_CORRELATION_SCORE} 미만)"
        )
        return fallback_report

    res = _register_maps_once(map1, map2, ratio_thresh, ransac_thresh, nfeatures, fast_threshold, preprocess)
    res["preprocess_used"] = preprocess
    return res


def _register_maps_once(map1, map2, ratio_thresh, ransac_thresh, nfeatures, fast_threshold, preprocess):
    if preprocess:
        map1_img = classify_occupancy(map1.image, map1.occupied_thresh, map1.free_thresh, map1.negate)
        map2_img_native = classify_occupancy(map2.image, map2.occupied_thresh, map2.free_thresh, map2.negate)
        resize_interp = cv2.INTER_NEAREST  # 이미 정리된 3-value 라벨이므로 보간으로 섞지 않는다
    else:
        map1_img = map1.image
        map2_img_native = map2.image
        resize_interp = cv2.INTER_LINEAR

    scale_factor = map2.resolution / map1.resolution
    img2_resized = cv2.resize(map2_img_native, None, fx=scale_factor, fy=scale_factor,
                               interpolation=resize_interp)

    orb = cv2.ORB_create(nfeatures=nfeatures, scaleFactor=1.2, nlevels=8, fastThreshold=fast_threshold)
    kp1, des1 = orb.detectAndCompute(map1_img, None)
    kp2, des2 = orb.detectAndCompute(img2_resized, None)

    kp1, des1 = filter_keypoints_away_from_unknown(kp1, des1, map1_img)
    kp2, des2 = filter_keypoints_away_from_unknown(kp2, des2, img2_resized)

    if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
        return {"ok": False, "reason": "특징점 부족", "n_kp1": len(kp1), "n_kp2": len(kp2)}

    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    knn = bf.knnMatch(des2, des1, k=2)
    good = [m for m, n in knn if m.distance < ratio_thresh * n.distance]
    good = sorted(good, key=lambda m: m.distance)

    if len(good) < 4:
        return {"ok": False, "reason": "매칭 부족", "n_good": len(good), "n_kp1": len(kp1), "n_kp2": len(kp2)}

    src_pts = np.float32([kp2[m.queryIdx].pt for m in good]).reshape(-1, 2)
    dst_pts = np.float32([kp1[m.trainIdx].pt for m in good]).reshape(-1, 2)

    T_px, inlier_mask = cv2.estimateAffinePartial2D(
        src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=ransac_thresh, confidence=0.999,
    )
    if T_px is None:
        return {"ok": False, "reason": "RANSAC 실패", "n_good": len(good), "n_kp1": len(kp1), "n_kp2": len(kp2)}

    T_px_3x3 = np.vstack([T_px, [0, 0, 1]])
    inlier_mask = inlier_mask.ravel().astype(bool)
    n_inliers = int(inlier_mask.sum())

    # T_px가 거의 특이(singular)한 경우 (예: 반복적인 구조로 인해 RANSAC이 사실상 한 점으로
    # 뭉개지는 degenerate fit을 찾은 경우) inv()가 예외를 던질 수 있다. 크래시 대신 실패로 처리.
    if abs(np.linalg.det(T_px_3x3)) < 1e-9:
        return {"ok": False, "reason": "변환이 특이 행렬(degenerate fit)", "n_good": len(good),
                "n_kp1": len(kp1), "n_kp2": len(kp2), "n_inliers": n_inliers}

    M1_world = map1.pixel_to_world_mat()
    M2_world = map2.pixel_to_world_mat()
    S = mat_scale(scale_factor)

    F_estimated = M2_world @ np.linalg.inv(S) @ np.linalg.inv(T_px_3x3) @ np.linalg.inv(M1_world)
    theta_est, tx_est, ty_est = decompose_se2(F_estimated)

    # T_px는 이론상 회전+이동만 있어야 정상(해상도 정규화로 스케일은 이미 1이어야 함).
    # 매칭이 너무 적거나 나쁘면 RANSAC이 스케일까지 엉뚱하게 추정해버릴 수 있는데, 이 잔여
    # 스케일(residual_scale)이 1.0에서 크게 벗어나는 것이야말로 "발산"의 가장 직접적인 신호다
    # (tx/ty가 세계 좌표로 환산되며 이 스케일 오차가 그대로 곱해져 수십~수백 미터로 부풀려짐).
    residual_scale = float(np.sqrt(T_px_3x3[0, 0] ** 2 + T_px_3x3[1, 0] ** 2))

    return {
        "ok": True,
        "F_estimated": F_estimated,
        "theta_deg": theta_est,
        "tx": tx_est,
        "ty": ty_est,
        "n_kp1": len(kp1),
        "n_kp2": len(kp2),
        "n_good": len(good),
        "n_inliers": n_inliers,
        "inlier_ratio": n_inliers / len(good),
        "residual_scale": residual_scale,
        "kp1": kp1, "kp2": kp2, "good": good, "inlier_mask": inlier_mask,
        "img2_resized": img2_resized, "T_px_3x3": T_px_3x3, "scale_factor": scale_factor,
    }


def wall_iou_common_area(map1, map2, F_estimated, canvas_margin=10, max_canvas_dim=6000):
    """두 맵을 map1 픽셀좌표계로 합쳤을 때, 공통 탐색 영역 내에서의 벽 픽셀 IoU 계산.

    변환이 발산(degenerate)한 경우 캔버스 크기가 비정상적으로 커질 수 있어
    (수백~수천 미터 단위 이동), max_canvas_dim을 넘으면 메모리 폭발을 막기 위해
    (None, None, None)을 반환한다."""
    from map_utils import OCCUPIED, apply_mat, mat_translate

    scale_factor = map2.resolution / map1.resolution
    S = mat_scale(scale_factor)
    T_px_from_F = np.linalg.inv(map2.pixel_to_world_mat()) @ F_estimated @ map1.pixel_to_world_mat()
    # T_px_from_F: map1_px -> map2_px (world 변환 F의 픽셀 버전, S 적용 전)
    # 우리는 map2_px -> map1_px 가 필요하므로 역행렬
    M_2to1 = np.linalg.inv(T_px_from_F)

    h1, w1 = map1.image.shape
    h2, w2 = map2.image.shape
    corners1 = np.array([[0, 0], [w1, 0], [0, h1], [w1, h1]], dtype=np.float64)
    corners2_in_1 = apply_mat(M_2to1, [[0, 0], [w2, 0], [0, h2], [w2, h2]])
    all_corners = np.vstack([corners1, corners2_in_1])
    min_xy = all_corners.min(axis=0) - canvas_margin
    max_xy = all_corners.max(axis=0) + canvas_margin
    canvas_w = int(np.ceil(max_xy[0] - min_xy[0]))
    canvas_h = int(np.ceil(max_xy[1] - min_xy[1]))
    if canvas_w > max_canvas_dim or canvas_h > max_canvas_dim or canvas_w <= 0 or canvas_h <= 0:
        return None, None, None
    T_shift = mat_translate(-min_xy[0], -min_xy[1])

    map1_in_canvas = cv2.warpAffine(map1.image, T_shift[:2, :], (canvas_w, canvas_h),
                                     flags=cv2.INTER_NEAREST, borderValue=205)
    M_2to1_canvas = T_shift @ M_2to1
    map2_in_canvas = cv2.warpAffine(map2.image, M_2to1_canvas[:2, :], (canvas_w, canvas_h),
                                     flags=cv2.INTER_NEAREST, borderValue=205)

    # 정확히 값이 같은지(==0)가 아니라 임계값 기반으로 판정한다. 픽셀에 가우시안 노이즈 등이
    # 섞이면 순수 등호 비교(==OCCUPIED)는 노이즈 한 단계만 있어도 다 false가 되어 IoU가
    # 실제 정합 품질과 무관하게 무너지므로, occupied/unknown/free를 구간(threshold)으로 분류한다.
    occ1 = map1_in_canvas < 100
    occ2 = map2_in_canvas < 100
    known1 = (map1_in_canvas < 100) | (map1_in_canvas > 230)
    known2 = (map2_in_canvas < 100) | (map2_in_canvas > 230)
    both_known = known1 & known2

    occ1_c = occ1 & both_known
    occ2_c = occ2 & both_known
    inter = int((occ1_c & occ2_c).sum())
    union = int((occ1_c | occ2_c).sum())
    return (inter / union) if union > 0 else None, map1_in_canvas, map2_in_canvas


def make_overlay_image(map1_in_canvas, map2_in_canvas, add_legend=True):
    """wall_iou_common_area 가 반환한 두 캔버스를 검정(둘다 벽)/빨강(map1만)/파랑(map2만)
    오버레이 이미지로 합성. 04_visualize.py 의 오버레이 로직을 재사용 가능하게 뽑아낸 것."""
    occ1 = map1_in_canvas < 100
    occ2 = map2_in_canvas < 100
    known1 = (map1_in_canvas < 100) | (map1_in_canvas > 230)
    known2 = (map2_in_canvas < 100) | (map2_in_canvas > 230)
    both_known = known1 & known2

    h, w = map1_in_canvas.shape
    overlay = np.full((h, w, 3), 255, dtype=np.uint8)
    overlay[occ1 & ~occ2] = (0, 0, 255)   # BGR 빨강 = map1만
    overlay[occ2 & ~occ1] = (255, 0, 0)   # BGR 파랑 = map2만
    overlay[occ1 & occ2] = (0, 0, 0)      # 겹침 = 검정

    common_edge = cv2.morphologyEx(both_known.astype(np.uint8) * 255, cv2.MORPH_GRADIENT,
                                    np.ones((3, 3), np.uint8))
    overlay[common_edge > 0] = (0, 200, 0)

    if add_legend:
        cv2.rectangle(overlay, (0, 0), (w, 24), (255, 255, 255), -1)
        cv2.putText(overlay, "black=agree | red=map1 only | blue=map2 only | green=common area",
                    (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    return overlay
