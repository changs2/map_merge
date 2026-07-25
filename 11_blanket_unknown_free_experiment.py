"""
11_blanket_unknown_free_experiment.py

사용자 질문: "같은 공간 내에서 로봇이 임의의 위치에서 맵을 딴다"고 가정하면, 각 로봇의 맵에는
(노이즈가 아니라 그냥 정상적으로) 아직 안 가본 넓은 UNKNOWN 영역이 있을 수밖에 없다. 이걸
극단적으로 전부 FREE로 바꿔버리는 필터를 걸고 ORB를 돌리면 어떻게 될까?

지금까지 테스트한 것과의 차이: registration_core.py의 classify_occupancy + despeckle_occupancy는
"지도 경계에 닿았는가"로 진짜 미탐색 영역(경계와 이어짐)과 확률 노이즈(경계와 안 이어진 고립된
섬)를 구분해서, 진짜 미탐색 영역은 그대로 UNKNOWN으로 "남겨둔다". 이 스크립트가 테스트하는
"blanket_free"는 그 구분 없이 크기/경계 접촉 여부와 무관하게 UNKNOWN을 전부 FREE로 바꿔버리는,
지금까지 한 번도 테스트 안 해본 더 극단적인 버전이다.

세 가지를 비교한다:
- raw            : 전처리 없음 (기존 방식)
- classify_despeckle : 지금 register_maps()의 preprocess=True (경계 기반으로 구분해서 정리)
- blanket_free   : 이번에 새로 테스트하는, UNKNOWN을 무조건 FREE로

결과 요약(자세한 내용은 실행 결과 참고):
- 노이즈(probabilistic_haze) 케이스에서는 blanket_free가 가장 강했다 — UNKNOWN이라는 클래스
  자체를 아예 없애버리니, 노이즈가 아무리 세져도(약/중/강 전부) 결과가 완전히 동일했다
  (haze 노이즈는 애초에 확신에 찬 OCCUPIED까지는 침범하지 않게 설계했으므로, "OCCUPIED가
  아니면 다 FREE"로 뭉개버리면 그 노이즈 자체가 아예 안 보이는 것과 같아진다).
- 그러나 반복적인 방/가구 구조로 인한 "지각적 앨리어싱" 케이스(robot1 vs robot3)에서는
  blanket_free가 오히려 완전히 실패했다(특이 행렬) — 진짜 미탐색 영역까지 지워버리면서,
  그 경계선이 주던 "안전하게 걸러지던 특징점 제외 효과"가 사라져 반복 구조 혼동이 더 심해진
  것으로 보인다. 이 케이스는 classify_despeckle(경계 기반 구분)만 성공했다.
- 즉 "무조건 다 지우기"와 "구분해서 지우기" 사이에 실제 트레이드오프가 있다는 걸 확인했다.
  지금 register_maps()의 preprocess="auto"는 raw/classify_despeckle 두 가지만 놓고 고르는데,
  테스트한 범위 안에서는 이 두 개만으로 모든 실패 사례가 커버됐다(각 실패 케이스마다 최소
  하나는 항상 성공했음) — blanket_free를 세 번째 후보로 추가해야 할 필요는 아직 발견 못했다.
"""

import json
import numpy as np
import cv2

from map_utils import RobotMap, classify_occupancy, UNKNOWN, FREE, OCCUPIED
from registration_core import _register_maps_once, filter_keypoints_away_from_unknown, register_maps
from map_utils import mat_scale, decompose_se2


def force_unknown_to_free(img):
    """사용자가 제안한 '극단적' 전처리: UNKNOWN을 전부(경계 접촉 여부/크기 무관하게) FREE로."""
    out = img.copy()
    out[out == UNKNOWN] = FREE
    return out


def register_with_mode(map1, map2, mode):
    """mode: 'raw' | 'classify_despeckle'(현재 auto가 쓰는 것) | 'blanket_free'(이번 질문)"""
    if mode == "raw":
        return _register_maps_once(map1, map2, 0.8, 3.0, 4000, 5, preprocess=False)
    if mode == "classify_despeckle":
        return _register_maps_once(map1, map2, 0.8, 3.0, 4000, 5, preprocess=True)
    if mode == "blanket_free":
        # classify_occupancy로 임계값만 정리하되(despeckle=False로 경계기반 로직은 건너뛰고),
        # 그 다음 UNKNOWN을 전부 FREE로 강제 치환
        m1c = classify_occupancy(map1.image, map1.occupied_thresh, map1.free_thresh, map1.negate, despeckle=False)
        m2c = classify_occupancy(map2.image, map2.occupied_thresh, map2.free_thresh, map2.negate, despeckle=False)
        m1c = force_unknown_to_free(m1c)
        m2c = force_unknown_to_free(m2c)

        scale_factor = map2.resolution / map1.resolution
        img2_resized = cv2.resize(m2c, None, fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_NEAREST)

        orb = cv2.ORB_create(nfeatures=4000, scaleFactor=1.2, nlevels=8, fastThreshold=5)
        kp1, des1 = orb.detectAndCompute(m1c, None)
        kp2, des2 = orb.detectAndCompute(img2_resized, None)
        # UNKNOWN이 하나도 없으니 filter_keypoints_away_from_unknown은 사실상 no-op이지만 형식상 호출
        kp1, des1 = filter_keypoints_away_from_unknown(kp1, des1, m1c)
        kp2, des2 = filter_keypoints_away_from_unknown(kp2, des2, img2_resized)

        if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
            return {"ok": False, "reason": "특징점 부족", "n_kp1": len(kp1), "n_kp2": len(kp2)}

        bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        knn = bf.knnMatch(des2, des1, k=2)
        good = [m for m, n in knn if m.distance < 0.8 * n.distance]
        good = sorted(good, key=lambda m: m.distance)
        if len(good) < 4:
            return {"ok": False, "reason": "매칭 부족", "n_good": len(good)}

        src_pts = np.float32([kp2[m.queryIdx].pt for m in good]).reshape(-1, 2)
        dst_pts = np.float32([kp1[m.trainIdx].pt for m in good]).reshape(-1, 2)
        T_px, inlier_mask = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC,
                                                         ransacReprojThreshold=3.0, confidence=0.999)
        if T_px is None:
            return {"ok": False, "reason": "RANSAC 실패", "n_good": len(good)}
        T_px_3x3 = np.vstack([T_px, [0, 0, 1]])
        inlier_mask = inlier_mask.ravel().astype(bool)
        n_inliers = int(inlier_mask.sum())
        if abs(np.linalg.det(T_px_3x3)) < 1e-9:
            return {"ok": False, "reason": "특이 행렬", "n_good": len(good), "n_inliers": n_inliers}

        M1_world = map1.pixel_to_world_mat()
        M2_world = map2.pixel_to_world_mat()
        S = mat_scale(scale_factor)
        F_estimated = M2_world @ np.linalg.inv(S) @ np.linalg.inv(T_px_3x3) @ np.linalg.inv(M1_world)
        theta_est, tx_est, ty_est = decompose_se2(F_estimated)
        residual_scale = float(np.sqrt(T_px_3x3[0, 0] ** 2 + T_px_3x3[1, 0] ** 2))
        return {"ok": True, "theta_deg": theta_est, "tx": tx_est, "ty": ty_est,
                "n_kp1": len(kp1), "n_kp2": len(kp2), "n_good": len(good), "n_inliers": n_inliers,
                "residual_scale": residual_scale}
    raise ValueError(mode)


def evalpair(map1, map2, gt, label):
    print(f"=== {label} ===")
    for mode in ["raw", "classify_despeckle", "blanket_free"]:
        res = register_with_mode(map1, map2, mode)
        if not res["ok"]:
            print(f"  [{mode}] 실패: {res.get('reason')} (kp1={res.get('n_kp1')} kp2={res.get('n_kp2')} good={res.get('n_good')})")
            continue
        rot = abs(res["theta_deg"] - gt["theta_deg"])
        trans = np.hypot(res["tx"] - gt["tx"], res["ty"] - gt["ty"]) * 100
        print(f"  [{mode}] rot={rot:.3f}deg trans={trans:.2f}cm inliers={res['n_inliers']}/{res['n_good']} "
              f"rs={res['residual_scale']:.4f}")


map1 = RobotMap.load("robot1_map.yaml")
with open("ground_truth_transform.json") as f:
    gt2 = json.load(f)
with open("ground_truth_transforms_multi.json") as f:
    gt_multi = json.load(f)

map2 = RobotMap.load("robot2_map.yaml")
evalpair(map1, map2, gt2, "robot1 vs robot2 (베이스라인, unknown 32~38%)")

for name in ["robot3", "robot4", "robot5"]:
    mapN = RobotMap.load(f"{name}_map.yaml")
    evalpair(map1, mapN, gt_multi[name], f"robot1 vs {name}")

print()
print("=== probabilistic_haze 노이즈 케이스에서도 확인 ===")
from map_noise import apply_noise, noise_seed
BASE_SEED = 20260724
for level in ["약", "중", "강"]:
    seed = noise_seed(BASE_SEED, "probabilistic_haze", level)
    rng = np.random.default_rng(seed)
    noisy_img = apply_noise(map2.image, "probabilistic_haze", level, rng)
    map2_noisy = RobotMap(noisy_img, map2.resolution, map2.origin, map2.negate,
                           map2.occupied_thresh, map2.free_thresh, name=f"robot2_haze_{level}")
    evalpair(map1, map2_noisy, gt2, f"robot1 vs robot2+haze({level})")
