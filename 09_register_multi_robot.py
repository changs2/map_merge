"""
09_register_multi_robot.py

로봇1을 기준(허브)으로 로봇2~5 맵을 각각 정합한다 (N:1 방식 — 스포크들끼리는 서로 겹치지
않아도 되고, 각자 허브와만 겹치면 된다). 5대까지 결합하는 실제 시나리오의 축소판.

각 쌍(robot1, robotN)에 대해:
- register_maps() 로 회전/이동 추정
- ground truth와 비교(합성 데이터라 참값을 알고 있음)
- robot1 좌표계로 변환하는 픽셀 변환을 구해서, 마지막에 5개 맵을 전부 하나의 캔버스에
  색깔별로 겹쳐서 보여주는 통합 시각화를 만든다.
"""

import json
import csv

import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches

from map_utils import RobotMap, apply_mat, mat_translate, mat_scale, OCCUPIED
from registration_core import register_maps

_KO_FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
fm.fontManager.addfont(_KO_FONT_PATH)
plt.rcParams["font.family"] = fm.FontProperties(fname=_KO_FONT_PATH).get_name()
plt.rcParams["axes.unicode_minus"] = False

# 카테고리 컬러 (BGR, dataviz 스킬 기준 순서: blue, green, magenta, yellow) — 로봇2~5에 순서대로 할당
ROBOT_COLORS_BGR = {
    "robot2": (214, 120, 42),   # blue   #2a78d6
    "robot3": (0, 131, 0),      # green  #008300
    "robot4": (164, 123, 232),  # magenta #e87ba4 (BGR)
    "robot5": (0, 161, 237),    # yellow #eda100 (BGR)
}
HUB_COLOR_BGR = (60, 60, 60)  # robot1(허브)은 진회색


def load_ground_truth():
    with open("ground_truth_transform.json") as f:
        gt2 = json.load(f)
    with open("ground_truth_transforms_multi.json") as f:
        gt_multi = json.load(f)
    gt = {"robot2": gt2}
    gt.update(gt_multi)
    return gt


def combined_px_transform(map1, mapN, res):
    """robotN_px -> robot1_px 로 가는 3x3 변환 (04_visualize.py와 동일 로직)."""
    scale_factor = mapN.resolution / map1.resolution
    S = mat_scale(scale_factor)
    return res["T_px_3x3"] @ S


def main():
    map1 = RobotMap.load("robot1_map.yaml")
    spokes = {name: RobotMap.load(f"{name}_map.yaml") for name in ["robot2", "robot3", "robot4", "robot5"]}
    gt = load_ground_truth()

    rows = []
    results = {}          # 정합에 성공한(수치상 ok) 모든 결과
    accepted = {}         # 그 중 residual_scale 검증까지 통과해서 실제로 신뢰할 수 있는 것만

    for name, mapN in spokes.items():
        res = register_maps(map1, mapN)
        if not res["ok"]:
            print(f"[{name}] 정합 실패: {res.get('reason')}")
            rows.append({"robot": name, "ok": False, "diverged": False})
            continue

        results[name] = res
        theta_true, tx_true, ty_true = gt[name]["theta_deg"], gt[name]["tx"], gt[name]["ty"]
        rot_err = float(abs(res["theta_deg"] - theta_true))
        trans_err = float(np.hypot(res["tx"] - tx_true, res["ty"] - ty_true) * 100)
        residual_scale = res["residual_scale"]
        # residual_scale이 1.0에서 크게 벗어나면(=RANSAC 피팅이 degenerate) 실제 서비스라면
        # 이 결과를 신뢰하지 않고 폐기해야 한다 (05번 노이즈 테스트에서 확인한 것과 동일한 신호).
        diverged = bool(abs(residual_scale - 1.0) > 0.3)
        if not diverged:
            accepted[name] = res

        rows.append({
            "robot": name, "ok": True, "diverged": diverged,
            "resolution": mapN.resolution, "n_good": res["n_good"], "n_inliers": res["n_inliers"],
            "inlier_ratio": round(res["inlier_ratio"], 3), "residual_scale": round(residual_scale, 4),
            "theta_true": round(theta_true, 3), "theta_est": round(res["theta_deg"], 3),
            "rot_err_deg": round(rot_err, 3),
            "tx_true": round(tx_true, 3), "ty_true": round(ty_true, 3),
            "tx_est": round(res["tx"], 3), "ty_est": round(res["ty"], 3),
            "trans_err_cm": round(trans_err, 2),
        })
        tag = "  [발산! 이 결과는 폐기해야 함]" if diverged else ""
        print(f"[robot1 <-> {name}] 회전오차={rot_err:.3f}deg  이동오차={trans_err:.2f}cm  "
              f"인라이어={res['n_inliers']}/{res['n_good']} (residual_scale={residual_scale:.3f}){tag}")

    with open("multi_robot_results.csv", "w", newline="", encoding="utf-8-sig") as f:
        fieldnames = ["robot", "ok", "diverged", "resolution", "n_good", "n_inliers", "inlier_ratio",
                      "residual_scale", "theta_true", "theta_est", "rot_err_deg", "tx_true", "ty_true",
                      "tx_est", "ty_est", "trans_err_cm"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})
    print("\n저장: multi_robot_results.csv")

    n_diverged = sum(1 for r in rows if r.get("diverged"))
    if n_diverged:
        print(f"주의: {n_diverged}개 로봇에서 발산이 감지되어 통합 시각화에서 제외했습니다 "
              f"(residual_scale 기준 자동 폐기). 해당 로봇은 재시도/파라미터 조정이 필요합니다.")

    build_combined_overlay(map1, spokes, accepted)


def build_combined_overlay(map1, spokes, results):
    h1, w1 = map1.image.shape
    corners1 = np.array([[0, 0], [w1, 0], [0, h1], [w1, h1]], dtype=np.float64)
    all_corners = [corners1]
    px_transforms = {}

    for name, mapN in spokes.items():
        if name not in results:
            continue
        M = combined_px_transform(map1, mapN, results[name])
        px_transforms[name] = M
        h, w = mapN.image.shape
        c = apply_mat(M, [[0, 0], [w, 0], [0, h], [w, h]])
        all_corners.append(c)

    all_corners = np.vstack(all_corners)
    margin = 15
    min_xy = all_corners.min(axis=0) - margin
    max_xy = all_corners.max(axis=0) + margin
    canvas_w = int(np.ceil(max_xy[0] - min_xy[0]))
    canvas_h = int(np.ceil(max_xy[1] - min_xy[1]))
    T_shift = mat_translate(-min_xy[0], -min_xy[1])

    canvas = np.full((canvas_h, canvas_w, 3), 255, dtype=np.float64)

    def blend_layer(occ_mask, color_bgr, alpha=0.55):
        color = np.array(color_bgr, dtype=np.float64)
        for c in range(3):
            canvas[:, :, c] = np.where(occ_mask, canvas[:, :, c] * (1 - alpha) + color[c] * alpha, canvas[:, :, c])

    # 허브(로봇1) 먼저 그리기
    map1_in_canvas = cv2.warpAffine(map1.image, T_shift[:2, :], (canvas_w, canvas_h),
                                     flags=cv2.INTER_NEAREST, borderValue=205)
    blend_layer(map1_in_canvas < 100, HUB_COLOR_BGR, alpha=0.9)

    for name, M in px_transforms.items():
        mapN = spokes[name]
        M_canvas = T_shift @ M
        warped = cv2.warpAffine(mapN.image, M_canvas[:2, :], (canvas_w, canvas_h),
                                 flags=cv2.INTER_NEAREST, borderValue=205)
        blend_layer(warped < 100, ROBOT_COLORS_BGR[name], alpha=0.55)

    canvas = np.clip(canvas, 0, 255).astype(np.uint8)
    canvas_rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)

    fig, ax = plt.subplots(figsize=(10, 8))
    fig.patch.set_facecolor("#fcfcfb")
    ax.imshow(canvas_rgb)
    ax.axis("off")

    def bgr_to_rgb_hex(bgr):
        b, g, r = bgr
        return f"#{r:02x}{g:02x}{b:02x}"

    handles = [mpatches.Patch(color=bgr_to_rgb_hex(HUB_COLOR_BGR), label="robot1 (기준/허브)")]
    for name in ["robot2", "robot3", "robot4", "robot5"]:
        if name in results:
            handles.append(mpatches.Patch(color=bgr_to_rgb_hex(ROBOT_COLORS_BGR[name]), label=name))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=5, frameon=False, fontsize=10)
    ax.set_title("5대 로봇 맵을 robot1 기준 좌표계로 통합 정합 (겹치는 벽=색이 섞여 진해짐)",
                 fontsize=12, pad=40)

    fig.tight_layout()
    fig.savefig("multi_robot_merged_map.png", dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight")
    print("저장: multi_robot_merged_map.png")


if __name__ == "__main__":
    main()
