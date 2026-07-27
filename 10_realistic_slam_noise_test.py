"""
10_realistic_slam_noise_test.py

사용자가 실제 ROS2 Jazzy + TurtleBot4로 SLAM을 돌려보니, 맵이 합성 테스트 데이터처럼
깨끗한 3-value(OCCUPIED/FREE/UNKNOWN)가 아니라 셀별 점유확률이 수렴하지 않은 회색
영역이 넓게 낀 상태로 나왔고, 이 때문에 정합 실패 확률이 높아졌다고 보고했다.

이 스크립트는:
1. map_noise.py 에 새로 추가한 probabilistic_haze 노이즈(약/중/강)로 로봇2 맵에
   그 현상을 재현한다 (로봇1은 깨끗한 그대로 둔다 — 05번 노이즈 테스트와 같은 설계).
2. 같은 노이즈 맵을 놓고 세 가지 모드를 register_maps()로 비교한다:
   - raw(전처리없음): 기존 방식, grayscale 그대로 ORB
   - preprocessed(전처리만): classify_occupancy로 항상 정리한 뒤 ORB
   - auto(권장·기본값): 위 둘을 다 시도해서 residual_scale이 1.0에 더 가까운 쪽을 채택
     (registration_core.py의 새 기본 동작)
3. 결과를 CSV/JSON, 3-way 비교 차트, 대표 사례의 match/overlay 시각화로 남긴다.
"""

import json
import csv

import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

from map_utils import RobotMap, classify_occupancy, UNKNOWN
from map_noise import apply_noise, noise_seed
from registration_core import register_maps, wall_iou_common_area, make_overlay_image

_KO_FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
fm.fontManager.addfont(_KO_FONT_PATH)
plt.rcParams["font.family"] = fm.FontProperties(fname=_KO_FONT_PATH).get_name()
plt.rcParams["axes.unicode_minus"] = False

LEVELS = ["약", "중", "강"]
BASE_SEED = 20260724


def load_gt():
    with open("ground_truth_transform.json") as f:
        return json.load(f)


def run_one(map1, map2_noisy, gt, preprocess):
    res = register_maps(map1, map2_noisy, preprocess=preprocess)
    if not res["ok"]:
        return {"ok": False, "reason": res.get("reason"), "n_kp1": res.get("n_kp1"),
                "n_kp2": res.get("n_kp2"), "n_good": res.get("n_good"),
                "n_inliers": res.get("n_inliers")}, res

    method = res.get("method", "ORB")
    rot_err = float(abs(res["theta_deg"] - gt["theta_deg"]))
    trans_err = float(np.hypot(res["tx"] - gt["tx"], res["ty"] - gt["ty"]) * 100)
    residual_scale = res.get("residual_scale")
    # correlation 폴백은 스케일을 known-resolution 비율로 고정해서 쓰므로 ORB의
    # "잔여 스케일 발산" 개념이 없다 -> 이동/회전 오차만으로 발산 여부를 판단한다.
    if residual_scale is not None:
        diverged = bool(abs(residual_scale - 1.0) > 0.3 or trans_err > 1000 or rot_err > 45)
    else:
        diverged = bool(trans_err > 1000 or rot_err > 45)
    iou, _, _ = (None, None, None)
    if not diverged:
        iou, _, _ = wall_iou_common_area(map1, map2_noisy, res["F_estimated"])

    row = {
        "ok": True,
        "method": method,
        "n_kp1": res.get("n_kp1"), "n_kp2": res.get("n_kp2"), "n_good": res.get("n_good"),
        "n_inliers": res.get("n_inliers"),
        "inlier_ratio": round(res["inlier_ratio"], 3) if res.get("inlier_ratio") is not None else None,
        "residual_scale": round(residual_scale, 4) if residual_scale is not None else None,
        "correlation_score": round(res["correlation_score"], 4) if res.get("correlation_score") is not None else None,
        "rot_err_deg": round(rot_err, 3), "trans_err_cm": round(trans_err, 2),
        "wall_iou": round(iou, 3) if iou is not None else None,
        "diverged": diverged,
    }
    return row, res


def main():
    map1 = RobotMap.load("robot1_map.yaml")
    map2_clean = RobotMap.load("robot2_map.yaml")
    gt = load_gt()

    rows = []
    worst_case = None  # (raw_diverged and not preprocessed_diverged) 인 가장 강한 사례를 시각화용으로 보관

    for level in LEVELS:
        seed = noise_seed(BASE_SEED, "probabilistic_haze", level)
        rng = np.random.default_rng(seed)
        noisy_img = apply_noise(map2_clean.image, "probabilistic_haze", level, rng)
        map2_noisy = RobotMap(noisy_img, map2_clean.resolution, map2_clean.origin,
                               map2_clean.negate, map2_clean.occupied_thresh,
                               map2_clean.free_thresh, name=f"robot2_haze_{level}")

        # 참고용: 이 노이즈가 픽셀을 몇 %나 "애매한 회색"으로 바꿨는지
        gray_frac = float(np.mean((noisy_img > 30) & (noisy_img < 220)))

        row_raw, res_raw = run_one(map1, map2_noisy, gt, preprocess=False)
        row_pre, res_pre = run_one(map1, map2_noisy, gt, preprocess=True)
        row_auto, res_auto = run_one(map1, map2_noisy, gt, preprocess="auto")

        for tag, row in [("raw(전처리없음)", row_raw), ("preprocessed(전처리만)", row_pre),
                         ("auto(권장·기본값)", row_auto)]:
            rs_str = f"{row['residual_scale']:.4f}" if row.get("residual_scale") is not None else "N/A"
            method_str = row.get("method", "ORB")
            print(f"[{level} / {tag}] " + (
                f"회전오차={row['rot_err_deg']:.3f}deg 이동오차={row['trans_err_cm']:.2f}cm "
                f"인라이어={row['n_inliers']}/{row['n_good']} residual_scale={rs_str} "
                f"method={method_str} diverged={row['diverged']}" if row["ok"] else f"실패: {row.get('reason')}"
            ))
            rows.append({"level": level, "gray_pixel_fraction": round(gray_frac, 4),
                         "mode": tag, **row})

        raw_bad = row_raw.get("diverged", True) or not row_raw.get("ok", False)
        auto_good = row_auto.get("ok", False) and not row_auto.get("diverged", True)
        if raw_bad and auto_good:
            worst_case = (level, map2_noisy, res_raw, res_pre, res_auto, row_raw, row_pre, row_auto)

        cv2.imwrite(f"noisy_example_probabilistic_haze_{level}.png", noisy_img)

    with open("realistic_slam_noise_results.csv", "w", newline="", encoding="utf-8-sig") as f:
        fieldnames = ["level", "mode", "gray_pixel_fraction", "ok", "method", "reason", "n_kp1", "n_kp2",
                      "n_good", "n_inliers", "inlier_ratio", "residual_scale", "correlation_score",
                      "rot_err_deg", "trans_err_cm", "wall_iou", "diverged"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})
    with open("realistic_slam_noise_results.json", "w") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    print("\n저장: realistic_slam_noise_results.csv/json")

    plot_comparison(rows)

    if worst_case is not None:
        make_visuals(map1, *worst_case)
    else:
        # raw가 실패하는 사례가 없더라도, 가장 강한 노이즈(강)에서의 3-way 매칭 비교는 남긴다
        level = "강"
        seed = noise_seed(BASE_SEED, "probabilistic_haze", level)
        rng = np.random.default_rng(seed)
        noisy_img = apply_noise(map2_clean.image, "probabilistic_haze", level, rng)
        map2_noisy = RobotMap(noisy_img, map2_clean.resolution, map2_clean.origin,
                               map2_clean.negate, map2_clean.occupied_thresh,
                               map2_clean.free_thresh, name=f"robot2_haze_{level}")
        row_raw, res_raw = run_one(map1, map2_noisy, gt, preprocess=False)
        row_pre, res_pre = run_one(map1, map2_noisy, gt, preprocess=True)
        row_auto, res_auto = run_one(map1, map2_noisy, gt, preprocess="auto")
        make_visuals(map1, level, map2_noisy, res_raw, res_pre, res_auto, row_raw, row_pre, row_auto)


MODES = ["raw(전처리없음)", "preprocessed(전처리만)", "auto(권장·기본값)"]
MODE_TAGS = {"raw(전처리없음)": "raw", "preprocessed(전처리만)": "preprocessed", "auto(권장·기본값)": "auto"}


def plot_comparison(rows):
    metrics = [("rot_err_deg", "회전 오차 (deg)"), ("trans_err_cm", "이동 오차 (cm, 발산 시 절단)"),
               ("residual_scale", "residual_scale (1.0에 가까울수록 정상)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fig.patch.set_facecolor("#fcfcfb")

    x = np.arange(len(LEVELS))
    width = 0.25
    colors = {"raw(전처리없음)": "#c0392b", "preprocessed(전처리만)": "#f0a500", "auto(권장·기본값)": "#2a78d6"}
    offsets = {"raw(전처리없음)": -width, "preprocessed(전처리만)": 0, "auto(권장·기본값)": width}

    for ax, (key, title) in zip(axes, metrics):
        for mode in MODES:
            vals = []
            for level in LEVELS:
                r = next(r for r in rows if r["level"] == level and r["mode"] == mode)
                v = r.get(key)
                if key == "trans_err_cm":
                    v = min(v, 500) if v is not None else 500
                vals.append(v if v is not None else 0)
            ax.bar(x + offsets[mode], vals, width, label=mode, color=colors[mode])
        if key == "residual_scale":
            ax.axhline(1.0, color="#666666", linestyle="--", linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels(LEVELS)
        ax.set_title(title, fontsize=11)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].legend(loc="upper left", frameon=False, fontsize=8)
    fig.suptitle("실제 SLAM 회색조 오염(probabilistic_haze) 노이즈: raw / 전처리만 / auto(둘 다 시도 후 채택) 비교",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig("realistic_slam_noise_chart.png", dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight")
    print("저장: realistic_slam_noise_chart.png")


def make_visuals(map1, level, map2_noisy, res_raw, res_pre, res_auto, row_raw, row_pre, row_auto):
    # 1) 노이즈 준 맵 자체 미리보기 (참고용)
    cv2.imwrite(f"probabilistic_haze_{level}_map_preview.png", map2_noisy.image)

    # 2) raw / preprocessed / auto 매칭 시각화 (성공한 경우만 drawMatches 가능)
    for tag, res, row in [("raw", res_raw, row_raw), ("preprocessed", res_pre, row_pre),
                          ("auto", res_auto, row_auto)]:
        if not row.get("ok"):
            continue
        if row.get("method") == "correlation":
            # 상관관계 폴백은 키포인트/매칭 개념이 없어 drawMatches를 쓸 수 없다 -> 대신
            # 정합에 쓰인 OCCUPIED 마스크 두 장을 나란히 저장해 대체한다.
            mask1_u8 = (res["mask1"] * 255).astype(np.uint8)
            mask2_u8 = (res["mask2_resized"] * 255).astype(np.uint8)
            h = max(mask1_u8.shape[0], mask2_u8.shape[0])
            pad = lambda m: cv2.copyMakeBorder(m, 0, h - m.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=0)
            side_by_side = np.hstack([pad(mask1_u8), pad(mask2_u8)])
            cv2.imwrite(f"match_probabilistic_haze_{level}_{tag}.png", side_by_side)
            print(f"저장: match_probabilistic_haze_{level}_{tag}.png "
                  f"(correlation_score={row.get('correlation_score')}, method=correlation)")
            continue
        img1_show = map1.image
        img2_show = res["img2_resized"]
        matches_img = cv2.drawMatches(
            img2_show, res["kp2"], img1_show, res["kp1"], res["good"], None,
            matchColor=(60, 180, 60), singlePointColor=None,
            matchesMask=res["inlier_mask"].astype(np.uint8).tolist(),
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )
        cv2.imwrite(f"match_probabilistic_haze_{level}_{tag}.png", matches_img)
        print(f"저장: match_probabilistic_haze_{level}_{tag}.png "
              f"(인라이어 {row['n_inliers']}/{row['n_good']}, residual_scale={row['residual_scale']:.4f})")

        if not row.get("diverged", True):
            iou, c1, c2 = wall_iou_common_area(map1, map2_noisy, res["F_estimated"])
            if c1 is not None:
                overlay = make_overlay_image(c1, c2)
                cv2.imwrite(f"overlay_probabilistic_haze_{level}_{tag}.png", overlay)
                print(f"저장: overlay_probabilistic_haze_{level}_{tag}.png (wall_iou={iou:.3f})")


if __name__ == "__main__":
    main()
