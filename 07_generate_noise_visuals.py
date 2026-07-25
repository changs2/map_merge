"""
07_generate_noise_visuals.py

05번 스크립트가 수치(csv/json)만 남기고 이미지는 대표 예시(강 강도 노이즈 맵)만 저장했던 것을
보완한다. 여기서는 baseline + 노이즈 종류 x 강도 조합(7종 x 3단계 = 21개, 총 22개) 각각에 대해
- match_<noise>_<level>.png  : ORB 인라이어 매칭 시각화 (04번의 match_visualization.png와 동일 스타일)
- overlay_<noise>_<level>.png : 두 맵을 합친 정합 오버레이 (04번의 merged_map_overlay.png와 동일 스타일)
를 생성하고, noise_test_visuals/ 폴더에 저장한다. 마지막에 모든 오버레이를 한 장에 모은
contact sheet(overlay_grid_all.png)도 만든다.

정합이 발산(degenerate)한 경우는 오버레이 캔버스가 비정상적으로 커질 수 있어 overlay는 건너뛰고
match 시각화만 남긴다 (왜 실패했는지 확인하는 용도).
"""

import os
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

from map_utils import RobotMap
from map_noise import apply_noise, NOISE_PRESETS, noise_seed
from registration_core import register_maps, wall_iou_common_area, make_overlay_image

RNG_SEED = 2026
OUT_DIR = "noise_test_visuals"


_KO_FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
fm.fontManager.addfont(_KO_FONT_PATH)
plt.rcParams["font.family"] = fm.FontProperties(fname=_KO_FONT_PATH).get_name()
plt.rcParams["axes.unicode_minus"] = False


def make_match_viz(map1, res):
    mask_list = res["inlier_mask"].astype(np.uint8).tolist()
    return cv2.drawMatches(
        res["img2_resized"], res["kp2"], map1.image, res["kp1"], res["good"], None,
        matchesMask=mask_list, matchColor=(0, 255, 0), singlePointColor=None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )


def process_one(map1, map2, tag):
    """정합 시도 -> match/overlay 이미지를 파일로 저장. 요약 dict 반환."""
    res = register_maps(map1, map2)
    summary = {"tag": tag, "ok": res["ok"], "overlay_path": None, "match_path": None}

    if not res["ok"]:
        print(f"  [{tag}] 정합 실패 ({res.get('reason')}) - 시각화 생략")
        return summary

    match_img = make_match_viz(map1, res)
    match_path = os.path.join(OUT_DIR, f"match_{tag}.png")
    cv2.imwrite(match_path, match_img)
    summary["match_path"] = match_path
    summary["residual_scale"] = res["residual_scale"]

    # 해상도 정규화 이후 RANSAC의 잔여 스케일은 1.0 근처여야 정상이다. 이게 크게 벗어나면
    # (매칭이 너무 적거나 나빠서 생기는 완전히 degenerate한 fit) 오버레이 좌표계 자체가
    # 의미 없어지므로(예: 맵 전체가 한 점으로 뭉개짐) 오버레이 생성을 건너뛴다.
    if abs(res["residual_scale"] - 1.0) > 0.3:
        print(f"  [{tag}] 잔여 스케일 이상(scale={res['residual_scale']:.3f}) - 발산으로 판단, 오버레이 생략")
        return summary

    iou, c1, c2 = wall_iou_common_area(map1, map2, res["F_estimated"])
    if c1 is None:
        print(f"  [{tag}] 변환이 발산해 캔버스가 너무 큼 - 오버레이 생략 (match만 저장)")
        return summary

    overlay = make_overlay_image(c1, c2)
    overlay_path = os.path.join(OUT_DIR, f"overlay_{tag}.png")
    cv2.imwrite(overlay_path, overlay)
    summary["overlay_path"] = overlay_path
    summary["iou"] = iou
    print(f"  [{tag}] match/overlay 저장 완료 (IoU={iou:.3f})" if iou is not None
          else f"  [{tag}] match/overlay 저장 완료")
    return summary


def build_contact_sheet(summaries, thumb_w=260):
    """오버레이가 존재하는 항목들만 모아 하나의 contact sheet 이미지로 합친다."""
    items = [s for s in summaries if s.get("overlay_path")]
    if not items:
        print("오버레이 이미지가 하나도 없어 contact sheet를 만들 수 없습니다.")
        return

    n = len(items)
    ncols = 5
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.2, nrows * 3.0))
    axes = np.atleast_1d(axes).reshape(nrows, ncols)
    fig.patch.set_facecolor("#fcfcfb")

    for i in range(nrows * ncols):
        r, c = divmod(i, ncols)
        ax = axes[r, c]
        ax.set_facecolor("#fcfcfb")
        ax.axis("off")
        if i < n:
            img = cv2.cvtColor(cv2.imread(items[i]["overlay_path"]), cv2.COLOR_BGR2RGB)
            ax.imshow(img)
            ax.set_title(items[i]["tag"], fontsize=9)

    fig.suptitle("노이즈 종류/강도별 정합 오버레이 한눈에 보기\n"
                 "(검정=두 맵 일치, 빨강=로봇1만, 파랑=로봇2만, 초록 테두리=공통 탐색 영역)",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = os.path.join(OUT_DIR, "overlay_grid_all.png")
    fig.savefig(out_path, dpi=130, facecolor=fig.get_facecolor(), bbox_inches="tight")
    print(f"\ncontact sheet 저장: {out_path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    map1 = RobotMap.load("robot1_map.yaml")
    map2_clean = RobotMap.load("robot2_map.yaml")

    summaries = []

    print("[baseline]")
    summaries.append(process_one(map1, map2_clean, "baseline"))

    for noise_type, levels in NOISE_PRESETS.items():
        print(f"[{noise_type}]")
        for level in levels:
            rng = np.random.default_rng(noise_seed(RNG_SEED, noise_type, level))
            noisy_img = apply_noise(map2_clean.image, noise_type, level, rng)
            map2_noisy = RobotMap(image=noisy_img, resolution=map2_clean.resolution,
                                  origin=map2_clean.origin, name=f"robot2_{noise_type}_{level}")
            tag = f"{noise_type}_{level}"
            summaries.append(process_one(map1, map2_noisy, tag))

    build_contact_sheet(summaries)

    n_ok = sum(1 for s in summaries if s["ok"])
    n_overlay = sum(1 for s in summaries if s.get("overlay_path"))
    print(f"\n총 {len(summaries)}개 조합 중 정합 성공 {n_ok}개, 오버레이 생성 {n_overlay}개")
    print(f"모든 결과는 '{OUT_DIR}/' 폴더에 저장됨")


if __name__ == "__main__":
    main()
