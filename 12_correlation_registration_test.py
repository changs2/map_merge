"""
12_correlation_registration_test.py

register_correlation() 검증 + register_maps(preprocess="auto")의 새 상관관계 폴백 검증.

처음에는 "텅 빈 홀 + 원형 기둥"처럼 완전히 새로 합성한 맵으로 이 테스트를 만들려고 했으나,
크롭 범위 안에 원 하나가 통째로 들어가 버리면 그 자체로 회전 방향이 원리적으로 결정 불가능한
(회전 대칭) 상황이 되어 ORB든 상관관계든 어떤 방법으로도 못 푸는 사례가 돼버렸다 — 이건
"상관관계가 유용하다"는 걸 보여주는 예시가 아니라 "정보 자체가 없으면 아무도 못 푼다"는
별개의(이미 다른 문서에서 다룬 지각적 앨리어싱과 같은 종류의) 얘기라서 이 테스트 목적에
안 맞았다.

그래서 이미 검증된 실제 robot1_map/robot2_map 쌍에 "국소적으로 뚜렷한 코너가 사라지지만
전체적인 벽 구조/위치는 그대로인" 결함을 인위적으로 주입해서 테스트한다:

  1) corner_round: 모폴로지 opening+closing으로 벽의 90도 코너를 둥글게 뭉갠다.
     -> 국소적으로 보면 어디나 곡률이 비슷해 보이게 되어 ORB 디스크립터가 서로 헷갈리기
        시작하지만(코너 자체가 없어짐), 전체 벽 실루엣의 위치/모양은 원본과 큰 차이가 없다.
     실측 결과(커널 크기 5~33 전부): ORB는 raw/preprocess 둘 다 "ok=True"를 반환하면서도
     residual_scale이 0.0005~0.0006까지 무너져 이동 오차가 수십만~100만 cm대로 폭발하는
     "확신에 찬 오답"을 낸다(반복 구조 앨리어싱과 같은 부류의 문제). 반면 register_correlation()은
     같은 입력에서 correlation_score 0.45~0.52, 이동 오차 ~5.76cm, 회전 오차 ~0.2deg로 사실상
     정답을 낸다 — "코너는 없어졌지만 전체 형태는 남아있는" 상황에서 상관관계가 실제로 유용함을
     보여주는 핵심 사례.

  2) heavy_erode: 기존 wall_thickness_erode 프리셋(커널 최대 7)보다 훨씬 큰 커널(7~45)로
     벽을 깎아서, 진짜로 매칭에 쓸 OCCUPIED 픽셀 자체가 부족해지는 상황을 만든다.
     실측 결과: ORB는 커널 37~45 부근에서 "매칭 부족"으로 실패하기 시작하지만, 이때
     register_correlation() 역시 correlation_score가 0.09~0.33로 낮고 이동 오차도 1000cm+로
     같이 나빠진다 -> 상관관계가 "코너가 없어도 전체 형태만 있으면" 도와주는 것이지,
     "맞춰볼 형태 자체가 거의 안 남은" 상황까지 구해주지는 못한다는 한계를 보여주는 사례.

register_maps(preprocess="auto")는 이제 두 ORB 시도(raw/preprocess)가 모두 "신뢰 불가"
(ok=False 이거나 residual_scale이 [0.7, 1.3] 밖)일 때만 register_correlation()을 폴백으로
시도하고, 그 correlation_score도 0.4 이상일 때만 채택한다 (registration_core.py 참고).
"""

import json
import csv

import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

from map_utils import RobotMap, OCCUPIED, UNKNOWN, FREE
from map_noise import wall_thickness_shift
from registration_core import register_maps, _register_maps_once, wall_iou_common_area, make_overlay_image
from registration_correlation import register_correlation

_KO_FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
fm.fontManager.addfont(_KO_FONT_PATH)
plt.rcParams["font.family"] = fm.FontProperties(fname=_KO_FONT_PATH).get_name()
plt.rcParams["axes.unicode_minus"] = False


def corner_round(img, kernel_size):
    """모폴로지 opening 후 closing으로 벽의 뾰족한 90도 코너를 둥글게 뭉갠다.
    (wall_thickness_shift와 달리 벽을 전체적으로 굵게/얇게 만드는 게 아니라, 코너의
    "각짐"만 없애는 것이 목적이라 opening+closing 조합을 쓴다.)"""
    occ = (img == OCCUPIED).astype(np.uint8) * 255
    known = img != UNKNOWN
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    occ2 = cv2.morphologyEx(occ, cv2.MORPH_OPEN, kernel)
    occ2 = cv2.morphologyEx(occ2, cv2.MORPH_CLOSE, kernel)
    out = img.copy()
    newly_occ = (occ2 > 0) & known
    newly_free = (occ > 0) & (occ2 == 0) & known
    out[newly_occ] = OCCUPIED
    out[newly_free] = FREE
    return out


def try_all(map1, map2, gt):
    """ORB raw/preprocess, register_maps(auto)(=폴백 포함), register_correlation() 단독을
    전부 돌려서 결과를 dict로 모은다."""
    theta_true, tx_true, ty_true = gt["theta_deg"], gt["tx"], gt["ty"]

    def errs(res):
        rot = float(abs(res["theta_deg"] - theta_true))
        trans = float(np.hypot(res["tx"] - tx_true, res["ty"] - ty_true) * 100)
        return rot, trans

    out = {}
    res_raw = _register_maps_once(map1, map2, 0.8, 3.0, 4000, 5, preprocess=False)
    out["orb_raw"] = {"ok": res_raw["ok"], "reason": res_raw.get("reason"),
                       "residual_scale": res_raw.get("residual_scale")}
    if res_raw["ok"]:
        out["orb_raw"]["rot_err"], out["orb_raw"]["trans_err"] = errs(res_raw)

    res_pre = _register_maps_once(map1, map2, 0.8, 3.0, 4000, 5, preprocess=True)
    out["orb_pre"] = {"ok": res_pre["ok"], "reason": res_pre.get("reason"),
                       "residual_scale": res_pre.get("residual_scale")}
    if res_pre["ok"]:
        out["orb_pre"]["rot_err"], out["orb_pre"]["trans_err"] = errs(res_pre)

    res_corr = register_correlation(map1, map2)
    out["correlation"] = {"ok": res_corr["ok"], "reason": res_corr.get("reason"),
                           "correlation_score": res_corr.get("correlation_score")}
    if res_corr["ok"]:
        out["correlation"]["rot_err"], out["correlation"]["trans_err"] = errs(res_corr)

    res_auto = register_maps(map1, map2)
    out["auto"] = {"ok": res_auto["ok"], "reason": res_auto.get("reason"),
                    "method": res_auto.get("method", "ORB"),
                    "preprocess_used": res_auto.get("preprocess_used")}
    if res_auto["ok"]:
        out["auto"]["rot_err"], out["auto"]["trans_err"] = errs(res_auto)

    return out, res_raw, res_pre, res_corr, res_auto


def main():
    map1 = RobotMap.load("robot1_map.yaml")
    map2_clean = RobotMap.load("robot2_map.yaml")
    with open("ground_truth_transform.json") as f:
        gt = json.load(f)

    rows = []

    # --- 시나리오 1: corner_round (코너가 사라지지만 전체 형태는 남는 경우) ---
    print("=" * 70)
    print("시나리오 1: corner_round (코너 뭉개기) -- 상관관계가 이겨야 하는 사례")
    print("=" * 70)
    corner_kernels = [5, 9, 13, 17, 21, 25, 29, 33]
    corner_results = {}
    for k in corner_kernels:
        img2 = corner_round(map2_clean.image, k)
        map2 = RobotMap(image=img2, resolution=map2_clean.resolution, origin=map2_clean.origin,
                         negate=map2_clean.negate, occupied_thresh=map2_clean.occupied_thresh,
                         free_thresh=map2_clean.free_thresh, name=f"robot2_corner_round_{k}")
        results, res_raw, res_pre, res_corr, res_auto = try_all(map1, map2, gt)
        corner_results[k] = (results, res_raw, res_pre, res_corr, res_auto, map2)

        def fmt(tag):
            r = results[tag]
            if not r["ok"]:
                return f"실패({r.get('reason')})"
            extra = f" rs={r['residual_scale']:.4f}" if "residual_scale" in r and r["residual_scale"] is not None else ""
            extra += f" score={r['correlation_score']:.3f}" if "correlation_score" in r and r["correlation_score"] is not None else ""
            return f"rot={r['rot_err']:.3f}deg trans={r['trans_err']:.1f}cm{extra}"

        print(f"[corner_round k={k:2d}] ORB_raw: {fmt('orb_raw')} | ORB_pre: {fmt('orb_pre')} | "
              f"correlation: {fmt('correlation')} | auto(method={results['auto'].get('method')}): {fmt('auto')}")

        for tag in ("orb_raw", "orb_pre", "correlation", "auto"):
            r = results[tag]
            rows.append({"scenario": "corner_round", "kernel": k, "method": tag,
                         "ok": r["ok"], "rot_err_deg": r.get("rot_err"), "trans_err_cm": r.get("trans_err"),
                         "residual_scale": r.get("residual_scale"), "correlation_score": r.get("correlation_score"),
                         "reason": r.get("reason")})

    # --- 시나리오 2: heavy_erode (occupied 픽셀 자체가 부족해지는 경우 -- 상관관계의 한계) ---
    print()
    print("=" * 70)
    print("시나리오 2: heavy_erode (벽 두께를 극단적으로 깎기) -- 상관관계도 한계에 부딪히는 사례")
    print("=" * 70)
    erode_kernels = [7, 15, 23, 31, 37, 41, 45]
    erode_results = {}
    for k in erode_kernels:
        img2 = wall_thickness_shift(map2_clean.image, kernel_size=k, mode="erode")
        map2 = RobotMap(image=img2, resolution=map2_clean.resolution, origin=map2_clean.origin,
                         negate=map2_clean.negate, occupied_thresh=map2_clean.occupied_thresh,
                         free_thresh=map2_clean.free_thresh, name=f"robot2_heavy_erode_{k}")
        results, res_raw, res_pre, res_corr, res_auto = try_all(map1, map2, gt)
        erode_results[k] = (results, res_raw, res_pre, res_corr, res_auto, map2)

        def fmt(tag):
            r = results[tag]
            if not r["ok"]:
                return f"실패({r.get('reason')})"
            extra = f" rs={r['residual_scale']:.4f}" if "residual_scale" in r and r["residual_scale"] is not None else ""
            extra += f" score={r['correlation_score']:.3f}" if "correlation_score" in r and r["correlation_score"] is not None else ""
            return f"rot={r['rot_err']:.3f}deg trans={r['trans_err']:.1f}cm{extra}"

        print(f"[heavy_erode k={k:2d}] ORB_raw: {fmt('orb_raw')} | ORB_pre: {fmt('orb_pre')} | "
              f"correlation: {fmt('correlation')} | auto(method={results['auto'].get('method')}): {fmt('auto')}")

        for tag in ("orb_raw", "orb_pre", "correlation", "auto"):
            r = results[tag]
            rows.append({"scenario": "heavy_erode", "kernel": k, "method": tag,
                         "ok": r["ok"], "rot_err_deg": r.get("rot_err"), "trans_err_cm": r.get("trans_err"),
                         "residual_scale": r.get("residual_scale"), "correlation_score": r.get("correlation_score"),
                         "reason": r.get("reason")})

    # --- CSV/JSON 저장 ---
    with open("correlation_registration_results.csv", "w", newline="", encoding="utf-8-sig") as f:
        fieldnames = ["scenario", "kernel", "method", "ok", "rot_err_deg", "trans_err_cm",
                      "residual_scale", "correlation_score", "reason"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with open("correlation_registration_results.json", "w") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    print("\n저장: correlation_registration_results.csv/json")

    # --- 대표 사례 시각화: corner_round k=17 ---
    k_demo = 17
    results, res_raw, res_pre, res_corr, res_auto, map2_demo = corner_results[k_demo]
    cv2.imwrite(f"corner_round_k{k_demo}_map2_preview.png", map2_demo.image)

    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    axes[0, 0].imshow(map1.image, cmap="gray")
    axes[0, 0].set_title("robot1_map (원본)")
    axes[0, 0].axis("off")
    axes[0, 1].imshow(map2_demo.image, cmap="gray")
    axes[0, 1].set_title(f"robot2_map + corner_round(k={k_demo})\n(코너가 둥글게 뭉개짐)")
    axes[0, 1].axis("off")

    mask1 = res_corr["mask1"]
    mask2 = res_corr["mask2_resized"]
    axes[1, 0].imshow(mask1, cmap="gray")
    axes[1, 0].set_title("OCCUPIED 마스크 (map1)")
    axes[1, 0].axis("off")
    axes[1, 1].imshow(mask2, cmap="gray")
    axes[1, 1].set_title("OCCUPIED 마스크 (map2, corner_round 후)")
    axes[1, 1].axis("off")
    fig.suptitle(f"corner_round(k={k_demo}): ORB는 확신에 찬 오답, 상관관계는 정답\n"
                 f"ORB_raw rot_err={results['orb_raw'].get('rot_err', float('nan')):.1f}deg "
                 f"trans_err={results['orb_raw'].get('trans_err', float('nan')):.0f}cm "
                 f"(residual_scale={results['orb_raw'].get('residual_scale')}) | "
                 f"correlation rot_err={results['correlation'].get('rot_err', float('nan')):.2f}deg "
                 f"trans_err={results['correlation'].get('trans_err', float('nan')):.1f}cm "
                 f"(score={results['correlation'].get('correlation_score'):.3f})", fontsize=11)
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig(f"corner_round_k{k_demo}_comparison.png", dpi=120)
    print(f"저장: corner_round_k{k_demo}_comparison.png")

    if res_auto["ok"] and res_auto.get("method") == "correlation":
        iou, c1, c2 = wall_iou_common_area(map1, map2_demo, res_auto["F_estimated"])
        if c1 is not None:
            overlay = make_overlay_image(c1, c2)
            cv2.imwrite(f"corner_round_k{k_demo}_overlay_auto_correlation.png", overlay)
            print(f"저장: corner_round_k{k_demo}_overlay_auto_correlation.png (wall_iou={iou:.3f})")

    # --- 요약 차트: kernel별 이동 오차 비교 (corner_round 시나리오) ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (scenario, kernels, results_dict) in zip(
            axes, [("corner_round", corner_kernels, corner_results), ("heavy_erode", erode_kernels, erode_results)]):
        for tag, color, label in [("orb_raw", "#c0392b", "ORB raw"), ("orb_pre", "#f0a500", "ORB preprocess"),
                                   ("correlation", "#2a78d6", "correlation")]:
            xs, ys = [], []
            for k in kernels:
                r = results_dict[k][0][tag]
                xs.append(k)
                ys.append(min(r.get("trans_err", 1e6), 2000) if r["ok"] else 2000)
            ax.plot(xs, ys, marker="o", color=color, label=label)
        ax.set_xlabel("kernel size")
        ax.set_ylabel("이동 오차 (cm, 2000cm에서 절단)")
        ax.set_title(scenario)
        ax.legend(fontsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("corner_round: 상관관계가 ORB의 확신에 찬 오답을 구제  /  heavy_erode: 둘 다 한계에 부딪힘",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig("correlation_vs_orb_summary_chart.png", dpi=140)
    print("저장: correlation_vs_orb_summary_chart.png")


if __name__ == "__main__":
    main()
