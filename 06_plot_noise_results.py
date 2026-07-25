"""
06_plot_noise_results.py

05번 스크립트의 결과(noise_robustness_results.json)를 막대그래프로 시각화한다.
- 3개 패널(회전 오차, 이동 오차, 벽 IoU)을 세로로 배치 (측정 단위가 서로 달라 이중 축 대신 분리)
- 노이즈 종류를 x축 카테고리로, 강도(약/중/강)를 순차(sequential) 블루 톤 3단계로 표현
- 완전히 발산(정합 실패)한 경우는 막대 대신 빨간 해치 + "발산" 라벨로 별도 표시
- baseline(노이즈 없음) 값은 기준선으로 표시
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.font_manager as fm

_KO_FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
fm.fontManager.addfont(_KO_FONT_PATH)
plt.rcParams["font.family"] = fm.FontProperties(fname=_KO_FONT_PATH).get_name()
plt.rcParams["axes.unicode_minus"] = False

with open("noise_robustness_results.json") as f:
    rows = json.load(f)

by_key = {(r["noise_type"], r["level"]): r for r in rows}
baseline = by_key[("baseline", "-")]

NOISE_ORDER = [
    "gaussian", "salt_pepper", "wall_thickness_dilate", "wall_thickness_erode",
    "missing_obstacles", "extra_obstacles", "elastic_warp",
]
NOISE_LABELS = {
    "gaussian": "가우시안\n(센서 잡음)",
    "salt_pepper": "소금-후추\n(스퓨리어스)",
    "wall_thickness_dilate": "벽 두꺼워짐",
    "wall_thickness_erode": "벽 얇아짐",
    "missing_obstacles": "가구 누락",
    "extra_obstacles": "가구 추가",
    "elastic_warp": "탄성 왜곡\n(SLAM 드리프트)",
}
LEVELS = ["약", "중", "강"]
LEVEL_COLORS = {"약": "#86b6ef", "중": "#2a78d6", "강": "#104281"}  # sequential blue, light->dark
DIVERGED_COLOR = "#d03b3b"  # status critical red — 발산(전체 실패) 표시 전용
BASELINE_COLOR = "#52514e"  # text-secondary 톤의 기준선

metrics = [
    ("rot_err_deg", "회전 오차 (deg)", None),
    ("trans_err_cm", "이동 오차 (cm)", 40),   # 40cm 넘는 값은 발산으로 간주해 잘라서 표시
    ("wall_iou", "공통영역 벽 IoU (1.0=완벽)", None),
]

fig, axes = plt.subplots(3, 1, figsize=(11, 12))
fig.patch.set_facecolor("#fcfcfb")

n_groups = len(NOISE_ORDER)
bar_w = 0.24
x = np.arange(n_groups)

for ax, (key, ylabel, cap) in zip(axes, metrics):
    ax.set_facecolor("#fcfcfb")
    for li, level in enumerate(LEVELS):
        heights = []
        diverged_flags = []
        for noise_type in NOISE_ORDER:
            r = by_key.get((noise_type, level))
            val = r[key] if r and r.get("ok") else None
            is_div = bool(r and r.get("diverged"))
            if val is None:
                heights.append(0)
                diverged_flags.append(True)
            elif cap is not None and val > cap:
                heights.append(cap)
                diverged_flags.append(True)
            else:
                heights.append(val)
                diverged_flags.append(is_div)
        xpos = x + (li - 1) * bar_w
        colors = [DIVERGED_COLOR if d else LEVEL_COLORS[level] for d in diverged_flags]
        bars = ax.bar(xpos, heights, width=bar_w * 0.92, color=colors,
                       edgecolor="#fcfcfb", linewidth=1.2, zorder=3)
        for xp, h, d in zip(xpos, heights, diverged_flags):
            if d:
                ax.text(xp, h + (0.02 * (cap or max(1, ax.get_ylim()[1]))), "발산",
                         ha="center", va="bottom", fontsize=8, color=DIVERGED_COLOR, zorder=4)

    base_val = baseline[key]
    ax.axhline(base_val, color=BASELINE_COLOR, linestyle="--", linewidth=1.2, zorder=2)
    ax.text(0.01, 0.95, f"기준값(노이즈 없음) = {base_val:.3f}",
            transform=ax.transAxes, fontsize=8, color=BASELINE_COLOR, va="top", ha="left")

    ax.set_xticks(x)
    ax.set_xticklabels([NOISE_LABELS[n] for n in NOISE_ORDER], fontsize=9)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#c9c8c2")
    ax.spines["bottom"].set_color("#c9c8c2")
    ax.tick_params(colors="#52514e")
    ax.grid(axis="y", color="#e7e6e1", linewidth=0.8, zorder=0)
    if key == "wall_iou":
        ax.set_ylim(0, 1.05)

legend_handles = [mpatches.Patch(color=LEVEL_COLORS[l], label=f"강도: {l}") for l in LEVELS]
legend_handles.append(mpatches.Patch(color=DIVERGED_COLOR, label="발산(정합 실패 / 40cm 초과 절단)"))
fig.legend(handles=legend_handles, loc="upper center", ncol=4, frameon=False,
           bbox_to_anchor=(0.5, 1.0), fontsize=10)

fig.suptitle("로봇2 맵에 노이즈 주입 → 로봇1과 정합했을 때의 정확도 변화", fontsize=13, y=1.04)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig("noise_robustness_chart.png", dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight")
print("저장: noise_robustness_chart.png")
