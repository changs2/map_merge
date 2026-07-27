"""
manual_map_alignment_tool.py

manual_map_alignment_tool.html(브라우저용, robot1 vs robot3 고정)의 파이썬/matplotlib 버전.
자동 정합(raw / classify_despeckle / correlation) 결과가 서로 어긋나거나 못 미더울 때, 사람이
직접 오버레이를 드래그·회전해서 최종 SE(2) 변환(회전+이동)을 구하는 최후 수단 도구다.

HTML 버전과 달리 임의의 두 맵 쌍(.yaml)에 대해 그대로 쓸 수 있도록 일반화했다
(로컬 파이썬/Tk 환경이 있는 사용자 컴퓨터에서 직접 실행하는 용도 — 이 저장소의 다른
스크립트들과 마찬가지로 로컬에서 `python manual_map_alignment_tool.py`로 실행한다).

사용법:
    python manual_map_alignment_tool.py [map1_이름] [map2_이름]

    예) python manual_map_alignment_tool.py robot1_map robot3_map   (기본값, HTML 버전과 동일 쌍)
        python manual_map_alignment_tool.py robot1_map robot2_map

    <이름>.yaml / <이름>.pgm 이 현재 폴더에 있어야 한다 (RobotMap.load()와 동일한 포맷).

조작:
    - 마우스로 파란 오버레이(map2)를 드래그 -> 이동
    - 회전 슬라이더 또는 -5/-0.5/+0.5/+5 버튼 -> 회전
    - 큰 폭(50px) / 미세(1px) 이동 버튼, 초기화 버튼
    - "정답과 비교" 버튼: 이 맵 쌍의 ground truth 파일(ground_truth_transform.json 또는
      ground_truth_transforms_multi.json)이 있으면 현재 오차를 표시
    - "결과 저장" 버튼: 현재 {theta_deg, tx, ty}를 manual_alignment_result.json으로 저장
      (registration_core.py의 F_estimated와 완전히 동일한 규약 — robot1 world 좌표 ->
      robot2 world 좌표 SE(2) 변환. 자동 정합 결과 대신 그대로 써도 된다.)

회전 중심(pivot) 관련 주의사항(HTML 버전에서 겪었던 버그와 동일한 함정):
    화면에는 오버레이를 "자기 중심" 기준으로 회전시켜 보여주는 게 드래그 UX상 자연스럽지만,
    T_px = Translate * Rotate (estimateAffinePartial2D와 동일 규약)는 이미지 "원점(왼쪽 위
    모서리)" 기준 회전을 가정한다. 이 둘은 회전각이 0이 아니면 서로 다른 변환이라, 그대로
    쓰면 화면에서는 딱 맞아 보여도 계산된 tx/ty가 어긋난다. 그래서 compute_result()에서
    "중심 기준 회전 후의 원점 위치"(eff_top_left = center - R(theta) @ C)를 먼저 구해서 보정한다
    — manual_map_alignment_tool.html의 3차 버그 수정과 동일한 방법.
"""

import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use(matplotlib.get_backend())  # 사용자 환경의 기본 GUI 백엔드 사용 (TkAgg/Qt5Agg 등)
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from matplotlib.transforms import Affine2D
import cv2

from map_utils import (RobotMap, mat_translate, mat_rotate, mat_scale, decompose_se2)

try:
    import matplotlib.font_manager as fm
    _KO_FONT_CANDIDATES = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",  # Linux
        r"C:\Windows\Fonts\malgun.ttf",  # Windows (맑은 고딕)
        "/System/Library/Fonts/AppleSDGothicNeo.ttc",  # macOS
    ]
    for _ko_font_path in _KO_FONT_CANDIDATES:
        if os.path.exists(_ko_font_path):
            fm.fontManager.addfont(_ko_font_path)
            plt.rcParams["font.family"] = fm.FontProperties(fname=_ko_font_path).get_name()
            plt.rcParams["axes.unicode_minus"] = False
            break
except Exception:
    pass  # 한글 폰트가 없는 환경이면 기본 폰트로 표시됨


def find_ground_truth(name1, name2):
    """이 맵 쌍에 대한 ground truth가 있으면 (theta_deg, tx, ty)를 반환, 없으면 None.
    기존 테스트 스크립트들이 쓰는 두 종류의 GT 파일 포맷을 그대로 따른다."""
    n1 = os.path.splitext(os.path.basename(name1))[0].replace("_map", "")
    n2 = os.path.splitext(os.path.basename(name2))[0].replace("_map", "")

    if n1 == "robot1" and n2 == "robot2" and os.path.exists("ground_truth_transform.json"):
        with open("ground_truth_transform.json") as f:
            gt = json.load(f)
        return gt["theta_deg"], gt["tx"], gt["ty"]

    if n1 == "robot1" and os.path.exists("ground_truth_transforms_multi.json"):
        with open("ground_truth_transforms_multi.json") as f:
            gt_multi = json.load(f)
        if n2 in gt_multi:
            gt = gt_multi[n2]
            return gt["theta_deg"], gt["tx"], gt["ty"]

    return None


def make_overlay_rgba(img, base_alpha=0.85, color=(37, 99, 235)):
    """map2(그레이스케일, OCCUPIED=0/FREE=254/UNKNOWN=205)를 반투명 파란색 RGBA로 변환.
    OCCUPIED에 가까울수록 진하게, FREE에 가까울수록 투명하게(HTML 버전의 파란 오버레이 느낌)."""
    h, w = img.shape
    alpha = np.clip((255.0 - img.astype(np.float64)) / 255.0, 0.0, 1.0) * base_alpha
    rgba = np.zeros((h, w, 4), dtype=np.float64)
    rgba[..., 0] = color[0] / 255.0
    rgba[..., 1] = color[1] / 255.0
    rgba[..., 2] = color[2] / 255.0
    rgba[..., 3] = alpha
    return rgba


def main():
    name1 = sys.argv[1] if len(sys.argv) > 1 else "robot1_map"
    name2 = sys.argv[2] if len(sys.argv) > 2 else "robot3_map"

    yaml1 = name1 if name1.endswith(".yaml") else name1 + ".yaml"
    yaml2 = name2 if name2.endswith(".yaml") else name2 + ".yaml"

    map1 = RobotMap.load(yaml1)
    map2 = RobotMap.load(yaml2)

    scale_factor = map2.resolution / map1.resolution
    overlay_img = cv2.resize(map2.image, None, fx=scale_factor, fy=scale_factor,
                              interpolation=cv2.INTER_NEAREST)
    ov_h, ov_w = overlay_img.shape
    overlay_rgba = make_overlay_rgba(overlay_img)

    gt = find_ground_truth(name1, name2)

    # --- 상태: 오버레이 "중심"의 map1 픽셀 좌표 + 회전각(도) ---
    state = {
        "cx": map1.width / 2.0,
        "cy": map1.height / 2.0,
        "rot_deg": 0.0,
    }

    def compute_result():
        """HTML 버전의 computeResult()와 완전히 동일한 규약/공식.
        state.cx,cy = 화면에 보이는 오버레이의 실제 중심(자기 중심 회전 기준).
        T_px는 registration_core.py/estimateAffinePartial2D와 같은 "원점 기준 회전 후 이동"
        모델이므로, 먼저 중심 기준 회전을 그 모델의 top-left 위치로 환산해줘야 한다:
            eff_top_left = center - R(theta) @ C   (C = 오버레이 중심, 오버레이 자신의 픽셀 단위)
        """
        theta_rad = np.radians(state["rot_deg"])
        cos_t, sin_t = np.cos(theta_rad), np.sin(theta_rad)
        Cx, Cy = ov_w / 2.0, ov_h / 2.0
        RCx = cos_t * Cx - sin_t * Cy
        RCy = sin_t * Cx + cos_t * Cy
        eff_x = state["cx"] - RCx
        eff_y = state["cy"] - RCy

        T_px = mat_translate(eff_x, eff_y) @ mat_rotate(theta_rad)

        M1_world = map1.pixel_to_world_mat()
        M2_world = map2.pixel_to_world_mat()
        S = mat_scale(scale_factor)
        F = M2_world @ np.linalg.inv(S) @ np.linalg.inv(T_px) @ np.linalg.inv(M1_world)
        theta_deg, tx, ty = decompose_se2(F)
        return {"theta_deg": theta_deg, "tx": tx, "ty": ty, "F_estimated": F}

    # --- 그림/위젯 레이아웃 ---
    fig = plt.figure(figsize=(11.5, 7.2))
    fig.suptitle(f"수동 맵 정합 도구 (Python) — {os.path.splitext(os.path.basename(yaml1))[0]} "
                 f"(배경, 검정 벽) vs {os.path.splitext(os.path.basename(yaml2))[0]} (파란 오버레이)",
                 fontsize=12)

    ax = fig.add_axes([0.04, 0.08, 0.62, 0.82])
    ax.imshow(map1.image, cmap="gray", vmin=0, vmax=255, origin="upper")
    ax.set_xlim(-map1.width * 0.3, map1.width * 1.3)
    ax.set_ylim(map1.height * 1.3, -map1.height * 0.3)
    ax.set_title("마우스로 파란 오버레이를 드래그해서 맞추세요 (검정 벽과 겹치면 정답)", fontsize=10)
    ax.text(0.5, 1.0366,
            f"resolution: map1={map1.resolution:.4f} m/px, map2={map2.resolution:.4f} m/px "
            f"(scale_factor = map2/map1 = {scale_factor:.4f})",
            transform=ax.transAxes, fontsize=8.5, color="#666", ha="center", va="bottom")
    ax.set_xticks([]); ax.set_yticks([])

    overlay_extent = [-ov_w / 2.0, ov_w / 2.0, ov_h / 2.0, -ov_h / 2.0]
    overlay_im = ax.imshow(overlay_rgba, extent=overlay_extent, origin="upper", zorder=5)

    def overlay_transform():
        return Affine2D().rotate_deg(state["rot_deg"]).translate(state["cx"], state["cy"]) + ax.transData

    overlay_im.set_transform(overlay_transform())

    # 한글 라벨(기본 폰트)과 숫자/JSON(monospace)을 분리한다 — 사용자 환경의 monospace 폰트
    # (예: Windows의 Consolas)는 한글 글리프가 없는 경우가 많아, 같은 텍스트에 한글+monospace를
    # 섞으면 한글 부분이 네모(tofu)로 깨져 보일 수 있다.
    result_label = fig.text(0.685, 0.665, "결과 (robot1 world -> robot2 world):",
                             fontsize=10, va="top")
    result_text = fig.text(0.685, 0.615, "", family="monospace", fontsize=10, va="top",
                            bbox=dict(boxstyle="round", fc="#eef2fb", ec="#cdd9f2"))
    gt_text = fig.text(0.685, 0.36, "", fontsize=9.5, va="top", color="#a33")

    gt_shown = {"on": False}

    def refresh():
        overlay_im.set_transform(overlay_transform())
        slider_val_text.set_text(f"{state['rot_deg']:.1f}°")
        res = compute_result()
        result_text.set_text(
            "{\n"
            f'  "theta_deg": {res["theta_deg"]:.3f},\n'
            f'  "tx": {res["tx"]:.4f},\n'
            f'  "ty": {res["ty"]:.4f}\n'
            "}"
        )
        if gt_shown["on"] and gt is not None:
            gt_theta, gt_tx, gt_ty = gt
            rot_err = abs(res["theta_deg"] - gt_theta)
            trans_err = float(np.hypot(res["tx"] - gt_tx, res["ty"] - gt_ty) * 100)
            gt_text.set_text(
                f"정답: theta={gt_theta:.2f}°, tx={gt_tx:.3f}, ty={gt_ty:.3f}\n"
                f"현재 오차: 회전 {rot_err:.2f}°, 이동 {trans_err:.1f}cm"
            )
        elif gt_shown["on"] and gt is None:
            gt_text.set_text("(이 맵 쌍에 대한 ground truth 파일을 찾지 못했습니다)")
        else:
            gt_text.set_text("")
        fig.canvas.draw_idle()

    # --- 드래그 ---
    drag = {"active": False, "start": None, "center_start": None}

    def on_press(event):
        if event.inaxes != ax or event.xdata is None:
            return
        drag["active"] = True
        drag["start"] = (event.xdata, event.ydata)
        drag["center_start"] = (state["cx"], state["cy"])

    def on_motion(event):
        if not drag["active"] or event.xdata is None:
            return
        dx = event.xdata - drag["start"][0]
        dy = event.ydata - drag["start"][1]
        state["cx"] = drag["center_start"][0] + dx
        state["cy"] = drag["center_start"][1] + dy
        refresh()

    def on_release(event):
        drag["active"] = False

    # --- 마우스 휠 확대/축소 (커서 위치 기준) ---
    def on_scroll(event):
        if event.inaxes != ax or event.xdata is None:
            return
        zoom_factor = 0.9 if event.button == "up" else 1.1
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        x, y = event.xdata, event.ydata
        new_xlim = (x + (xlim[0] - x) * zoom_factor, x + (xlim[1] - x) * zoom_factor)
        new_ylim = (y + (ylim[0] - y) * zoom_factor, y + (ylim[1] - y) * zoom_factor)
        ax.set_xlim(new_xlim)
        ax.set_ylim(new_ylim)
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("button_press_event", on_press)
    fig.canvas.mpl_connect("motion_notify_event", on_motion)
    fig.canvas.mpl_connect("scroll_event", on_scroll)
    fig.canvas.mpl_connect("button_release_event", on_release)

    # --- 회전 슬라이더 ---
    ax_slider = fig.add_axes([0.685, 0.90, 0.27, 0.03])
    slider = Slider(ax_slider, "회전(°)", -180.0, 180.0, valinit=0.0, valstep=0.1)
    # 기본 valtext 위치(축 오른쪽 바깥, x=1.02)는 화면/figure 오른쪽 경계에 걸쳐 잘려 보인다.
    # 단순히 위치만 옮기면 Slider 내부의 blit 배경 캐시가 옛 위치 기준으로 남아있어
    # 드래그 시 이전 숫자가 지워지지 않고 겹쳐 그려져(깨져 보임) 문제가 생긴다.
    # 그래서 기본 valtext는 아예 숨기고 별도의 텍스트로 직접 표시한다.
    slider.valtext.set_visible(False)
    slider_val_text = ax_slider.text(0.5, 0.5, "0.0°", transform=ax_slider.transAxes,
                                      fontsize=9, ha="center", va="center")

    def on_slider(val):
        state["rot_deg"] = float(val)
        refresh()

    slider.on_changed(on_slider)

    def nudge_rot(delta):
        def _cb(event):
            state["rot_deg"] = float(np.clip(state["rot_deg"] + delta, -180.0, 180.0))
            slider.set_val(state["rot_deg"])  # on_slider가 refresh()까지 호출함
        return _cb

    rot_btn_specs = [("-5°", -5.0), ("-0.5°", -0.5), ("+0.5°", 0.5), ("+5°", 5.0)]
    rot_buttons = []
    for i, (label, delta) in enumerate(rot_btn_specs):
        bax = fig.add_axes([0.685 + i * 0.068, 0.855, 0.06, 0.035])
        b = Button(bax, label)
        b.on_clicked(nudge_rot(delta))
        rot_buttons.append(b)

    # --- 이동 nudge 버튼 (큰 폭 50px + 미세 1px) ---
    def nudge_move(dx, dy):
        def _cb(event):
            state["cx"] += dx
            state["cy"] += dy
            refresh()
        return _cb

    move_buttons = []
    big_specs = [("^ 50px", 0, -50), ("v 50px", 0, 50), ("< 50px", -50, 0), ("> 50px", 50, 0)]
    for i, (label, dx, dy) in enumerate(big_specs):
        bax = fig.add_axes([0.685 + i * 0.068, 0.79, 0.06, 0.035])
        b = Button(bax, label)
        b.on_clicked(nudge_move(dx, dy))
        move_buttons.append(b)

    fine_specs = [("^ 1px", 0, -1), ("v 1px", 0, 1), ("< 1px", -1, 0), ("> 1px", 1, 0)]
    for i, (label, dx, dy) in enumerate(fine_specs):
        bax = fig.add_axes([0.685 + i * 0.068, 0.745, 0.06, 0.035])
        b = Button(bax, label)
        b.on_clicked(nudge_move(dx, dy))
        move_buttons.append(b)

    # --- 초기화 / GT 비교 / 저장 버튼 ---
    def reset_all(event):
        state["cx"] = map1.width / 2.0
        state["cy"] = map1.height / 2.0
        state["rot_deg"] = 0.0
        slider.set_val(0.0)  # -> on_slider -> refresh()

    ax_reset = fig.add_axes([0.685, 0.695, 0.27, 0.04])
    btn_reset = Button(ax_reset, "초기화")
    btn_reset.on_clicked(reset_all)

    def toggle_gt(event):
        gt_shown["on"] = not gt_shown["on"]
        refresh()

    ax_gt = fig.add_axes([0.685, 0.40, 0.27, 0.04])
    btn_gt = Button(ax_gt, "정답과 비교 (토글)")
    btn_gt.on_clicked(toggle_gt)

    def save_result(event):
        res = compute_result()
        out = {"theta_deg": res["theta_deg"], "tx": res["tx"], "ty": res["ty"]}
        with open("manual_alignment_result.json", "w") as f:
            json.dump(out, f, indent=2)
        print("저장: manual_alignment_result.json ->", out)
        try:
            import pyperclip
            pyperclip.copy(json.dumps(out, indent=2))
            print("(클립보드에도 복사됨)")
        except Exception:
            pass

    ax_save = fig.add_axes([0.685, 0.22, 0.27, 0.04])
    btn_save = Button(ax_save, "결과 저장 (manual_alignment_result.json)")
    btn_save.on_clicked(save_result)

    fig.text(0.685, 0.16,
              "결과의 theta_deg/tx/ty는\n"
              "registration_core.py의 F_estimated와\n"
              "동일한 규약(robot1 world 좌표 ->\n"
              "robot2 world 좌표 SE(2) 변환)입니다.\n"
              "자동 정합 결과가 못 미더울 때 이 값을\n"
              "그대로 F_estimated 대신 써도 됩니다.",
              fontsize=8, color="#888", va="top")

    refresh()
    plt.show()


if __name__ == "__main__":
    main()
