"""
map_noise.py

occupancy grid 맵 이미지에 "실제 SLAM 맵에서 흔히 발생하는" 여러 종류의 노이즈/불일치를
주입하는 함수 모음. 두 로봇이 같은 공간을 매핑해도 완전히 똑같은 픽셀이 나오지 않는
현실적인 이유들을 흉내낸다.

- gaussian_pixel_noise : 센서/양자화 노이즈 (그레이스케일 값에 잡음)
- salt_pepper_noise    : LIDAR 스퓨리어스 반사/드롭아웃 (점 단위로 값이 튐)
- wall_thickness_shift : 서로 다른 센서 각해상도/설정으로 벽 두께가 달라 보임
- missing_obstacles    : 매핑 시점 차이로 가구/장애물이 한쪽 맵에만 없음 (치워짐)
- extra_obstacles      : 매핑 시점 차이로 한쪽 맵에만 동적 장애물이 있음 (사람/박스 등)
- elastic_warp         : 누적 SLAM 드리프트로 인한 미세한 비선형(non-rigid) 뒤틀림
"""

import zlib

import numpy as np
import cv2

from map_utils import FREE, OCCUPIED, UNKNOWN


def noise_seed(base_seed, noise_type, level):
    """(noise_type, level) 조합에 대해 프로세스와 무관하게 항상 같은 시드를 만든다.

    파이썬 내장 hash()는 문자열에 대해 프로세스마다 랜덤한 값을 주므로(hash randomization),
    스크립트를 다시 실행할 때마다 "같은 노이즈"가 실제로는 다른 난수로 생성되는 문제가 있었다.
    zlib.crc32는 결정적(deterministic)이라 이 문제가 없다.
    """
    key = f"{noise_type}_{level}".encode("utf-8")
    return base_seed + (zlib.crc32(key) % 10000)


def gaussian_pixel_noise(img, sigma, rng):
    noisy = img.astype(np.int16) + rng.normal(0, sigma, img.shape).astype(np.int16)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def salt_pepper_noise(img, amount, rng, occupied_mask=None, known_mask=None):
    """amount: 전체 '탐색된' 픽셀 중 값이 뒤집힐 비율"""
    out = img.copy()
    if known_mask is None:
        known_mask = img != UNKNOWN
    idx = np.argwhere(known_mask)
    n = int(len(idx) * amount)
    if n == 0:
        return out
    chosen = idx[rng.choice(len(idx), size=n, replace=False)]
    for (y, x) in chosen:
        # free -> occupied(스퓨리어스 반사) 또는 occupied -> free(드롭아웃)
        out[y, x] = OCCUPIED if out[y, x] == FREE else FREE
    return out


def wall_thickness_shift(img, kernel_size, mode="dilate"):
    occ = (img == OCCUPIED).astype(np.uint8) * 255
    known = img != UNKNOWN
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    if mode == "dilate":
        occ2 = cv2.dilate(occ, kernel)
    else:
        occ2 = cv2.erode(occ, kernel)
    out = img.copy()
    out[(occ2 > 0) & known] = OCCUPIED
    if mode == "erode":
        # erode로 벽이 얇아진 자리는 free로 되돌림
        newly_free = (occ > 0) & (occ2 == 0)
        out[newly_free] = FREE
    return out


def _find_obstacle_blobs(img, min_area=60):
    occ = (img == OCCUPIED).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(occ, connectivity=8)
    blobs = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            blobs.append((labels == i))
    return blobs


def missing_obstacles(img, drop_fraction, rng, min_area=60):
    out = img.copy()
    blobs = _find_obstacle_blobs(img, min_area)
    if not blobs:
        return out
    n_drop = max(1, int(len(blobs) * drop_fraction))
    chosen = rng.choice(len(blobs), size=min(n_drop, len(blobs)), replace=False)
    for i in chosen:
        out[blobs[i]] = FREE
    return out


def extra_obstacles(img, n_extra, rng, size_range=(8, 26)):
    out = img.copy()
    free_idx = np.argwhere((img == FREE))
    if len(free_idx) == 0:
        return out
    h, w = img.shape
    for _ in range(n_extra):
        cy, cx = free_idx[rng.integers(0, len(free_idx))]
        s = rng.integers(size_range[0], size_range[1])
        shape = rng.choice(["rect", "circle"])
        x0, y0 = max(0, cx - s // 2), max(0, cy - s // 2)
        x1, y1 = min(w, cx + s // 2), min(h, cy + s // 2)
        if shape == "rect":
            cv2.rectangle(out, (x0, y0), (x1, y1), OCCUPIED, -1)
        else:
            cv2.circle(out, (int(cx), int(cy)), s // 2, OCCUPIED, -1)
    return out


def probabilistic_haze(img, gray_fraction, gray_band, blob_smoothness, halo_width, rng,
                        speckle_fraction=0.0, speckle_band=None):
    """실제 ROS2 slam_toolbox / TurtleBot4 SLAM 맵(rviz2로 봤을 때 nav2 occupancy grid
    특유의 모습)을 흉내낸다.

    지금까지의 다른 노이즈들은 전부 "원래 깨끗한 3-value(0/205/254) 맵"에 픽셀 단위
    잡음이나 형태 변화를 얹는 것이었다. 하지만 사용자가 실제 로봇으로 SLAM을 돌려보니,
    맵 자체가 애초에 깨끗한 3값이 아니라 셀별 점유확률 추정치가 완전히 수렴하지 않은
    "회색 지대"가 낀 상태로 나온다고 확인됐다 — rviz2에서 보이는 전형적인 모습대로,
    매끈한 회색 덩어리뿐 아니라 벽 경계와 탐색 경계 주변에 **점박이(speckle)처럼
    오돌토돌한 회색**도 함께 낀다. 이 노이즈는 그 둘을 함께 재현한다.

    1) 저주파(blob 형태) 랜덤 필드로 free 공간 일부를 "아직 확률이 애매하게 수렴한" 회색
       영역으로 바꾼다 (gray_fraction 비율만큼, gray_band 범위의 회색값).
    2) 장애물 경계 주변에 halo(점진적 불확실성 링)를 추가한다 — 실제 SLAM에서는 벽
       경계가 딱 끊기지 않고 바깥으로 갈수록 free에 가까워지는 회색 그라디언트로 흐려진다.
    3) speckle_fraction > 0 이면, free 셀 하나하나를 독립적으로(공간 상관 없이) 확률적으로
       회색으로 튀긴다 — 매끈한 blob과 달리 이웃 픽셀과 값 차이가 크게 나는 "점"들이라
       ORB 같은 코너 검출기 입장에서는 진짜 코너처럼 보이는 가짜 특징점을 대량으로
       만들어낸다. 각 점이 지도 경계와 이어지지 않는 아주 작은 고립 섬이라는 점이
       핵심 — 그래서 뒤에서 소개할 전처리(despeckle_occupancy)로 구분/제거할 수 있다.
    """
    out = img.astype(np.float64)
    h, w = img.shape

    field = rng.normal(0, 1, (h, w)).astype(np.float32)
    k = int(blob_smoothness) | 1
    field = cv2.GaussianBlur(field, (k, k), 0)
    field = (field - field.min()) / (field.max() - field.min() + 1e-9)

    free_mask = (img == FREE)
    if free_mask.any() and gray_fraction > 0:
        thresh = np.quantile(field[free_mask], 1.0 - gray_fraction)
        haze_mask = (field >= thresh) & free_mask
        lo, hi = gray_band
        out[haze_mask] = rng.uniform(lo, hi, size=int(haze_mask.sum()))

    # halo 값은 "확신에 찬 OCCUPIED"(0)까지 내려가지 않고, occupied_thresh/free_thresh
    # 사이의 진짜 애매한 구간(대략 90~205)에만 머물도록 만든다 — 실제 SLAM 확률맵도
    # 벽 경계 근처가 아직 수렴 안 된 애매한 값일 뿐, 노이즈 때문에 없던 장애물이
    # 새로 확신에 차서 생기는 것은 아니기 때문이다.
    occ = (img == OCCUPIED).astype(np.uint8)
    known = img != UNKNOWN
    dist = cv2.distanceTransform(1 - occ, cv2.DIST_L2, 5)
    halo_mask = (dist > 0) & (dist <= halo_width) & known & (img == FREE)
    t = np.clip(dist / halo_width, 0, 1)
    halo_val = 95.0 + t * (200.0 - 95.0)
    out[halo_mask] = halo_val[halo_mask]

    if speckle_fraction > 0:
        lo, hi = speckle_band if speckle_band is not None else gray_band
        free_idx = np.argwhere(free_mask)
        n = int(len(free_idx) * speckle_fraction)
        if n > 0:
            chosen = free_idx[rng.choice(len(free_idx), size=n, replace=False)]
            vals = rng.uniform(lo, hi, size=n)
            out[chosen[:, 0], chosen[:, 1]] = vals

    return np.clip(out, 0, 255).astype(np.uint8)


def elastic_warp(img, amplitude_px, smoothness, rng, border_value=UNKNOWN):
    """저주파 랜덤 변위장으로 이미지를 살짝 비선형적으로 뒤튼다 (SLAM 누적 드리프트 흉내)."""
    h, w = img.shape
    dx = rng.normal(0, 1, (h, w)).astype(np.float32)
    dy = rng.normal(0, 1, (h, w)).astype(np.float32)
    k = int(smoothness) | 1  # 홀수로
    dx = cv2.GaussianBlur(dx, (k, k), 0)
    dy = cv2.GaussianBlur(dy, (k, k), 0)
    # 정규화 후 원하는 진폭으로 스케일
    dx = dx / (np.abs(dx).max() + 1e-6) * amplitude_px
    dy = dy / (np.abs(dy).max() + 1e-6) * amplitude_px

    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_x = grid_x + dx
    map_y = grid_y + dy
    out = cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_NEAREST,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=int(border_value))
    return out


# --- 강도(레벨) 프리셋 ---
NOISE_PRESETS = {
    "gaussian": {
        "약": dict(sigma=8),
        "중": dict(sigma=18),
        "강": dict(sigma=35),
    },
    "salt_pepper": {
        "약": dict(amount=0.001),
        "중": dict(amount=0.004),
        "강": dict(amount=0.012),
    },
    "wall_thickness_dilate": {
        "약": dict(kernel_size=3, mode="dilate"),
        "중": dict(kernel_size=5, mode="dilate"),
        "강": dict(kernel_size=9, mode="dilate"),
    },
    "wall_thickness_erode": {
        "약": dict(kernel_size=3, mode="erode"),
        "중": dict(kernel_size=5, mode="erode"),
        "강": dict(kernel_size=7, mode="erode"),
    },
    "missing_obstacles": {
        "약": dict(drop_fraction=0.15),
        "중": dict(drop_fraction=0.35),
        "강": dict(drop_fraction=0.6),
    },
    "extra_obstacles": {
        "약": dict(n_extra=2),
        "중": dict(n_extra=5),
        "강": dict(n_extra=10),
    },
    "elastic_warp": {
        "약": dict(amplitude_px=1.0, smoothness=41),
        "중": dict(amplitude_px=2.5, smoothness=31),
        "강": dict(amplitude_px=5.0, smoothness=21),
    },
    "probabilistic_haze": {
        # gray_band는 항상 occupied_thresh(~89)/free_thresh(~205) 사이의 "진짜 애매한"
        # 구간 안에만 머물게 잡는다 — 이 노이즈는 확신에 찬 값을 뒤집는 게 아니라,
        # 점유확률이 아직 수렴하지 않은 상태를 흉내내는 것이기 때문.
        "약": dict(gray_fraction=0.08, gray_band=(150, 200), blob_smoothness=25, halo_width=2.0,
                  speckle_fraction=0.02, speckle_band=(110, 205)),
        "중": dict(gray_fraction=0.18, gray_band=(120, 200), blob_smoothness=35, halo_width=3.5,
                  speckle_fraction=0.06, speckle_band=(100, 205)),
        "강": dict(gray_fraction=0.32, gray_band=(95, 200), blob_smoothness=45, halo_width=5.0,
                  speckle_fraction=0.14, speckle_band=(95, 205)),
    },
}


def apply_noise(img, noise_type, level, rng):
    params = NOISE_PRESETS[noise_type][level]
    if noise_type == "gaussian":
        return gaussian_pixel_noise(img, rng=rng, **params)
    if noise_type == "salt_pepper":
        return salt_pepper_noise(img, rng=rng, **params)
    if noise_type in ("wall_thickness_dilate", "wall_thickness_erode"):
        return wall_thickness_shift(img, **params)
    if noise_type == "missing_obstacles":
        return missing_obstacles(img, rng=rng, **params)
    if noise_type == "extra_obstacles":
        return extra_obstacles(img, rng=rng, **params)
    if noise_type == "elastic_warp":
        return elastic_warp(img, rng=rng, **params)
    if noise_type == "probabilistic_haze":
        return probabilistic_haze(img, rng=rng, **params)
    raise ValueError(noise_type)
