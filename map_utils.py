"""
map_utils.py

ROS map_server 스타일 맵(.pgm + .yaml)을 다루기 위한 공용 유틸리티.

핵심 개념
---------
각 로봇의 맵은 자신만의 "맵 프레임(map frame)"을 가진다. 이 프레임은
yaml의 `resolution`(m/px)과 `origin`([x, y, yaw]) 으로 정의된다.

ROS 표준 규약:
- 이미지의 각 픽셀 (px, py) 는 px가 열(col, 왼쪽이 0), py가 행(row, "이미지 기준" 위쪽이 0)이다.
- 맵 데이터는 이미지의 아래쪽 행이 맵 그리드의 0번 행(row)이 되도록 상하 반전되어 해석된다.
  즉, 이미지 좌표계(위가 0)와 맵/월드 좌표계(아래가 0, y가 위로 증가)는 y축이 뒤집혀 있다.
- 픽셀 (px, py) 중심의 world 좌표:
    world_x = origin_x + (px + 0.5) * resolution
    world_y = origin_y + (H - 1 - py + 0.5) * resolution
  (yaw=0을 가정. 대부분의 실제 map_server 결과물은 yaw=0)

이 모듈은 이 변환을 3x3 동차좌표(homogeneous) 어파인 행렬로 표현하고,
서로 다른 로봇 맵 사이의 좌표 변환(SE(2): 회전+이동)을 행렬 합성으로 계산할 수 있게 한다.
"""

import os
import numpy as np
import cv2
import yaml


# ---------------------------------------------------------------------------
# 3x3 동차좌표 어파인 행렬 헬퍼
# ---------------------------------------------------------------------------

def mat_translate(tx, ty):
    return np.array([[1, 0, tx],
                      [0, 1, ty],
                      [0, 0, 1]], dtype=np.float64)


def mat_rotate(theta_rad):
    c, s = np.cos(theta_rad), np.sin(theta_rad)
    return np.array([[c, -s, 0],
                      [s,  c, 0],
                      [0,  0, 1]], dtype=np.float64)


def mat_scale(sx, sy=None):
    if sy is None:
        sy = sx
    return np.array([[sx, 0, 0],
                      [0, sy, 0],
                      [0,  0, 1]], dtype=np.float64)


def apply_mat(M, pts):
    """M: 3x3, pts: (N,2) array -> (N,2) 변환된 점들"""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    homo = np.hstack([pts, np.ones((pts.shape[0], 1))])
    out = (M @ homo.T).T
    return out[:, :2]


def mat_to_2x3(M):
    """cv2.warpAffine 에 넘길 수 있는 2x3 형태로 변환"""
    return M[:2, :].astype(np.float64)


def decompose_se2(M):
    """3x3 행렬(순수 회전+이동이라고 가정)에서 (theta_deg, tx, ty) 추출"""
    theta = np.degrees(np.arctan2(M[1, 0], M[0, 0]))
    tx, ty = M[0, 2], M[1, 2]
    return theta, tx, ty


# ---------------------------------------------------------------------------
# 맵 프레임 <-> 픽셀 변환
# ---------------------------------------------------------------------------

def pixel_to_world_matrix(resolution, origin_xy, height):
    """
    이미지 픽셀 좌표(px, py; py는 위가 0) -> 맵 world 좌표(x,y) 로 변환하는
    3x3 어파인 행렬을 반환한다. (yaw=0 가정)

    world_x = resolution*px + (resolution*0.5 + origin_x)
    world_y = -resolution*py + (resolution*(H-0.5) + origin_y)
    """
    ox, oy = origin_xy
    M = np.array([
        [resolution, 0, resolution * 0.5 + ox],
        [0, -resolution, resolution * (height - 0.5) + oy],
        [0, 0, 1],
    ], dtype=np.float64)
    return M


def world_to_pixel_matrix(resolution, origin_xy, height):
    return np.linalg.inv(pixel_to_world_matrix(resolution, origin_xy, height))


# ---------------------------------------------------------------------------
# ROS map_server 포맷 (.pgm + .yaml) 로드 / 저장
# ---------------------------------------------------------------------------

class RobotMap:
    def __init__(self, image, resolution, origin, negate=0,
                 occupied_thresh=0.65, free_thresh=0.196, name="map"):
        self.image = image  # grayscale np.uint8, shape (H, W)
        self.resolution = float(resolution)
        self.origin = tuple(origin)  # (x, y, yaw)
        self.negate = negate
        self.occupied_thresh = occupied_thresh
        self.free_thresh = free_thresh
        self.name = name

    @property
    def height(self):
        return self.image.shape[0]

    @property
    def width(self):
        return self.image.shape[1]

    def pixel_to_world_mat(self):
        return pixel_to_world_matrix(self.resolution, self.origin[:2], self.height)

    def world_to_pixel_mat(self):
        return world_to_pixel_matrix(self.resolution, self.origin[:2], self.height)

    def pixel_to_world(self, px, py):
        pts = apply_mat(self.pixel_to_world_mat(), [(px, py)])
        return pts[0]

    def world_to_pixel(self, x, y):
        pts = apply_mat(self.world_to_pixel_mat(), [(x, y)])
        return pts[0]

    def save(self, out_dir, base_name):
        os.makedirs(out_dir, exist_ok=True)
        pgm_path = os.path.join(out_dir, base_name + ".pgm")
        yaml_path = os.path.join(out_dir, base_name + ".yaml")
        cv2.imwrite(pgm_path, self.image)
        meta = {
            "image": base_name + ".pgm",
            "resolution": self.resolution,
            "origin": list(self.origin),
            "negate": self.negate,
            "occupied_thresh": self.occupied_thresh,
            "free_thresh": self.free_thresh,
        }
        with open(yaml_path, "w") as f:
            yaml.dump(meta, f, default_flow_style=None, sort_keys=False)
        return pgm_path, yaml_path

    @staticmethod
    def load(yaml_path):
        with open(yaml_path, "r") as f:
            meta = yaml.safe_load(f)
        base_dir = os.path.dirname(os.path.abspath(yaml_path))
        img_path = os.path.join(base_dir, meta["image"])
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(img_path)
        return RobotMap(
            image=image,
            resolution=meta["resolution"],
            origin=tuple(meta.get("origin", [0.0, 0.0, 0.0])),
            negate=meta.get("negate", 0),
            occupied_thresh=meta.get("occupied_thresh", 0.65),
            free_thresh=meta.get("free_thresh", 0.196),
            name=os.path.splitext(os.path.basename(yaml_path))[0],
        )


# 픽셀 값 상수 (negate=0 기준 ROS 표준)
FREE = 254
OCCUPIED = 0
UNKNOWN = 205


# ---------------------------------------------------------------------------
# 실제 SLAM 맵(연속적인 회색조 점유확률) -> 깨끗한 3-value(OCCUPIED/FREE/UNKNOWN) 정리
# ---------------------------------------------------------------------------
#
# 지금까지의 합성 테스트 데이터는 처음부터 딱 3개 값(0/205/254)만 쓰지만, 실제
# ROS2 Jazzy + TurtleBot4 + slam_toolbox로 만든 맵은 셀별 점유확률 추정치가 그대로
# grayscale로 저장되어 나오기 때문에 그 사이 값(회색)이 넓게 존재한다. map_server가
# 이 raw 픽셀을 occupied_thresh/free_thresh와 비교해서 최종 판정을 내리는 것과 똑같은
# 논리를 여기서도 그대로 적용해서, 등록(registration) 전에 맵을 정리한다.

def classify_occupancy(image, occupied_thresh=0.65, free_thresh=0.196, negate=0,
                        despeckle=True, min_island_area=6):
    """연속적인 grayscale occupancy 맵을 ROS map_server 규약대로 OCCUPIED(0)/
    FREE(254)/UNKNOWN(205) 3-value로 정리한다.

    negate=0 이면 픽셀값이 클수록(밝을수록) free, 작을수록(어두울수록) occupied라는
    표준 규약을 따라 occ_prob = (255 - pixel)/255 로 점유확률을 복원한 뒤,
    occupied_thresh보다 크면 OCCUPIED, free_thresh보다 작으면 FREE, 그 사이는
    UNKNOWN으로 판정한다 (map_server가 실제로 하는 것과 동일한 임계값 로직).
    """
    img = image.astype(np.float64)
    occ_prob = (img / 255.0) if negate else ((255.0 - img) / 255.0)

    out = np.full(image.shape, UNKNOWN, dtype=np.uint8)
    out[occ_prob < free_thresh] = FREE
    out[occ_prob > occupied_thresh] = OCCUPIED

    if despeckle:
        out = despeckle_occupancy(out, min_island_area=min_island_area)
    return out


def despeckle_occupancy(img, min_island_area=6):
    """확률 임계값만으로는 못 거르는 두 종류의 오분류를 정리한다.

    1) 아주 작은 OCCUPIED 섬(면적 <= min_island_area) — 확률값이 일시적으로 튄 잡음으로
       보고 FREE로 되돌린다. 형태학적 열림(opening) 대신 연결 성분의 "면적"만 보는
       이유는, 1px 두께의 진짜 벽(가늘지만 길게 이어진 구조)까지 지워버리는 걸 막기
       위해서다 (실제로 예전 노이즈 강건성 테스트에서 벽 침식이 정합을 발산시키는 걸
       확인했다) — 잡음으로 생긴 고립된 작은 덩어리는 면적이 몇 픽셀뿐이지만, 실제
       벽은 가늘어도 길게 이어져 있어 총 면적이 충분히 크므로 살아남는다.

    2) 지도 "경계(테두리)에 닿지 않은" UNKNOWN 성분 전부 — 크기에 상관없이 FREE로
       되돌린다. 진짜 미탐색 영역(로봇이 가본 적 없는 곳)은 지도의 탐색 경계/테두리와
       반드시 이어져 있다(로봇이 갔던 곳에서 시작해 못 가본 곳으로 퍼져나가는 형태이기
       때문). 반면 실제 SLAM 맵에서 점유확률이 아직 수렴하지 않아 생기는 회색 반점/덩어리
       (probabilistic_haze류)는 이미 탐색된 free 공간 "한가운데"에 고립된 채로 나타나서
       지도 경계와 이어지지 않는다 — 이 차이로 "진짜 미탐색"과 "확률 잡음"을 구분한다.
       (unknown_min_area는 이 구분이 애매한 경우를 위한 안전판으로 남겨둔다.)
    """
    out = img.copy()

    occ = (img == OCCUPIED).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(occ, connectivity=8)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] <= min_island_area:
            out[labels == i] = FREE

    unk = (out == UNKNOWN).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(unk, connectivity=8)
    border_labels = set(labels[0, :].tolist()) | set(labels[-1, :].tolist()) \
        | set(labels[:, 0].tolist()) | set(labels[:, -1].tolist())
    for i in range(1, n):
        if i in border_labels:
            continue
        out[labels == i] = FREE

    return out
