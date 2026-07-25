# 로봇 간 맵 정합(Registration) 테스트 — 서로 다른 origin/resolution 좌표 변환

## 목적
서로 다른 로봇이 같은 공간을 SLAM으로 매핑하면, 각자의 맵은 서로 다른
`resolution`(m/px)과 `origin`(맵 프레임의 기준점)을 갖는다. 두 로봇이 서로에게
좌표(이동 명령 등)를 보내려면, "로봇1 맵 프레임 좌표 → 로봇2 맵 프레임 좌표"로
변환해주는 SE(2) 변환(회전 + 이동)이 필요하다. 이 변환은 두 맵 이미지를
정합(registration)해서 구한다.

이 폴더는 ROS `map_server` 포맷(.pgm + .yaml)의 맵 2개를 가정하고, 그 정합 →
좌표 변환 추정 → 검증까지의 전체 파이프라인을 합성 데이터로 테스트한다.

## 실행 순서
```
python3 01_generate_ground_truth.py    # 가상의 건물 도면(참값) 생성
python3 02_generate_robot_maps.py      # 참값에서 로봇1/로봇2 맵을 다른 해상도/원점/회전으로 시뮬레이션
python3 03_register_and_transform.py   # 정합 + 좌표 변환 추정 + 참값과 오차 비교
python3 04_visualize.py                # 매칭/오버레이 시각화 이미지 생성 (03을 내부적으로 재실행)
```

## 파일 구성
- `map_utils.py` — ROS map.yaml 규약(픽셀↔world 변환), pgm+yaml 로드/저장, 3x3 어파인 행렬 합성 유틸
- `01_generate_ground_truth.py` — 방/복도/문/가구가 있는 가상 실내 도면(occupancy grid) 생성
- `02_generate_robot_maps.py` — 도면에서 서로 다른 구역을 크롭 + 회전 + 리샘플링해서 `robot1_map.pgm/.yaml`,
  `robot2_map.pgm/.yaml` 생성. 생성에 사용한 실제 변환으로부터 참값 변환을 `ground_truth_transform.json`에 저장
- `03_register_and_transform.py` — **핵심 로직.** 아래 "알고리즘" 참고
- `04_visualize.py` — 매칭 시각화(`match_visualization.png`), 정합 오버레이(`merged_map_overlay.png`) 생성

## 알고리즘 (03_register_and_transform.py)
1. **해상도 정규화**: `scale = resolution2 / resolution1` 로 robot2 이미지를 리사이즈해서
   두 이미지의 픽셀 밀도(px/m)를 맞춘다. → 남은 미지수는 회전+이동뿐이라 매칭이 안정적.
2. **ORB 특징점 매칭**: 두 이미지에서 ORB 특징점을 뽑고 BFMatcher(Hamming) + ratio test로
   좋은 매칭만 남긴다. (맵 경계의 unknown(회색) 영역 근처 특징점은 크롭 경계 직선에서 나온
   가짜 특징일 수 있어 미리 제외)
3. **RANSAC 변환 추정**: `cv2.estimateAffinePartial2D` 로 회전+이동(+미세 스케일 보정) 추정.
4. **world 좌표계 변환으로 환산**: 각 맵의 `resolution`/`origin` 메타데이터로 픽셀 변환을
   실제 미터 단위의 로봇1→로봇2 좌표 변환 행렬로 바꾼다.
5. **검증**: 합성 데이터 생성 시 사용한 참값 변환과 비교 (회전 오차, 이동 오차).
6. **활용**: `transform_point_1_to_2(x, y)` 함수로 로봇1 좌표를 로봇2 좌표로 즉시 변환 가능.

## 이번 테스트 결과 (예시 실행)
- ORB 매칭 336개 중 RANSAC 인라이어 134개(39.9%) — 인라이어 비율 자체는 낮아 보이지만
  이는 두 맵이 부분적으로만 겹치기 때문이며, 인라이어 개수(134개)와 재투영 정합도로 보면 충분히 안정적
- 추정된 회전: 38.928° (참값 39.000°, 오차 0.072°)
- 추정된 이동: (6.831, -6.540) m (참값 대비 오차 약 1.5~2.2cm)
- 공통 탐색 영역 기준 벽 픽셀 IoU: **0.871**

→ 해상도(0.05 vs 0.033 m/px)와 회전(12° vs -27°, 즉 39° 차이), 서로 다른 origin을 가진
두 맵도 몇 cm, 0.1° 이내 정확도로 정합되어 좌표 변환이 가능함을 확인.

## 실제 로봇 맵으로 적용하려면
1. `robot1_map.pgm/.yaml`, `robot2_map.pgm/.yaml` 을 실제 로봇이 `map_saver`로 저장한
   파일로 교체 (같은 폴더, 같은 이름 또는 03번 스크립트의 파일명을 수정).
2. `03_register_and_transform.py` 를 그대로 실행하면 두 맵 사이의 실제 SE(2) 변환이 나온다.
   (실제 데이터에는 `ground_truth_transform.json`이 없으므로 오차 비교 단계는 자동으로 생략됨)
3. 나온 `theta_deg, tx, ty` (또는 `F_estimated` 3x3 행렬)를 로봇 간 좌표 변환에 사용:
   - 로봇1 프레임의 (x, y) → 로봇2 프레임: `[x2,y2,1]^T = F_estimated @ [x1,y1,1]^T`
   - heading은 단순히 `theta2 = theta1 + theta_deg` (2D 평면 회전이므로)
   - ROS를 쓰고 있다면 이 변환을 `tf2` 의 static/dynamic transform으로 등록해두면
     `tf2`가 알아서 좌표 변환을 처리해준다 (`geometry_msgs/TransformStamped` 로 변환).

## 주의할 점 (실전 팁)
- 맵이 서로 전혀 겹치지 않으면 이 방법은 원리적으로 불가능하다 (공통된 시각적 특징이 없으므로).
  최소한 일부 구간이라도 겹쳐야 한다.
- occupancy grid는 텍스처가 단순(선/사각형 위주)해서 ORB 특징점이 사진보다 적게 나올 수 있다.
  매칭이 너무 적으면: `nfeatures` 증가, `fastThreshold` 낮추기, 또는 SIFT(`cv2.SIFT_create()`)로 교체,
  혹은 지도를 살짝 블러(`cv2.GaussianBlur`) 처리해서 코너 검출을 부드럽게 하는 것도 도움이 될 수 있다.
- 여기서는 로봇 맵 프레임의 `origin.yaw`가 항상 0이라고 가정했다 (표준 map_server 결과물은 보통 그렇다).
  만약 yaw가 0이 아닌 맵을 쓴다면 `map_utils.pixel_to_world_matrix`에 회전 항을 추가해야 한다.
- 실제 SLAM 맵은 노이즈/미탐색 영역이 이 합성 데이터보다 훨씬 지저분할 수 있으므로, RANSAC
  threshold(`ransacReprojThreshold`)를 맵 해상도에 맞게 조정하는 것이 좋다.
