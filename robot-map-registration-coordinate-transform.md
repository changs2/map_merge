# 멀티 로봇 맵 정합 & 좌표 변환 (핵심 프로젝트 목표)

## 실제 목적
서로 다른 로봇이 같은 공간을 SLAM으로 매핑하면 각 맵은 서로 다른 `resolution`(m/px)과
`origin`을 가진다. 로봇 간에 좌표(이동 명령 등)를 주고받으려면 "로봇A 맵 프레임 좌표 →
로봇B 맵 프레임 좌표"로 변환하는 SE(2) 변환(회전+이동)이 필요하고, 이 변환은 두 로봇의
맵 이미지를 정합(image registration)해서 구한다.

## 검증된 파이프라인 (2026-07-20, 세션에서 구현 및 검증 완료)
합성 데이터(가상 건물 도면 + 서로 다른 resolution/origin/rotation을 가진 로봇1/로봇2 맵)로
전체 파이프라인을 만들고 정확도를 검증함. 코드는 `robot_map_registration.zip`으로 전달됨
(세션 대화 첨부파일 — 필요시 프로젝트에 다시 업로드 요청).

### 알고리즘
1. **해상도 정규화**: `scale = res_B / res_A` 로 맵B 이미지를 리사이즈해서 두 맵의 픽셀
   밀도(px/m)를 맞춤 → 남은 미지수는 회전+이동뿐이라 매칭이 안정적.
2. **ORB 특징점 매칭**: BFMatcher(Hamming) + ratio test. 맵 경계 unknown(회색, 205) 근처
   특징점은 크롭 경계에서 나온 가짜 특징이므로 사전 필터링.
3. **RANSAC 변환 추정**: `cv2.estimateAffinePartial2D` (회전+이동+미세 스케일).
4. **world 좌표계 환산**: 각 맵의 `resolution`/`origin` 메타데이터(ROS map_server 표준
   pixel↔world 변환 공식)로 픽셀 변환을 실제 미터 단위 좌표 변환 행렬(F)로 변환.
5. **좌표 변환**: `[x_B, y_B, 1]^T = F @ [x_A, y_A, 1]^T`, heading은 `theta_B = theta_A + theta_offset`.

### ROS map.yaml 픽셀↔world 변환 공식 (yaw=0 가정)
```
world_x = origin_x + (px + 0.5) * resolution
world_y = origin_y + (H - 1 - py + 0.5) * resolution   # 이미지 y축(아래로 증가)과 world y축(위로 증가)이 반대
```

### 테스트 결과
- 해상도 0.05 vs 0.033 m/px, 회전차 39°, 서로 다른 origin을 가진 두 맵을 정합
- 회전 추정 오차: 0.072° / 이동 추정 오차: 약 1.5~2.2cm
- 공통 탐색 영역 기준 벽 픽셀 IoU: 0.871
- → 실용적으로 충분히 정확한 좌표 변환 확보 확인

## 실제 로봇 맵 적용 시 체크리스트
- `robot1_map.pgm/.yaml` 자리에 실제 `map_saver`로 저장한 파일을 넣고 스크립트 그대로 실행
- 두 맵이 최소한 일부라도 겹쳐야 함 (전혀 안 겹치면 원리적으로 정합 불가능)
- occupancy grid는 텍스처가 단순해 ORB 매칭이 사진보다 적을 수 있음 → nfeatures↑,
  fastThreshold↓, 또는 SIFT로 교체, 살짝 블러 처리 등으로 보완 가능
- 대부분의 실제 map_server 결과물은 origin.yaw=0 이지만, 아니라면 변환 공식에 회전 항 추가 필요
- ROS 사용 시: 추정된 변환을 `tf2`의 static/dynamic transform으로 등록하면 좌표 변환을 tf2가
  대신 처리해줌

## 다음에 이어서 할 수 있는 작업
- 실제 두 로봇의 맵 파일(.pgm/.yaml)을 받아서 이 파이프라인 그대로 테스트
- 맵이 거의 겹치지 않는 경우를 대비한 대안(오도메트리 기반 초기 추정치 활용 등) 검토
- ROS2 노드로 패키징해서 실시간으로 두 로봇의 맵을 구독 → 변환 추정 → tf 브로드캐스트