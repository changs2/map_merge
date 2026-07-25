# 실제 SLAM 맵의 회색조(non-binary) 문제 처리

사용자가 ROS2 Jazzy + TurtleBot4로 실제 SLAM을 돌려보니, 지금까지 테스트해온 합성 맵처럼
깨끗한 흰색(free)/검은색(장애물) 3-value 맵이 아니라, 로봇이 다 돌아다닌 뒤에도 **셀별
점유확률 추정치가 완전히 수렴하지 않아 회색으로 남는 영역**이 넓게 낀 상태로 나왔고, 이 때문에
정합 실패 확률이 높아졌다고 보고했다 (nav2/rviz2에서 흔히 보이는, 벽 경계나 아직 확신이 없는
탐색 영역에 점박이처럼 낀 회색 무늬).

## 원인 분석

ROS map_server 표준에서는 픽셀값을 그대로 쓰지 않고, `occupied_thresh`/`free_thresh`와
비교해서 최종 OCCUPIED/FREE/UNKNOWN을 판정한다(`map_utils.py`의 `RobotMap`이 이 두 값을
이미 yaml에서 읽어와 들고 있었지만, 지금까지 아무 데서도 실제로 쓰이진 않고 있었다). 대신
지금까지의 코드는 정확히 0/205/254 세 값이라고 가정하고 등호(`==`)로 비교했는데
(`filter_keypoints_away_from_unknown`의 `patch == UNKNOWN` 등), 실제 맵처럼 연속적인
회색조가 섞이면:

1. `== UNKNOWN`(205) 비교가 사실상 아무것도 걸러내지 못하는 무의미한 코드가 되어버린다
   (회색 확률값이 정확히 205일 확률은 사실상 0에 가까움) — 즉 "애매한 영역 근처 특징점은
   제외한다"는 원래 의도가 real 맵에서는 조용히 무력화되어 있었던 것.
2. ORB가 raw grayscale에서 그대로 특징점을 뽑기 때문에, 회색 얼룩/점박이 무늬 자체가
   진짜 코너처럼 오검출될 수 있다.

## 만든 것

### 1. `map_utils.classify_occupancy()` — ROS 표준 임계값 기반 맵 정리
`occupied_thresh`/`free_thresh`(각 맵이 yaml에 갖고 있는 값)를 실제로 사용해서 raw
grayscale을 깨끗한 OCCUPIED(0)/FREE(254)/UNKNOWN(205) 3-value로 정리한다. 기존 합성
맵(이미 3-value)에는 적용해도 **픽셀 단위로 완전히 동일**함을 확인했다(diff=0).

### 2. `map_utils.despeckle_occupancy()` — "진짜 미탐색"과 "확률 잡음"을 구분해서 정리
형태학적 열림(opening)을 쓰면 1px 두께의 진짜 벽까지 지워버릴 위험이 있어서(예전 노이즈
강건성 테스트에서 벽 침식이 정합을 발산시키는 걸 이미 확인함), 대신 연결 성분 단위로 판단한다:
- 아주 작은 OCCUPIED 섬은 확률값이 튄 잡음으로 보고 FREE로 되돌린다.
- **지도 "경계(테두리)에 닿지 않은" UNKNOWN 성분은 크기와 무관하게 FREE로 되돌린다.**
  진짜 미탐색 영역(로봇이 가본 적 없는 곳)은 항상 지도 테두리와 이어져 있다는 사실을 이용한
  것 — 반면 확률 잡음으로 생기는 회색 얼룩/점박이는 이미 탐색된 free 공간 한가운데 고립된
  채로 나타난다. 실제로 로봇2 맵에서 확인해보니 진짜 미탐색 영역(전체의 38%)은 정확히 이미지
  테두리에 닿아 있는 두 개의 큰 성분이었다.

### 3. 재현용 노이즈: `map_noise.probabilistic_haze`
합성 테스트로 검증하려면 이 현상 자체를 재현해야 해서 새 노이즈 타입을 추가했다:
- 저주파 랜덤 필드로 만든 매끈한 회색 얼룩(blob) — "아직 확률이 수렴 안 된 넓은 영역"
- 벽 경계 주변 halo(점진적 그라디언트) — "벽 경계가 딱 끊기지 않고 흐려짐"
- 개별 셀 단위 speckle(점박이) — 사용자가 보내준 rviz2 스크린샷처럼 오돌토돌한 점 무늬
회색값은 항상 `occupied_thresh`~`free_thresh` 사이(대략 95~200)에만 머물게 해서, 노이즈가
없던 장애물을 확신에 차서 만들어내는 일은 없도록 했다(처음엔 이 부분을 잘못 잡아서 가짜
장애물이 생기는 버그가 있었고, 고친 뒤 재검증했다).

### 4. `register_maps()`의 새 기본값: `preprocess="auto"`
**중요한 발견**: 전처리를 무조건 켜두는 게 항상 더 안전하지 않았다. 노이즈가 너무 강하면
회색 얼룩이 테두리에 닿은 "진짜 미탐색 영역"과 우연히 이어져서, 전처리가 오히려 멀쩡한 free
공간까지 UNKNOWN으로 지워버려 특징점이 바닥나는 경우가 있었다. 반대로 raw ORB는 이런 회색
잡음에 이미 꽤 강건해서(예전 가우시안 잡음 테스트와 같은 이유 — ORB가 국소적 코너 구조에서
뽑히기 때문) 전처리 없이도 잘 되는 경우가 많았다.

그래서 최종적으로는 "둘 다 해보고 더 믿을 만한 쪽 채택" 전략으로 정했다: `raw`와
`preprocessed` 두 결과를 모두 계산해서, **`residual_scale`(1.0에 가까울수록 정상)이 더
1.0에 가까운 쪽을 채택**한다. 계산량은 2배가 되지만(맵 정합은 실시간 병목이 아니므로 감당
가능한 비용), 둘 중 하나에만 의존하는 것보다 훨씬 안전했다.

## 검증 결과

### 사례 1 — 전처리만 쓰면 오히려 위험했던 경우
`probabilistic_haze`(강) 노이즈, 특정 시드(05번 스크립트의 공식 시드 `RNG_SEED=2026`)에서:

| 방식 | 결과 |
|---|---|
| raw(전처리 없음) | 회전오차 0.23°, 이동오차 6.0cm, 인라이어 10/58, residual_scale=0.999 ✅ |
| preprocessed(전처리만) | **회전오차 165°, 이동오차 3482m**, 인라이어 4/9, residual_scale=**0.307** ❌ 발산 |
| **auto(채택)** | raw를 선택 → 회전오차 0.23°, 이동오차 6.0cm ✅ |

이 경우 전처리만 무조건 썼다면 심각하게 틀린 좌표를 "정상"인 것처럼 내보낼 뻔했다 — auto
모드가 `residual_scale`로 이를 정확히 감지하고 raw 쪽을 선택해서 문제를 피했다.

![Preprocessed-only failure](match_probabilistic_haze_강_seed2026_preprocessed_FAIL.png)

매칭점이 몇 개 안 남아 거의 한 점으로 수렴한 것이 보인다 — 전처리가 회색 얼룩을 기존의 큰
미탐색 영역과 합쳐버려 free 공간을 과도하게 지운 결과, 남은 특징점이 너무 적고 위치도
편중됐다.

### 사례 2 — 다른 노이즈 스윕(10번 스크립트, 약/중/강)에서의 3-way 비교

![3-way comparison chart](realistic_slam_noise_chart.png)

"강" 수준에서 preprocessed(전처리만, 노란색)는 다시 한번 크게 발산했지만(회전오차 93°,
residual_scale 0.82), raw와 auto는 세 강도 전부 문제없이 통과했다(회전오차 1° 미만,
residual_scale 1.0 근처). **raw는 이 노이즈 자체엔 이미 꽤 강건했다** — 즉 "회색 영역이 있다"는
사실 자체가 항상 치명적인 건 아니고, 오히려 순진하게 "무조건 정리부터 하고 보자"는 접근이
위험할 수 있다는 뜻이다. auto 모드는 어느 쪽이 이기든 항상 안전한 쪽을 택했다.

### 뜻밖의 보너스 — 이전에 "해결 안 됨"으로 남겨뒀던 로봇3 앨리어싱 문제가 해결됨

`다중로봇_5대_허브테스트.md`에서 반복적인 방/가구 구조 때문에 로봇3가 45° 회전에서 발산한다고
보고했었고, 그때는 ratio test/RANSAC 임계값을 아무리 조여도 고쳐지지 않는 **구조적 한계**라고
결론 내렸다. 이번에 실제 SLAM 회색조 문제를 고치려고 만든 전처리(classify_occupancy)를 켜서
다시 돌려보니:

| | residual_scale | 회전 오차 | 이동 오차 |
|---|---|---|---|
| 이전(raw만 있었을 때) | 0.012 ❌ | 19.8° | 848m |
| **지금(auto, 전처리 채택)** | **0.999** ✅ | **0.057°** | **1.39cm** |

전처리가 raw grayscale의 미세한 텍스처(반복 구조를 미묘하게 다르게 보이게 만들던 디테일)를
정리해버리면서, ORB가 비슷하게 생긴 서로 다른 코너를 혼동하던 문제가 줄어든 것으로 보인다.
의도한 건 아니었지만, 두 문제(회색조 노이즈 강건성 + 반복 구조 앨리어싱)가 같은 코드 변경으로
함께 개선된 셈이다. (5대 로봇 통합 시각화도 이제 robot3를 제외하지 않고 전부 포함해서
재생성했다 — `multi_robot_merged_map.png`.)

## 실전 시사점

- **맵 후처리(classify_occupancy)는 항상 이기는 만능 해법이 아니다.** 노이즈/미탐색 영역의
  분포에 따라 오히려 해로울 수 있으므로, 반드시 raw와 비교해서 더 나은 쪽을 고르는 안전장치
  (`residual_scale` 기반 auto 선택)와 함께 써야 한다.
- **"경계에 닿았는가"는 진짜 미탐색 영역과 확률 노이즈를 구분하는 꽤 신뢰할 만한 기준이었다.**
  실제 로봇 맵에서도 유효할 가능성이 높다(단, 로봇이 맵 경계까지 다 탐색해서 미탐색 영역이
  하나도 안 남는 극단적인 경우엔 이 가정이 깨질 수 있다).
- ROS map_server의 `occupied_thresh`/`free_thresh`를 실제로 활용하는 것은 일반적으로도
  옳은 방향이다 — 지금까지 이 필드들은 yaml에 저장만 되고 코드에서는 안 쓰이고 있었다.
- 실제 TurtleBot4 맵으로 이 전체 파이프라인을 테스트할 때는, 이번에 만든
  `classify_occupancy`/`register_maps(preprocess="auto")`를 그대로 가져다 쓰면 된다 —
  API는 바뀌지 않았고(기존 `register_maps(map1, map2)` 호출은 그대로 동작), 내부적으로
  더 안전해졌을 뿐이다.

## 파일
- `map_utils.py` — `classify_occupancy()`, `despeckle_occupancy()` 추가
- `map_noise.py` — `probabilistic_haze` 노이즈 타입 추가 (약/중/강 프리셋)
- `registration_core.py` — `register_maps()`에 `preprocess` 파라미터 추가
  (`True`/`False`/기본값 `"auto"`), 내부 로직은 `_register_maps_once()`로 분리
- `10_realistic_slam_noise_test.py` — raw/preprocessed/auto 3-way 비교 테스트 스크립트
- `realistic_slam_noise_results.csv/json` — 전체 수치
- `realistic_slam_noise_chart.png` — 3-way 비교 차트
- `probabilistic_haze_*_map_preview.png` — 노이즈 준 맵 예시
- `match_probabilistic_haze_강_seed2026_*.png` — 전처리만 썼을 때의 발산 사례와 raw/auto의 성공 사례
- `match_probabilistic_haze_강_{raw,preprocessed,auto}.png`,
  `overlay_probabilistic_haze_강_{raw,auto}.png` — 10번 스크립트 시드에서의 3-way 시각화
- `match_robot1_robot3_aliasing_FIXED.png` — 로봇3 앨리어싱 문제 해결 후 매칭 시각화
- `다중로봇_5대_허브테스트.md` — robot3 해결 결과 업데이트, `multi_robot_merged_map.png`/
  `multi_robot_results.csv` 재생성됨
