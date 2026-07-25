# "UNKNOWN을 전부 FREE로" — 극단적 전처리 실험

## 질문
"같은 공간 내에서 로봇이 임의의 위치에서 맵을 딴다"고 가정하면, 각 로봇의 맵에는 노이즈가
아니라 그냥 정상적으로 **아직 안 가본 넓은 UNKNOWN 영역**이 있을 수밖에 없다. 이걸 극단적으로
"UNKNOWN이면 무조건 FREE로 바꿔버리는" 필터를 걸고 ORB를 돌리면 어떻게 될까? 지금까지의
테스트에 이게 있었나?

**답: 없었다.** 지금까지(`실제_SLAM_비이진맵_처리.md`) 만든 `classify_occupancy` +
`despeckle_occupancy`는 "지도 경계(테두리)에 닿았는가"로 진짜 미탐색 영역과 확률 노이즈를
구분해서, **진짜 미탐색 영역은 그대로 UNKNOWN으로 남겨둔다**. 이번에 물어본 건 그 구분 없이
크기·경계 접촉 여부와 상관없이 UNKNOWN을 전부 FREE로 바꿔버리는 더 극단적인 버전이고, 별도로
`11_blanket_unknown_free_experiment.py`를 만들어서 처음 테스트했다.

## 비교한 세 가지 방식
| 방식 | 설명 |
|---|---|
| `raw` | 전처리 없음 (원본 grayscale 그대로 ORB) |
| `classify_despeckle` | 지금 `register_maps()`가 쓰는 방식 — 임계값으로 정리 후, 지도 경계에 안 닿은 UNKNOWN만 FREE로 되돌림 (진짜 미탐색 영역은 UNKNOWN 유지) |
| `blanket_free` | 이번 실험 — 임계값으로 정리한 뒤, **경계 여부·크기 상관없이 UNKNOWN을 전부 FREE로** |

## 결과 1 — 반복 구조로 인한 "지각적 앨리어싱" (robot1 vs robot3)

| 방식 | 인라이어 | residual_scale | 회전 오차 | 이동 오차 | 판정 |
|---|---|---|---|---|---|
| raw | 158/357 | 0.012 | 19.8° | 848m | ❌ 발산 |
| classify_despeckle | 65/224 | 0.999 | 0.057° | 1.39cm | ✅ 성공 |
| blanket_free | 123/323 | — | — | — | ❌ **특이 행렬(계산 자체 실패)** |

![robot1 vs robot3 3-way 비교](compare_robot1_robot3_3way.png)

세 그림 다 매칭선이 어디로 수렴하는지 보면 원인이 뚜렷하다. raw와 blanket_free는 왼쪽 맵의
서로 다른 여러 지점이 오른쪽 맵의 **거의 한 점**으로 몰려서 매칭됐다 — 반복적인 방/가구
구조 때문에 비슷하게 생긴 코너들을 혼동한 전형적인 앨리어싱 패턴. 반면 classify_despeckle는
매칭점들이 건물 곳곳에 고르게 퍼져 있다.

**왜 blanket_free가 오히려 더 나쁠까**: 진짜 미탐색 영역까지 지워버리면
`filter_keypoints_away_from_unknown`이 걸러줄 대상 자체가 사라진다 — 원래 "여기 근처
특징점은 위험하니 빼자"고 제외되던, 지도 테두리 쪽(=탐색 경계 부근)의 애매한 특징점들이
이제 전부 매칭 후보로 들어간다. 반복적인 환경에서는 이 추가된 특징점들이 혼동을 줄이기는커녕
RANSAC이 "그럴듯하지만 틀린" 변환에 더 쉽게 수렴하도록 거들었다.

## 결과 2 — 회색 노이즈(probabilistic_haze, 강, seed=2026)

| 방식 | 인라이어 | residual_scale | 회전 오차 | 이동 오차 | 판정 |
|---|---|---|---|---|---|
| raw | 10/58 | 0.999 | 0.23° | 6.0cm | ✅ 성공 |
| classify_despeckle | 4/9 | 0.307 | 165° | 3482m | ❌ **발산** |
| blanket_free | 127/360 | 1.005 | 0.20° | 7.0cm | ✅ 성공 |

![robot1 vs robot2+haze(강) 3-way 비교](compare_robot2_haze_3way.png)

여기서는 정반대다. classify_despeckle 패널을 보면 매칭점이 몇 개 안 남아 거의 한 점으로
수렴한 게 보인다 — 회색 얼룩이 지도 경계의 진짜 미탐색 영역과 우연히 이어지면서, 멀쩡한
free 공간까지 UNKNOWN으로 지워버려 특징점이 바닥났기 때문(자세한 원인은
`실제_SLAM_비이진맵_처리.md` 참고). 반면 blanket_free는 raw만큼이나 깨끗하게 성공했다 —
**이 노이즈는 애초에 확신에 찬 OCCUPIED까지는 침범하지 않도록 설계했기 때문에**, "OCCUPIED가
아니면 다 FREE"로 뭉개버리는 순간 그 노이즈 자체가 안 보이게 되는 것과 같다. 실제로
`probabilistic_haze`를 약/중/강 어느 강도로 걸어도 blanket_free 결과는 완전히 동일했다
(아래 "노이즈 강도별 결과" 참고) — UNKNOWN이라는 클래스 자체를 없애버리니 그 안의 값이 얼마나
심하게 오염됐는지는 더 이상 상관이 없어지는 것.

## 요약 차트 — 어느 쪽도 항상 이기지 않는다

![3방식 residual_scale 비교](blanket_free_vs_classify_vs_raw_summary.png)

## 노이즈 강도별 결과 (robot1 vs robot2+haze)

| 강도 | raw | classify_despeckle | blanket_free |
|---|---|---|---|
| 약 | rot=0.42° trans=8.4cm rs=0.993 | rot=0.22° trans=5.4cm rs=1.006 | rot=0.20° trans=7.0cm rs=1.005 |
| 중 | rot=0.13° trans=5.3cm rs=1.002 | rot=0.03° trans=7.0cm rs=1.005 | rot=0.20° trans=7.0cm rs=1.005 |
| 강 | rot=0.10° trans=3.3cm rs=1.001 | **rot=93.2° trans=1667cm rs=0.820 ❌** | rot=0.20° trans=7.0cm rs=1.005 |

(이 표는 10번 스크립트 시드(`BASE_SEED=20260724`) 기준이라 위 결과 1·2 표의 seed=2026 수치와는
다르지만 — classify_despeckle만 강(强)에서 발산하고 blanket_free는 강도 내내 동일하게
성공한다는 패턴은 같다.)

## 그 밖의 맵 조합 (참고용, 발산 없는 케이스)

| 조합 | raw | classify_despeckle | blanket_free |
|---|---|---|---|
| robot1 vs robot2 (베이스라인) | rot=0.07° trans=2.7cm | rot=0.13° trans=5.6cm | rot=0.20° trans=7.0cm |
| robot1 vs robot4 | rot=0.42° trans=9.7cm | rot=0.88° trans=14.4cm | rot=0.46° trans=13.6cm |
| robot1 vs robot5 | rot=0.08° trans=12.4cm | rot=0.13° trans=5.0cm | rot=0.21° trans=5.2cm |

발산이 없는 "평범한" 조합에서는 세 방식 다 비슷하게 잘 되고(오차 15cm 이내), 어느 게 더
낫다고 할 정도의 차이는 없었다.

## 결론

1. **"무조건 다 지우기"(blanket_free)와 "구분해서 지우기"(classify_despeckle) 사이에는 실제
   트레이드오프가 있다.** 회색 노이즈에는 blanket_free가 강했고, 반복적인 구조로 인한
   앨리어싱에는 classify_despeckle만 성공했다 — 서로 다른 문제에 서로 다른 해법이었던 것.
2. **다행히 지금 `register_maps()`의 `preprocess="auto"`(raw + classify_despeckle 두 가지를
   시도해서 `residual_scale`이 1.0에 더 가까운 쪽 채택)가 테스트한 모든 케이스를 이미
   커버한다** — 각 실패 상황마다 raw나 classify_despeckle 둘 중 하나는 항상 성공했다. 그래서
   blanket_free를 세 번째 후보로 반드시 추가해야 할 필요는 이번 실험 범위에서는 못 찾았다.
3. 다만 이건 어디까지나 지금까지 만든 시나리오(반복 구조 + 회색 노이즈를 각각 따로 테스트)
   범위 안에서의 결론이다. **두 문제가 동시에 겹치는 경우**(반복적인 구조를 가진 공간을
   실제로 SLAM 돌려서 회색 영역까지 낀 맵)에는 raw도 classify_despeckle도 둘 다 실패하고
   blanket_free만 성공하는 상황이 이론적으로는 있을 수 있다 — 원한다면 `register_maps()`를
   3-way auto(raw / classify_despeckle / blanket_free 중 residual_scale이 제일 좋은 것 채택)로
   확장하는 것도 비용이 크지 않다(등록 시도가 2번에서 3번으로 늘어날 뿐).

## 파일
- `11_blanket_unknown_free_experiment.py` — 실험 스크립트 (raw/classify_despeckle/blanket_free
  3방식을 robot1-robot2/3/4/5 조합과 probabilistic_haze 약/중/강에 대해 전부 비교)
- `blanket_free_experiment_output.txt` — 실행 결과 원본 로그
- `compare_robot1_robot3_3way.png`, `compare_robot2_haze_3way.png` — 3방식 매칭 시각화 비교
- `blanket_free_vs_classify_vs_raw_summary.png` — residual_scale 요약 차트
- `match_robot1_robot3_blanketfree_FAIL.png`,
  `match_probabilistic_haze_강_seed2026_blanketfree_OK.png` — blanket_free 개별 매칭 시각화
