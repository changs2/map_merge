# OpenCV 이미지 정합(Registration) 테스트

## 목적
두 이미지 간 정합(회전/이동/스케일/원근 변형을 보정해 좌표계를 맞추는 것)을 ORB 특징점 매칭 + Homography(RANSAC)로 테스트.

## 방법
1. `01_generate_sample_images.py` — 도형·텍스트·체커보드 패턴이 섞인 합성 이미지(original.png)와,
   여기에 회전 15°, 스케일 0.9, 이동, 약간의 원근 왜곡, 가우시안 노이즈를 가한 변형본(warped.png)을 생성.
2. `02_register_and_compare.py`
   - `cv2.ORB_create()`로 두 이미지에서 특징점 추출
   - `BFMatcher(NORM_HAMMING)` + `knnMatch` + ratio test(0.75)로 매칭 필터링
   - `cv2.findHomography(..., cv2.RANSAC, 5.0)`로 호모그래피 추정 및 인라이어 판별
   - `cv2.warpPerspective`로 warped 이미지를 original 좌표계에 정렬
   - 매칭 시각화, 정합 전/후 비교, 차이 히트맵 생성
   - 정량 지표: 인라이어 비율, 재투영 오차(px), MSE, SSIM(scikit-image) 계산

## 결과 (예시 실행)
- 검출 특징점: original 950개, warped 1795개
- ratio test 통과 매칭: 295개 → RANSAC 인라이어 263개 (89.2%)
- 인라이어 재투영 오차: 평균 1.04px, 최대 4.95px
- 정합 후 SSIM: 0.93 (1.0에 가까울수록 유사)
- 정합 후 MSE(유효 영역): 131.6

→ 큰 기하 변형(회전+스케일+이동+원근)에도 서브픽셀 수준으로 잘 정렬됨을 확인.

## 참고
- 스크립트와 결과 이미지는 세션 대화(2026-07-20)에서 전달됨. 파일: `01_generate_sample_images.py`, `02_register_and_compare.py`
- 실제 이미지(스캔본, 촬영 각도가 다른 사진 등)로 테스트하려면 두 파일을 같은 폴더에 두고 `original.png`/`warped.png` 이름으로 교체 후 `02_register_and_compare.py` 실행.
- ORB 대신 SIFT(`cv2.SIFT_create()`, 특허 만료로 최신 OpenCV에서 자유롭게 사용 가능)로 바꾸면 더 정밀하지만 느림. ECC(`cv2.findTransformECC`)는 밝기 기반이라 텍스처가 부족한 이미지에 유리.