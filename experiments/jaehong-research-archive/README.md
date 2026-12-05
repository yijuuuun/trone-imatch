# Trone 선행 실험과 디버깅 기록

PiLoT와 Bearing-UAV를 검토하던 시기의 Colab 실험을 보관한다. 과거 실행에서 저장한 지표와 로그를 근거로 결과를 기록했다. 실행 출력이 없는 노트북은 실험 설정으로 읽는다.

## PiLoT 실행 기록

Feicuiwan에서 저장한 초기 Lite 실행의 중앙값은 위치 오차 0.879 m, 회전 오차 1.090°, yaw 오차 0.899°였다. 정리된 T4 노트북에서 위치 오차 중앙값은 0.947 m였다. 별도의 CUDA rebuild 실행에서는 native extension 컴파일 오류 뒤 fallback 설치 경로로 진입했다. 해당 실행의 수치만으로 native CUDA 빌드가 성공했다고 판정할 수 없다.

## iMatch 특징점 검증

UAV-VisLoc의 동일한 대응점에 XAI와 VLM 점수를 매긴 뒤, 그 점을 제거했을 때 위치 오차가 얼마나 바뀌는지 조사했다. 데이터와 모델 접근 조건, 집계 코드 및 전체 공개 결과는 아래 버전에 기록되어 있다.

[특징점 중요도 연구 코드와 결과](https://github.com/imjahk18-a11y/XAI-and-VLM-keypoint-importance-study-for-UAV-geo-localization/tree/56637041021b97fa3ee710cc5f6be8d2d23ac1f1)
