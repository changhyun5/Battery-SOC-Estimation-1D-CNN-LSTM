# Battery-SOC-Estimation-1D-CNN-LSTM
1D CNN-LSTM 하이브리드 딥러닝 및 전류적산법 보정을 활용한 4S1P 배터리 팩 강건 SOC 추정 모델
# Battery-SOC-Estimation-1D-CNN-LSTM
4S1P 리튬이온 배터리 팩(LG INR21700M52VT, 5.2Ah)의 충·방전 시계열 데이터를 기반으로, 부하 외란(Load Disturbance) 환경에서도 강건하게 잔존용량(SOC)을 추정하는 **1D CNN-LSTM 하이브리드 딥러닝 모델** 구현 프로젝트입니다.

## 1. 프로젝트 개요
- **목표:** 급격한 전류 변동 및 충전 중단 등 가혹한 부하 조건(Cycle 5)에서 배터리 셀 전압(Cell 1~4)과 전류 데이터를 입력받아 실시간 SOC를 정확히 예측
- **데이터 분할 (Data Leakage 방지):** 시계열 순서를 유지하여 Train(Cycle 1~3), Validation(Cycle 4), Test(Cycle 5)로 엄격히 분리
- **모델 아키텍처 (`1D CNN + LSTM`):**
  - `1D Conv + MaxPool`: 센서 노이즈 필터링 및 단기 시계열 국부 특징(Local Feature) 추출
  - `2-Layer LSTM`: 배터리 충·방전 이력에 따른 장기 시계열 의존성 학습

## 2. 단계별 실험 및 트러블슈팅 과정

### Exp 1. 전압 기반 선형 SOC 정답지 및 기본 모델 검증 (`main.py`)
- 팩 전압(12.0V~16.8V) 기반의 SOC 타겟으로 1D CNN-LSTM 모델을 학습하여 Cycle 5 부하 외란 구간에서의 추종 성능 검증
- **결과:** `RMSE: 0.6766%`, `R2: 0.9993`
![Exp 1 Result](cycle5_soc_prediction_plot.png)

### Exp 2~3. 전류적산법(Coulomb Counting) 도입 및 누적 오차(Drift) 분석 (`grape_1.py`, `FINAL_1.py`)
- 전압의 비선형 구간(평탄 구간) 한계를 극복하기 위해 전류적산법 기반 타겟 생성 시도
- 전체 데이터에 일괄 적산 적용 시 사이클 간 누적 오차(Drift) 및 타임스탬프 경계 `dt` 계산 오류로 인한 SOC 발산 현상 확인
![Exp 2 Result](cycle5_soc_prediction_plot_1.png)
![Exp 3 Result](cycle5_soc_prediction_plot_coulomb.png)

### Exp 4. 사이클별 초기 SOC 캘리브레이션 및 전류적산법 최종 보정 (`FINAL_2.py`)
- 각 사이클 시작 시점의 개방회로전압(OCV) 기반 초기 SOC 캘리브레이션 및 `groupby(Cycle)` 단위 `dt` 정밀 계산을 적용하여 누적 오차 해결
- **결과:** `RMSE: 8.6637%`, `R2: 0.8865` (충·방전 전 구간 추세 추종 확인)
![Exp 4 Result](cycle5_soc_prediction_plot_coulomb_2.png)

## 3. 기술 스택
- **Language:** Python 3
- **Deep Learning & ML:** PyTorch, Scikit-learn (`StandardScaler`)
- **Data Processing & Visualization:** Pandas, NumPy, Matplotlib
