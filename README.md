# DNN

외부 ML 라이브러리 없이 Java로 직접 구현한 딥러닝(DNN) 프로젝트입니다. MNIST 손글씨 숫자 데이터를 읽어 순전파·역전파와 Adam 옵티마이저로 학습하고, 학습 과정을 Swing 창으로 시각화합니다.

> 라이브러리 기반 구현([DNN-w-library](https://github.com/chaelin12/DNN-w-library))과 짝을 이루는 **from-scratch 버전**입니다.

## 구성 요소

- **데이터 (`src/data`)**
  - `Image` — 784개 픽셀 값과 정답 라벨을 담는 클래스
  - `M_DataReader` — CSV(첫 값 = 라벨, 나머지 784개 = 픽셀)를 읽어 0~1로 정규화한 `Image` 리스트로 반환
- **레이어 (`src/layers`)**
  - `Layer` — 추상 레이어. 가중치·바이어스 초기화(은닉층 He, 출력층 Xavier), 가중합 계산, 가중치·바이어스·이전 층 오차 기울기 계산, Adam 업데이트 담당
  - `HiddenLayer` — ReLU 활성화 및 ReLU 미분 기반 local gradient
  - `OutputLayer` — Softmax 활성화, Cross-Entropy 손실, `softmax 출력 - target`으로 local gradient 계산
  - `Operations` — 행렬 연산 유틸리티 (가중합, 가중치 기울기, 이전 층 오차 전파, Adam 가중치·바이어스 업데이트)
- **학습 (`src/neuralNetwork`)**
  - `NeuralNetwork` — 은닉층 구성으로 네트워크 생성, `forwardPropagation()` / `backwardPropagation()`, 미니배치 학습(에포크마다 데이터 셔플), 테스트 손실 기준 Early Stopping(patience 10)과 최적 모델 저장·복원
  - `TrainingVisualizer` — Swing 창(`Training Monitor & Prediction Check`)에 Train/Test Loss·Accuracy 그래프, 테스트 샘플 10장의 예측 결과, Best/Overfit 마커 표시
  - `Main` — 진입점. 배치 128, 에포크 50, 은닉층 `{128, 64}`, 학습률 0.001로 `train_test` 실행

## 프로젝트 구조

```
src/
├── data/
│   ├── Image.java
│   └── M_DataReader.java
├── layers/
│   ├── Layer.java
│   ├── HiddenLayer.java
│   ├── OutputLayer.java
│   └── Operations.java
└── neuralNetwork/
    ├── Main.java
    ├── NeuralNetwork.java
    └── TrainingVisualizer.java
```

## 기술 스택

- Java (JDK) — 표준 라이브러리만 사용 (ML 라이브러리, 빌드 도구 없음)
- 시각화: `javax.swing`, `java.awt`

## 실행 방법

1. MNIST CSV 두 개(`mnist_train.csv`, `mnist_test.csv`)를 준비합니다. 각 줄은 `라벨,픽셀1,...,픽셀784` 형식입니다. (`.gitignore`에 `*.csv`가 있어 데이터는 저장소에 포함되어 있지 않습니다.)
2. `src/neuralNetwork/NeuralNetwork.java` 상단에 하드코딩된 `trainImages` / `testImages` 파일 경로를 실제 CSV 경로로 수정합니다.
3. 저장소 루트에서 컴파일한 뒤 실행합니다.

```bash
javac -d out src/data/*.java src/layers/*.java src/neuralNetwork/*.java
java -cp out neuralNetwork.Main
```

- 실행하면 학습이 진행되며 Swing 시각화 창이 열립니다.
- 배치 크기, 에포크, 은닉층 구성, 학습률은 `src/neuralNetwork/Main.java`에서 바꿀 수 있습니다.
- 최적 모델 가중치는 실행 중 메모리에만 보관되며 파일로 저장되지 않습니다.

## 관련 저장소

- [DNN-w-library](https://github.com/chaelin12/DNN-w-library) — 같은 주제를 DeepLearning4J 라이브러리로 구성한 버전
