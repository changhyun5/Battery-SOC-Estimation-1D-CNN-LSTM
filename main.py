import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ---------------------------------------------------------
# 1. 데이터 로드 및 전처리 (문제 정의 단계)
# ---------------------------------------------------------
# 파일명은 실제 로컬에 있는 파일명으로 맞춰주세요.
file_path = r'C:\Users\CENOTech\PycharmProjects\PythonProject26\data\5cycle_merged_data.csv'
df = pd.read_csv(file_path)

# SOC_True(정답지) 계산: 12V(0%) ~ 16.8V(100%) 기준
df['SOC_True'] = ((df['Stack Voltage'] - 12.0) / (16.8 - 12.0) * 100).clip(0, 100)

features = ['Cell 1 Voltage', 'Cell 2 Voltage', 'Cell 3 Voltage', 'Cell 4 Voltage', 'Current']
target = 'SOC_True'
cycle_col = 'Cycle' if 'Cycle' in df.columns else 'cycle'

# ---------------------------------------------------------
# 2. 시계열 순차 분할 (No Shuffle, Leakage 방지)
# ---------------------------------------------------------
train_df = df[df[cycle_col].isin([1, 2, 3])].copy()
val_df = df[df[cycle_col] == 4].copy()
test_df = df[df[cycle_col] == 5].copy()  # 가혹 조건

# ---------------------------------------------------------
# 3. 데이터 스케일링 (Data Leakage 완벽 차단)
# ---------------------------------------------------------
scaler_X = StandardScaler()
scaler_y = StandardScaler()

# ★ 오직 Train 데이터에만 fit_transform 수행 ★
train_X_scaled = scaler_X.fit_transform(train_df[features])
train_y_scaled = scaler_y.fit_transform(train_df[[target]])

# Val과 Test는 Train의 기준을 가져와 transform만 수행
val_X_scaled = scaler_X.transform(val_df[features])
val_y_scaled = scaler_y.transform(val_df[[target]])

test_X_scaled = scaler_X.transform(test_df[features])
test_y_scaled = scaler_y.transform(test_df[[target]])


# ---------------------------------------------------------
# 4. 시계열 슬라이딩 윈도우 생성
# ---------------------------------------------------------
def create_sequences(X, y, seq_length):
    xs, ys = [], []
    for i in range(len(X) - seq_length):
        xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length])  # 과거 seq_length 만큼 보고 '현재' 예측
    return np.array(xs), np.array(ys)


SEQ_LENGTH = 30  # 과거 30스텝(데이터 수집 주기에 따라 약 30~60초)의 메모리 유지

X_train_seq, y_train_seq = create_sequences(train_X_scaled, train_y_scaled, SEQ_LENGTH)
X_val_seq, y_val_seq = create_sequences(val_X_scaled, val_y_scaled, SEQ_LENGTH)
X_test_seq, y_test_seq = create_sequences(test_X_scaled, test_y_scaled, SEQ_LENGTH)

# PyTorch DataLoader 생성
batch_size = 256
train_loader = DataLoader(TensorDataset(torch.Tensor(X_train_seq), torch.Tensor(y_train_seq)), batch_size=batch_size,
                          shuffle=True)
val_loader = DataLoader(TensorDataset(torch.Tensor(X_val_seq), torch.Tensor(y_val_seq)), batch_size=batch_size,
                        shuffle=False)


# ---------------------------------------------------------
# 5. 1D CNN + LSTM 하이브리드 아키텍처 정의 (★핵심)
# ---------------------------------------------------------
class CNN_LSTM(nn.Module):
    def __init__(self, num_features, cnn_out_channels, lstm_hidden, num_layers):
        super(CNN_LSTM, self).__init__()

        # [1D CNN 계층] 노이즈 필터링 및 지역적 특징(Local Feature) 추출
        # 입력 형태를 맞추기 위해 forward에서 (batch, channels, seq_len)으로 변환됨
        self.cnn = nn.Conv1d(in_channels=num_features, out_channels=cnn_out_channels, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2)  # 시퀀스 길이를 절반으로 압축

        # [LSTM 계층] 정제된 특징을 바탕으로 장기 시계열 메모리 학습
        self.lstm = nn.LSTM(input_size=cnn_out_channels, hidden_size=lstm_hidden, num_layers=num_layers,
                            batch_first=True, dropout=0.2)
        self.fc = nn.Linear(lstm_hidden, 1)

    def forward(self, x):
        # 1. 1D CNN을 위한 차원 변경: (Batch, Seq, Feature) -> (Batch, Feature, Seq)
        x = x.permute(0, 2, 1)

        # 2. CNN 통과
        x = self.cnn(x)
        x = self.relu(x)
        x = self.pool(x)

        # 3. LSTM을 위한 차원 복구: (Batch, Feature, New_Seq) -> (Batch, New_Seq, Feature)
        x = x.permute(0, 2, 1)

        # 4. LSTM 통과
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])  # 마지막 시퀀스의 출력만 사용하여 SOC 예측
        return out


# 디바이스 설정 및 모델 초기화
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CNN_LSTM(num_features=len(features), cnn_out_channels=32, lstm_hidden=64, num_layers=2).to(device)

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# ---------------------------------------------------------
# 6. 모델 학습 및 Validation 모니터링
# ---------------------------------------------------------
epochs = 30  # 필요에 따라 50이나 100으로 늘리셔도 됩니다.
print("학습 시작...")
for epoch in range(epochs):
    model.train()
    train_loss = 0
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    # 검증(Validation)
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            val_loss += loss.item()

    if (epoch + 1) % 5 == 0:
        print(
            f'Epoch [{epoch + 1}/{epochs}], Train Loss: {train_loss / len(train_loader):.4f}, Val Loss: {val_loss / len(val_loader):.4f}')

# ---------------------------------------------------------
# 7. 최종 Test (5사이클 가혹 조건) 평가 및 시각화용 데이터 복원
# ---------------------------------------------------------
model.eval()
with torch.no_grad():
    X_test_tensor = torch.Tensor(X_test_seq).to(device)
    y_pred_scaled = model(X_test_tensor).cpu().numpy()

# 스케일링 된 값을 다시 실제 SOC 범위(0~100%)로 역변환
y_pred_actual = scaler_y.inverse_transform(y_pred_scaled)
y_test_actual = scaler_y.inverse_transform(y_test_seq)

# 평가지표 계산
mse = mean_squared_error(y_test_actual, y_pred_actual)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test_actual, y_pred_actual)
r2 = r2_score(y_test_actual, y_pred_actual)

print(f"\n[Test Data (Cycle 5) Evaluation Results]")
print(f"MSE  : {mse:.4f}")
print(f"RMSE : {rmse:.4f} %")
print(f"MAE  : {mae:.4f} %")
print(f"R2   : {r2:.4f}")