import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# ---------------------------------------------------------
# 1. 데이터 로드 및 정답지(Target) 생성 (사이클별 dt 반영 전류적산법)
# ---------------------------------------------------------
df = pd.read_csv(r'C:\Users\CENOTech\PycharmProjects\PythonProject26\data\5cycle_merged_data.csv')
df['TimeStamp'] = pd.to_datetime(df['TimeStamp'])  # 시각화를 위해 datetime 변환

# 사이클 컬럼명 확인
cycle_col = 'Cycle' if 'Cycle' in df.columns else 'cycle'

df['dt'] = df.groupby(cycle_col)['TimeStamp'].diff().dt.total_seconds().fillna(0)

# 4S1P 팩 총 용량 (LG INR21700M52VT: 5.2Ah) -> 초 단위 쿨롱(As) 변환
CAPACITY_AS = 5.2 * 3600

# 사이클별 누적 오차(Drift) 방지를 위한 캘리브레이션 함수 정의
def apply_coulomb_counting(cycle_data):
    # 1) 해당 사이클의 첫 전압을 기준으로 초기 SOC(0~100%) 추정
    init_v = cycle_data['Stack Voltage'].iloc[0]
    init_soc = np.clip(((init_v - 12.0) / (16.8 - 12.0) * 100), 0, 100)

    # 2) 전류적산 (Ah Integration)
    # 충전/방전 부호에 맞춰 그대로 누적
    accumulated_charge = (cycle_data['Current'] * cycle_data['dt']).cumsum()

    # 3) 최종 SOC 계산
    cycle_data['SOC_True'] = init_soc + (accumulated_charge / CAPACITY_AS) * 100
    return cycle_data

# 사이클별로 함수를 개별 적용하여 누적 에러 차단 (include_groups=False 추가로 경고 해결)
df = df.groupby(cycle_col, group_keys=False).apply(apply_coulomb_counting)

# 노이즈로 인한 잔량 오버플로우 방지 (0 ~ 100% 사이로 제한)
df['SOC_True'] = df['SOC_True'].clip(0, 100)

features = ['Cell 1 Voltage', 'Cell 2 Voltage', 'Cell 3 Voltage', 'Cell 4 Voltage', 'Current']
target = 'SOC_True'

# ---------------------------------------------------------
# 2. 시계열 순차 분할
# ---------------------------------------------------------
train_df = df[df[cycle_col].isin([1, 2, 3])].copy()
val_df = df[df[cycle_col] == 4].copy()
test_df = df[df[cycle_col] == 5].copy()

# ---------------------------------------------------------
# 3. 데이터 스케일링
# ---------------------------------------------------------
scaler_X = StandardScaler()
scaler_y = StandardScaler()

train_X_scaled = scaler_X.fit_transform(train_df[features])
train_y_scaled = scaler_y.fit_transform(train_df[[target]])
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
        ys.append(y[i + seq_length])
    return np.array(xs), np.array(ys)


SEQ_LENGTH = 30
X_train_seq, y_train_seq = create_sequences(train_X_scaled, train_y_scaled, SEQ_LENGTH)
X_val_seq, y_val_seq = create_sequences(val_X_scaled, val_y_scaled, SEQ_LENGTH)
X_test_seq, y_test_seq = create_sequences(test_X_scaled, test_y_scaled, SEQ_LENGTH)

batch_size = 256
train_loader = DataLoader(TensorDataset(torch.Tensor(X_train_seq), torch.Tensor(y_train_seq)), batch_size=batch_size,
                          shuffle=True)
val_loader = DataLoader(TensorDataset(torch.Tensor(X_val_seq), torch.Tensor(y_val_seq)), batch_size=batch_size,
                        shuffle=False)

# ---------------------------------------------------------
# 5. 1D CNN + LSTM 모델 정의
# ---------------------------------------------------------
class CNN_LSTM(nn.Module):
    def __init__(self, num_features, cnn_out_channels, lstm_hidden, num_layers):
        super(CNN_LSTM, self).__init__()
        self.cnn = nn.Conv1d(in_channels=num_features, out_channels=cnn_out_channels, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.lstm = nn.LSTM(input_size=cnn_out_channels, hidden_size=lstm_hidden, num_layers=num_layers,
                            batch_first=True, dropout=0.2)
        self.fc = nn.Linear(lstm_hidden, 1)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.cnn(x)
        x = self.relu(x)
        x = self.pool(x)
        x = x.permute(0, 2, 1)
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CNN_LSTM(num_features=len(features), cnn_out_channels=32, lstm_hidden=64, num_layers=2).to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# ---------------------------------------------------------
# 6. 모델 학습
# ---------------------------------------------------------
epochs = 30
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
# 7. 최종 Test 데이터(Cycle 5) 평가
# ---------------------------------------------------------
model.eval()
with torch.no_grad():
    X_test_tensor = torch.Tensor(X_test_seq).to(device)
    y_pred_scaled = model(X_test_tensor).cpu().numpy()

y_pred_actual = scaler_y.inverse_transform(y_pred_scaled)
y_test_actual = scaler_y.inverse_transform(y_test_seq)

mse = mean_squared_error(y_test_actual, y_pred_actual)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test_actual, y_pred_actual)
r2 = r2_score(y_test_actual, y_pred_actual)

print(f"\n[Test Data (Cycle 5) Evaluation Results]")
print(f"MSE  : {mse:.4f}")
print(f"RMSE : {rmse:.4f} %")
print(f"MAE  : {mae:.4f} %")
print(f"R2   : {r2:.4f}")

# ---------------------------------------------------------
# 8. [NEW] 결과 시각화 (그래프 그리기)
# ---------------------------------------------------------
time_stamps = test_df['TimeStamp'].iloc[SEQ_LENGTH:].values
currents = test_df['Current'].iloc[SEQ_LENGTH:].values

fig, ax1 = plt.subplots(figsize=(12, 6))

# SOC 그래프 (좌측 Y축)
color_true = '#1f77b4'  # 파란색 (실제 SOC)
color_pred = '#d62728'  # 빨간색 점선 (예측 SOC)
ax1.set_xlabel('Time', fontsize=12)
ax1.set_ylabel('State of Charge (SOC %)', color='black', fontsize=12, fontweight='bold')
ax1.plot(time_stamps, y_test_actual, color=color_true, linewidth=2.5, label='True SOC (Ah Integration)')
ax1.plot(time_stamps, y_pred_actual, color=color_pred, linewidth=2, linestyle='--', label='Predicted SOC (1D CNN-LSTM)')
ax1.tick_params(axis='y', labelcolor='black')
ax1.grid(True, linestyle='--', alpha=0.6)

# Current 그래프 (우측 Y축 - 충전 중단 등의 가혹 조건을 보여줌)
ax2 = ax1.twinx()
color_curr = '#2ca02c'  # 초록색 (전류)
ax2.set_ylabel('Current (A)', color=color_curr, fontsize=12, fontweight='bold')
ax2.plot(time_stamps, currents, color=color_curr, linewidth=1, alpha=0.3, label='Current (Load Disturbance)')
ax2.tick_params(axis='y', labelcolor=color_curr)

# X축 시간 포맷 맞추기
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))

# 타이틀 및 범례 설정
plt.title(f'Cycle 5 Robustness Test: True SOC vs Predicted SOC\n(RMSE: {rmse:.4f}%, R2: {r2:.4f})',
          fontsize=16, fontweight='bold', pad=15)
ax1.legend(loc='center left', bbox_to_anchor=(0.02, 0.85))
ax2.legend(loc='center left', bbox_to_anchor=(0.02, 0.75))

fig.tight_layout()

# 이미지 저장
save_path = 'cycle5_soc_prediction_plot_coulomb_2.png'
plt.savefig(save_path, dpi=300)
print(f"\n그래프가 저장되었습니다: {save_path}")

plt.show()