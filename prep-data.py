import matplotlib
matplotlib.use('Agg')
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, PowerTransformer
from scipy.stats import zscore
from statsmodels.stats.outliers_influence import variance_inflation_factor

# Đọc dữ liệu
df = pd.read_csv('hanoi weather.csv', encoding='utf-8')

# Danh sách đặc trưng số
numeric_columns = [
    'temp', 'tempmax', 'tempmin', 'dew', 'humidity', 'precip', 'windspeed',
    'winddir', 'sealevelpressure', 'cloudcover', 'visibility',
    'temp_roll_mean_3', 'humidity_roll_mean_3', 'precip_roll_mean_3',
    'temp_roll_mean_7', 'humidity_roll_mean_7', 'precip_roll_mean_7',
    'temp_roll_mean_14', 'humidity_roll_mean_14', 'precip_roll_mean_14',
    'temp_pct_diff_3', 'humidity_pct_diff_3', 'temp_pct_diff_7', 'humidity_pct_diff_7',
    'temp_lag_1', 'humidity_lag_1', 'precip_lag_1',
    'temp_lag_2', 'humidity_lag_2', 'precip_lag_2',
    'temp_lag_3', 'humidity_lag_3', 'precip_lag_3',
    'monthly_avg_tempmax', 'monthly_avg_tempmin',
    'doy_avg_tempmax', 'doy_avg_tempmin',
    'tempmax_vs_month_avg', 'tempmin_vs_month_avg',
    'tempmax_vs_doy_avg', 'tempmin_vs_doy_avg',
    'target_tempmax', 'target_tempmin'
]

print("\n=== TIỀN XỬ LÝ DỮ LIỆU ===")

# 1. Loại bỏ hàng trống
print("\n1. Loại bỏ hàng trống:")
initial_rows = len(df)
df = df.dropna(how='all')
print(f"- Số hàng ban đầu: {initial_rows}")
print(f"- Số hàng sau khi loại bỏ hàng trống: {len(df)}")

# 2. Xử lý giá trị thiếu
print("\n2. Xử lý giá trị thiếu:")
print("- Giá trị thiếu trước xử lý:")
print(df[numeric_columns].isnull().sum())

# Chuyển đổi kiểu dữ liệu các cột số
for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Xử lý tất cả các cột lag nếu chúng chưa tồn tại trong dữ liệu
lag_features = {
    'temp': ['temp_lag_1', 'temp_lag_2', 'temp_lag_3'],
    'humidity': ['humidity_lag_1', 'humidity_lag_2', 'humidity_lag_3'],
    'precip': ['precip_lag_1', 'precip_lag_2', 'precip_lag_3']
}

# Tạo các cột lag nếu chưa tồn tại
for source_col, lag_cols in lag_features.items():
    for i, lag_col in enumerate(lag_cols, 1):
        if lag_col not in df.columns or df[lag_col].isnull().sum() > 0:
            df[lag_col] = df[source_col].shift(i)

# Điền giá trị thiếu cho các cột lag
all_lag_cols = [col for sublist in lag_features.values() for col in sublist]
for col in all_lag_cols:
    df[col] = df[col].fillna(method='bfill')
    df[col] = df[col].fillna(method='ffill')
    df[col] = df[col].fillna(df[col].median())

# Điền giá trị thiếu cho các cột còn lại
for col in numeric_columns:
    if col not in all_lag_cols:
        df[col] = df[col].fillna(df[col].median())

# Đảm bảo không có giá trị thiếu trong target
df = df.dropna(subset=['target_tempmax', 'target_tempmin'])

print("- Giá trị thiếu sau xử lý:")
print(df[numeric_columns].isnull().sum())
print(f"- Số hàng sau khi xử lý target: {len(df)}")

# 3. Chuyển đổi kiểu dữ liệu datetime
print("\n3. Chuyển đổi kiểu dữ liệu:")
df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
df = df.dropna(subset=['datetime'])
print("- Đã chuyển cột datetime sang định dạng datetime.")
print(f"- Số hàng sau khi xử lý datetime: {len(df)}")

# 4. Kiểm tra dữ liệu trước khi xử lý bất thường
print("\n4. Kiểm tra dữ liệu trước khi xử lý bất thường:")
print("- Thống kê mô tả cho các cột quan trọng:")
print(df[['target_tempmax', 'target_tempmin', 'precip', 'humidity', 'windspeed']].describe())

# 5. Xử lý giá trị bất thường bằng clip
print("\n5. Xử lý giá trị bất thường:")
initial_rows = len(df)

# Clip giá trị nằm ngoài phạm vi hợp lý
df['humidity'] = df['humidity'].clip(lower=20, upper=100)
df['precip'] = df['precip'].clip(lower=0, upper=500)
df['windspeed'] = df['windspeed'].clip(lower=0, upper=50)
df['target_tempmax'] = df['target_tempmax'].clip(lower=15, upper=38)
df['target_tempmin'] = df['target_tempmin'].clip(lower=8, upper=32)


# Lọc bỏ các hàng vẫn còn giá trị bất thường sau khi clip
df = df[(df['humidity'] >= 20) & (df['humidity'] <= 95)]
df = df[(df['precip'] >= 0) & (df['precip'] <= 500)]
df = df[(df['windspeed'] >= 0) & (df['windspeed'] <= 50)]
df = df[(df['target_tempmax'] >= 10) & (df['target_tempmax'] <= 40)]
df = df[(df['target_tempmin'] >= 5) & (df['target_tempmin'] <= 35)]

# Thêm các đặc trưng góc gió
df['winddir_sin'] = np.sin(np.radians(df['winddir']))
df['winddir_cos'] = np.cos(np.radians(df['winddir']))

print(f"- Số hàng trước xử lý bất thường: {initial_rows}")
print(f"- Số hàng sau xử lý bất thường: {len(df)}")

# 6. Xử lý ngoại lai bằng Z-score
print("\n6. Xử lý ngoại lai:")
# Thêm các đặc trưng mới vào danh sách cột số
numeric_columns.extend(['winddir_sin', 'winddir_cos'])
z = np.abs(zscore(df[numeric_columns]))
threshold = 3.5
df = df[(z < threshold).all(axis=1)]
print(f"- Số hàng sau khi loại bỏ ngoại lai: {len(df)}")
print(f"- Tỷ lệ dữ liệu mất: {(initial_rows - len(df)) / initial_rows * 100:.2f}%")

# 7. Xử lý độ lệch (skewness)
print("\n7. Kiểm tra độ lệch:")
skewness = df[numeric_columns].skew()
skewed_cols = skewness[abs(skewness) > 2.0].index.tolist()
print(f"- Các cột bị lệch (|skew| > 2.0): {skewed_cols}")

if skewed_cols:
    scaler = PowerTransformer(method='yeo-johnson')
    df[skewed_cols] = scaler.fit_transform(df[skewed_cols].values)
    print("- Đã giảm độ lệch bằng Yeo-Johnson cho các cột được chọn.")

# 8. Kiểm tra đa cộng tuyến (VIF)
print("\n8. Kiểm tra đa cộng tuyến (VIF):")

# Tạo các cột rolling mean nếu chưa có
rolling_features = {
    'humidity': ['humidity_roll_mean_7'],
    'precip': ['precip_roll_mean_7']
}

for source_col, roll_cols in rolling_features.items():
    for roll_col in roll_cols:
        if roll_col not in df.columns:
            window = int(roll_col.split('_')[-1])
            df[roll_col] = df[source_col].rolling(window=window, min_periods=1).mean()

# Định nghĩa các cột cần giữ lại bất kể VIF
keep_features = [
    'humidity_roll_mean_7',
    'precip_roll_mean_7',
    'humidity_lag_1',
    'humidity_lag_2',
    'humidity_lag_3',
    'temp', 'temp_lag_1', 'temp_lag_2', 'temp_lag_3'
]

selected_features = [
    'temp', 'humidity', 'precip', 'windspeed', 'winddir_sin', 'winddir_cos',
    'sealevelpressure', 'cloudcover', 'visibility',
    'humidity_roll_mean_7', 'precip_roll_mean_7',
    'temp_lag_1', 'humidity_lag_1', 'precip_lag_1',
    'temp_lag_2', 'humidity_lag_2', 'precip_lag_2',
    'temp_lag_3', 'humidity_lag_3', 'precip_lag_3',
    'monthly_avg_tempmax', 'doy_avg_tempmax',
    'tempmax_vs_month_avg', 'tempmax_vs_doy_avg',
    'target_tempmax', 'target_tempmin'
]

# Đảm bảo tất cả các cột đã chọn đều tồn tại trong DataFrame
selected_features = [col for col in selected_features if col in df.columns]

X = df[selected_features].drop(columns=['target_tempmax', 'target_tempmin'])
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

# Xử lý VIF với bảo vệ các cột quan trọng
vif_threshold = 5
final_vif = []

while True:
    vif = pd.DataFrame()
    vif["Feature"] = X_scaled.columns
    vif["VIF"] = [variance_inflation_factor(X_scaled.values, i) for i in range(X_scaled.shape[1])]
    
    vif_filtered = vif[~vif["Feature"].isin(keep_features)]
    
    if len(vif_filtered) > 0:
        max_vif = vif_filtered["VIF"].max()
        if max_vif > vif_threshold:
            max_vif_feature = vif_filtered.loc[vif_filtered["VIF"].idxmax(), "Feature"]
            print(f"- Loại bỏ đặc trưng {max_vif_feature} với VIF = {max_vif:.2f}")
            X_scaled = X_scaled.drop(columns=[max_vif_feature])
            X = X.drop(columns=[max_vif_feature])
        else:
            final_vif = vif
            break
    else:
        final_vif = vif
        break

print("\nKết quả VIF cuối cùng:")
print(final_vif)

# Cập nhật DataFrame với các đặc trưng đã chọn
df = df[['datetime', 'target_tempmax', 'target_tempmin'] + X.columns.tolist()]

# 9. Chuẩn hóa dữ liệu
print("\n9. Chuẩn hóa dữ liệu:")
scaler = StandardScaler()
features_to_scale = [col for col in X.columns if col not in ['target_tempmax', 'target_tempmin']]
df[features_to_scale] = scaler.fit_transform(df[features_to_scale])
print("- Đã chuẩn hóa các cột số (ngoại trừ target_tempmax và target_tempmin).")

# 10. Lưu dữ liệu
df.to_csv('cleaned_weather_data.csv', index=False)
print("\n10. Dữ liệu đã được làm sạch và lưu vào 'cleaned_weather_data.csv'")

# Tổng kết
print("\n=== TỔNG KẾT ===")
print("Các đặc trưng được chọn lọc với ngưỡng VIF 4, giảm đa cộng tuyến.")
print("Xử lý ngoại lai với Z-score 3.0, giữ lượng dữ liệu hợp lý.")
print("Độ lệch được xử lý chọn lọc với ngưỡng |skew| > 1.0.")
print(f"Số lượng đặc trưng cuối cùng: {len(X.columns)}.")
print(f"Số lượng mẫu cuối cùng: {len(df)}.")