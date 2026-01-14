# ==========================================
# 1. train_model.py (学習とモデル保存)
# ==========================================

# train_model.py
import pandas as pd
from xgboost import XGBRegressor
import joblib

# CSV ファイル名
MAIN_CSV = 'Osaka Prefecture_20231_20244.csv'
MASTER_CSV = 'Osaka Prefecture_Master.csv'
MODEL_FILE = 'xgb_price_model.joblib'

# データ読み込み
master = pd.read_csv(MASTER_CSV, encoding='utf-8')
df = pd.read_csv(MAIN_CSV, encoding='utf-8')

# 必要列の準備
feature_cols = [
    '市町村コード', '最寄駅コード', '最寄駅：距離（分）',
    '延床面積（㎡）', '築年数',
    '方位コード', '種類コード', '前面道路：幅員（ｍ）'
]
X = df[feature_cols]
y = df['取引価格（総額）']

# モデル学習
model = XGBRegressor(
    objective='reg:squarederror',
    n_estimators=100,
    learning_rate=0.1,
    max_depth=6,
    random_state=42
)
model.fit(X, y)

# 学習済みモデルを保存
joblib.dump(model, MODEL_FILE)
print(f"モデルを {MODEL_FILE} に保存しました。")
