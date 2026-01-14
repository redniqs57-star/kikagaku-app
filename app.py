# app.py
import streamlit as st
import pandas as pd
import joblib


# モデルとマッピング用 CSV
MODEL_FILE = 'xgb_price_model.joblib'
MAIN_CSV = 'Osaka Prefecture_20231_20244.csv'
MASTER_CSV = 'Osaka Prefecture_Master.csv'

# 起動時に一度だけモデルをロード
@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)

# マスタデータをロードしてマッピング表を生成
@st.cache_data
def load_master(path: str):
    master = pd.read_csv(path, encoding='utf-8')
    city_map = master[['市町村コード','市町村']].drop_duplicates().rename(columns={'市町村コード':'市町村コード','市町村':'市町村名'})
    station_map = master[['最寄駅コード','最寄駅']].drop_duplicates().rename(columns={'最寄駅コード':'最寄駅コード','最寄駅':'最寄駅名'})
    orient_map = master[['方位コード','前面道路方位']].drop_duplicates().rename(columns={'方位コード':'方位コード','前面道路方位':'前面道路方位'})
    type_map = master[['種類コード','前面道路種類']].drop_duplicates().rename(columns={'種類コード':'種類コード','前面道路種類':'前面道路種類'})
    return city_map, station_map, orient_map, type_map


def main():
    st.title("住宅価格予測アプリ（XGBoost, 保存モデル利用）")

    # マッピング表
    city_map, station_map, orient_map, type_map = load_master(MASTER_CSV)
    # モデル
    model = load_model()

    # サイドバー: 数値入力
    st.sidebar.header("入力パラメータ（数値）")
    distance = st.sidebar.slider('最寄駅からの距離（分）', 1, 150, 10)
    area = st.sidebar.slider('延床面積（㎡）', 10, 1000, 100)
    age = st.sidebar.slider('築年数', 0, 100, 30)
    width = st.sidebar.slider('前面道路：幅員（ｍ）', 1.0, 20.0, 5.0)

    # メイン画面: プルダウン選択
    municipality = st.selectbox('市町村', city_map['市町村名'].tolist())
    station = st.selectbox('最寄駅', station_map['最寄駅名'].tolist())
    orientation = st.selectbox('前面道路方位', orient_map['前面道路方位'].tolist())
    road_type = st.selectbox('前面道路種類', type_map['前面道路種類'].tolist())

    # ラベル→コード変換
    muni_code = int(city_map[city_map['市町村名']==municipality]['市町村コード'].iloc[0])
    station_code = int(station_map[station_map['最寄駅名']==station]['最寄駅コード'].iloc[0])
    orient_code = int(orient_map[orient_map['前面道路方位']==orientation]['方位コード'].iloc[0])
    type_code = int(type_map[type_map['前面道路種類']==road_type]['種類コード'].iloc[0])

    # 予測用 DF 作成
    input_df = pd.DataFrame({
        '市町村コード':[muni_code],
        '最寄駅コード':[station_code],
        '最寄駅：距離（分）':[distance],
        '延床面積（㎡）':[area],
        '築年数':[age],
        '方位コード':[orient_code],
        '種類コード':[type_code],
        '前面道路：幅員（ｍ）':[width]
    })

    # 予測ボタン
    if st.button('価格を予測'):
        pred = model.predict(input_df)[0]
        st.subheader('予測取引価格')
        st.write(f"{pred:,.0f} 円")

if __name__ == '__main__':
    main()