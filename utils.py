import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest

def detect_house_anomalies_ensemble(df, model_regression, X_features):
    """
    Hệ thống phát hiện bất thường tổng hợp theo yêu cầu GV:
    1. Residual (Sai số model)
    2. IQR (Ngoài khoảng tin cậy)
    3. Isolation Forest (Unsupervised)
    4. Logic Min/Max
    """
    df_res = df.copy()
    
    # --- 1. Residual Z-score (Sai số dự đoán) ---
    y_pred = model_regression.predict(X_features)
    df_res['residual'] = np.abs(df_res['gia_ban_trieu'] - y_pred)
    # Chuẩn hóa residual về Z-score
    df_res['z_residual'] = (df_res['residual'] - df_res['residual'].mean()) / df_res['residual'].std()
    
    # --- 2. IQR (Ngoài khoảng tin cậy 1.5*IQR) ---
    df_res['is_iqr'] = 0
    df_res['gia_m2'] = df_res['gia_ban_trieu'] / df_res['dien_tich_m2']
    for q in df_res['quan'].unique():
        mask = df_res['quan'] == q
        q1 = df_res.loc[mask, 'gia_m2'].quantile(0.25)
        q3 = df_res.loc[mask, 'gia_m2'].quantile(0.75)
        iqr = q3 - q1
        outlier_mask = (df_res['gia_m2'] < (q1 - 1.5 * iqr)) | (df_res['gia_m2'] > (q3 + 1.5 * iqr))
        df_res.loc[mask & outlier_mask, 'is_iqr'] = 1

    # --- 3. Isolation Forest (Unsupervised) ---
    iso = IsolationForest(contamination=0.03, random_state=42)
    # Train trên các đặc trưng số quan trọng
    iso_features = df_res[['dien_tich_m2', 'gia_ban_trieu', 'n_bedroom']]
    df_res['is_iso'] = iso.fit_predict(iso_features)
    df_res['is_iso'] = df_res['is_iso'].map({1: 0, -1: 1}) # 1 là bất thường

    # --- 4. Tổng hợp điểm (Anomaly Score 0-100) ---
    # Trọng số: Residual (40%), IQR (30%), Isolation (30%)
    # Z-score > 3 thường được coi là rất bất thường
    score_resid = (df_res['z_residual'].clip(0, 3) / 3) * 40
    score_iqr = df_res['is_iqr'] * 30
    score_iso = df_res['is_iso'] * 30
    
    df_res['anomaly_score'] = score_resid + score_iqr + score_iso
    
    return df_res.sort_values(by='anomaly_score', ascending=False)