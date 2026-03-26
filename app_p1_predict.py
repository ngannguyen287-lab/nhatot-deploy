import streamlit as st
import pandas as pd
import joblib
import re
from utils import detect_house_anomalies_ensemble

# --- 1. CẤU HÌNH TRANG ---
st.set_page_config(page_title="Nhà Tốt - Dự đoán & Bất thường", layout="wide")

# --- 2. LOAD MODEL & DỮ LIỆU ---
@st.cache_resource
def load_models():
    model = joblib.load('rf_model_project1.pkl')
    data = pd.read_csv('nhatot_app_display.csv')
    data.columns = [str(c).strip().lower() for c in data.columns]
    
    # Đồng bộ tên cột để dùng cho cả logic hiển thị và model
    if 'quan_y' in data.columns:
        data = data.rename(columns={'quan_y': 'quan_name'})
    if 'quan_x' in data.columns:
        data = data.rename(columns={'quan_x': 'quan_code'})
    
    # Quan trọng: Tạo cột 'quan' giả để Admin không lỗi
    if 'quan_name' in data.columns:
        data['quan'] = data['quan_name']
        
    return model, data

rf_model, df = load_models()
# Model đòi hỏi tên cột là 'quan' chứ không phải 'quan_code'
cols_standard = ['quan', 'phuong', 'house_type', 'legal_status', 'dien_tich_m2', 'width', 'n_bedroom', 'n_toilet']

# --- 3. GIAO DIỆN SIDEBAR ---
st.sidebar.image("banner_nhatot.png", use_container_width=True)
menu = ["Vấn đề kinh doanh", "Dự đoán & Kiểm tra", "Phân tích nội bộ (Admin)", "Thông tin nhóm"]
choice = st.sidebar.selectbox("Danh mục", menu)

# --- 4. XỬ LÝ LỰA CHỌN ---
if choice == "Vấn đề kinh doanh":
    st.title("🏠 Bài toán: Dự đoán giá & Phát hiện tin đăng ảo")
    st.write("""
    ### Tại sao cần hệ thống này?
    - **Người mua:** Tránh bị lừa bởi các tin đăng giá quá rẻ (tin ảo) hoặc thông số bất thường.
    - **Người bán:** Biết được mức giá hợp lý dựa trên dữ liệu thực tế thị trường.
    - **Hệ thống:** Tự động lọc dữ liệu rác để đảm bảo uy tín cho sàn giao dịch Nhà Tốt.
    """)

elif choice == "Dự đoán & Kiểm tra":
    st.title("🔍 Công cụ Dự đoán & Kiểm tra Bất thường")
    col1, col2 = st.columns(2)
    with col1:
        st.info("### Nhập thông số căn nhà")
        tieu_de = st.text_input("Tiêu đề", placeholder="Ví dụ: Bán nhà Quận 1...", key="in_t")
        phuong_data = {
            "Bình Thạnh": ["Phường 1", "Phường 2", "Phường 3", "Phường 15", "Phường 25"],
            "Gò Vấp": ["Phường 1", "Phường 5", "Phường 10", "Phường 17"],
            "Phú Nhuận": ["Phường 1", "Phường 2", "Phường 9", "Phường 15"]
        }
        q_name = st.selectbox("Quận", list(phuong_data.keys()), key="sel_q")
        p_label = st.selectbox("Phường", options=phuong_data[q_name], key="sel_p")
        dt = st.number_input("Diện tích (m2)", min_value=1.0, value=50.0)
        wd = st.number_input("Rộng (m)", min_value=1.0, value=4.0)
        bed = st.number_input("Phòng ngủ", min_value=0, value=2)
        wc = st.number_input("Toilet", min_value=0, value=2)
        type_opts = {0: "Nhà hẻm", 1: "Nhà mặt tiền", 2: "Biệt thự/Villas"}
        h_type = st.selectbox("Loại nhà", list(type_opts.values()))
        legal_opts = {0: "Đã có sổ đỏ/sổ hồng", 1: "Đang chờ sổ", 2: "Giấy tờ khác"}
        l_status = st.selectbox("Pháp lý", list(legal_opts.values()))
        price_in = st.number_input("Giá định đăng (Triệu VNĐ)", min_value=10)

    with col2:
        st.success("### Kết quả phân tích")
        if st.button("Kiểm tra ngay"):
            # Kiểm tra tiêu đề
            match = re.search(r'quận\s+([\w\s]+)', tieu_de.lower())
            if match:
                f_text = match.group(1).strip()
                # Kiểm tra xem tên quận trong tiêu đề có nằm trong tên quận đã chọn không
                if f_text not in q_name.lower():
                    st.error(f"🚨 Sai khớp địa điểm! Tiêu đề nhắc đến '{f_text}' nhưng bạn chọn {q_name}")

            # Chuẩn bị data
            q_map = {"Bình Thạnh": 0, "Gò Vấp": 1, "Phú Nhuận": 2}
            def get_k(d, v): return [k for k, val in d.items() if val == v][0]

            input_data = {
                'quan': q_map.get(q_name, 0),
                'phuong': 5,
                'house_type': get_k(type_opts, h_type),
                'legal_status': get_k(legal_opts, l_status),
                'dien_tich_m2': dt,
                'width': wd,
                'n_bedroom': bed,
                'n_toilet': wc
            }
            X_test = pd.DataFrame([input_data])[cols_standard]
            
            try:
                g_pred = rf_model.predict(X_test)[0]
                st.metric("Giá dự báo thị trường", f"{g_pred:,.0f} Triệu")
                
                penalty = 0
                diff = abs(price_in - g_pred) / g_pred
                if diff > 0.50: penalty += 60 
                elif diff > 0.20: penalty += 40

                df_q = df[df['quan_name'] == q_name]
                if not df_q.empty:
                    q1, q3 = df_q['gia_ban_trieu'].quantile(0.25), df_q['gia_ban_trieu'].quantile(0.75)
                    iqr = q3 - q1
                    if price_in < (q1 - 1.5*iqr) or price_in > (q3 + 1.5*iqr): penalty += 30
                
                if (price_in / dt) < 50: penalty += 40 
                
                rel = max(0, 100 - penalty)
                st.subheader(f"📊 Độ tin cậy: {rel}/100")
                if rel >= 70: st.success("✅ TIN CẬY CAO")
                elif rel >= 40: st.warning("⚠️ TRUNG BÌNH")
                else: st.error("🚨 TIN CẬY THẤP")
                
                if rel == 0:
                    st.balloons() # Đưa xuống cuối để không bị lỗi hiển thị

            except Exception as e:
                st.error(f"Lỗi: {e}")

elif choice == "Phân tích nội bộ (Admin)":
    st.title("🛡️ Bảng điều khiển Quản trị hệ thống")
    st.write("Dưới đây là phân tích tổng quan và danh sách các tin đăng có dấu hiệu bất thường.")

    # --- 1. SỬA LỖI & CHUẨN BỊ DỮ LIỆU ---
    df_for_model = df.copy()
    quan_map = {"Bình Thạnh": 0, "Gò Vấp": 1, "Phú Nhuận": 2}
    
    # Ép dữ liệu về số để Model hiểu (giống như trang Dự đoán)
    # Model đòi feature tên là 'quan' nên mình phải map từ quan_name sang số
    if 'quan_name' in df_for_model.columns:
        df_for_model['quan'] = df_for_model['quan_name'].map(quan_map).fillna(0)
    
    # Bảo hiểm các cột khác để model predict không báo lỗi
    for col in ['phuong', 'house_type', 'legal_status']:
        if col in df_for_model.columns and df_for_model[col].dtype == 'object':
            df_for_model[col] = 5

    try:
        # Chạy hàm Ensemble phát hiện bất thường từ utils.py
        # df: dữ liệu gốc (có chữ) | model: Random Forest | df_for_model: dữ liệu số
        df_abnormal_all = detect_house_anomalies_ensemble(df, rf_model, df_for_model[cols_standard])
        
        # Thêm cột phân loại: 'Tin ảo' nếu anomaly_score > 60, ngược lại là 'Uy tín'
        df_abnormal_all['status'] = df_abnormal_all['anomaly_score'].apply(lambda x: 'Tin ảo' if x > 60 else 'Uy tín')

        # --- 2. THÊM BIỂU ĐỒ PHÂN TÍCH (VỊ TRÍ MỚI) ---
        st.write("### 📊 Tổng quan tin đăng")
        
        # Tạo 2 cột để đặt 2 biểu đồ nằm ngang
        col1, col2 = st.columns(2)
        
        with col1:
            # BIỂU ĐỒ 1: Số lượng Tin ảo theo từng Quận
            st.write("**Số lượng Tin đăng bất thường (Tin ảo) theo Quận**")
            
            # Chỉ lấy các tin được phân loại là 'Tin ảo'
            df_chart1 = df_abnormal_all[df_abnormal_all['status'] == 'Tin ảo']
            # Đếm số lượng tin theo quan_name (chọn cột quan_name để hiển thị tên quận)
            chart1_data = df_chart1.groupby('quan_name').size().reset_index(name='Số lượng')
            
            # Dùng st.bar_chart có sẵn của Streamlit, nhanh và đẹp
            # Chỉ định x là tên quận, y là số lượng
            st.bar_chart(chart1_data.set_index('quan_name'), y='Số lượng', color="#ff4b4b")
            
        with col2:
            # BIỂU ĐỒ 2: Tỷ lệ Tin ảo vs. Tin uy tín (Dùng biểu đồ Bánh)
            st.write("**Tỷ lệ Tin đăng trên hệ thống**")
            # Đếm tổng số lượng theo status
            chart2_data = df_abnormal_all.groupby('status').size()
            
            # Streamlit không có st.pie_chart sẵn, nên mình dùng thư viện plotly
            # (Thư viện này Streamlit hỗ trợ rất tốt)
            import plotly.express as px
            # Dùng status làm tên miếng bánh, values là số lượng
            fig = px.pie(values=chart2_data.values, names=chart2_data.index, 
                         color_discrete_map={'Tin ảo':'#ff4b4b', 'Uy tín':'#29b5e8'})
            
            # Ẩn chú thích (Legend) để biểu đồ trông gọn gàng hơn
            fig.update_layout(showlegend=False)
            # Hiển thị tỷ lệ phần trăm ngay trên miếng bánh
            fig.update_traces(textposition='inside', textinfo='percent+label')
            
            st.plotly_chart(fig, use_container_width=True)

        # --- 3. ĐẨY CÁI BẢNG XUỐNG DƯỚI (VỊ TRÍ CŨ) ---
        st.write("---")
        st.write("### 📋 Danh sách 10 tin đăng cần kiểm tra ngay")
        # Sắp xếp theo anomaly_score từ cao xuống thấp và lấy top 10
        top10_abnormal = df_abnormal_all.sort_values(by='anomaly_score', ascending=False).head(10)
        st.dataframe(top10_abnormal)
        
    except Exception as e:
        # Nếu có lỗi gì (KeyError, ValueError...), máy sẽ hiện thông báo ở đây
        st.error(f"Lỗi khi xử lý dữ liệu hàng loạt: {e}")

else:
    st.title("👥 Thông tin thực hiện")
    member_data = {
        "Họ và tên": ["Nguyễn Lý Kim Ngân", "Phan Yến Nhi", "Trương Đình Huy Du"],
        "Email": ["ngan.nguyen.287@gmail.com", "nhiphan2427@gmail.com", "truongdinhhuydu123@gmail.com"]
    }
    st.table(member_data)
    st.write("---")
    st.write("**Giảng viên hướng dẫn:** Khuất Thùy Phương")
    st.write("**Trường:** Trung tâm Tin học - ĐH Khoa học Tự nhiên")
