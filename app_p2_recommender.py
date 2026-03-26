import streamlit as st
import pandas as pd
import pickle
import joblib

# --- 1. CẤU HÌNH & LOAD DATA ---
st.set_page_config(page_title="Nhà Tốt - Gợi ý & Phân cụm", layout="wide")

@st.cache_resource
def load_data_p2():
    df = pd.read_csv('nhatot_app_display.csv', encoding='utf-8-sig') 
    df.columns = [str(c).strip().lower() for c in df.columns]
    
    # Bảo hiểm cho Quận và Tiêu đề
    mapping = {
        'quan_y': 'quan',
        'quan_x': 'quan',
        'tieu_de_y': 'tieu_de',
        'tieu_de_x': 'tieu_de'
    }
    
    for old_name, new_name in mapping.items():
        if old_name in df.columns:
            df = df.rename(columns={old_name: new_name})
            
    with open('nha_hybrid_sim.pkl', 'rb') as f:
        matrix = pickle.load(f)
    kmeans = joblib.load('kmeans_model_project2.pkl')
    
    return df, matrix, kmeans

df, hybrid_matrix, kmeans_model = load_data_p2()

# --- 2. GIAO DIỆN SIDEBAR ---
st.sidebar.image("banner_nhatot.png", use_container_width=True)
menu = ["Giới thiệu dự án", "Khảo sát nhu cầu người dùng", "Gợi ý nhà tương đồng", "Phân tích phân khúc (K-Means)", "Thông tin nhóm"]
choice = st.sidebar.selectbox("Danh mục", menu)

# --- 3. XỬ LÝ CÁC LỰA CHỌN ---

if choice == "Giới thiệu dự án":
    st.title("🌟 Hệ thống Gợi ý Bất động sản Thông minh")
    st.image("banner_nhatot.png", use_container_width=True)
    st.write("""
    ### Giải pháp cá nhân hóa trải nghiệm người dùng:
    - **Thuật toán Hybrid:** Kết hợp sự tương đồng về nội dung (40%), giá cả (30%) và vị trí (30%).
    - **Phân cụm K-Means:** Tự động phân loại nhà đất vào các nhóm đặc trưng.
    - **Tốc độ xử lý:** Phản hồi kết quả ngay lập tức nhờ kỹ thuật tính toán ma trận sẵn.
    """)

elif choice == "Khảo sát nhu cầu người dùng":
    st.title("👤 Khảo sát nhu cầu khách hàng")
    st.write("Hãy cho chúng tôi biết thêm về bạn để nhận được gợi ý phù hợp:")
    
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Tuổi của bạn:", min_value=18, max_value=80, value=35)
        income = st.selectbox("Thu nhập hàng tháng:", ["Dưới 15 triệu", "15 - 30 triệu", "30 - 50 triệu", "Trên 50 triệu"])
    with col2:
        status = st.selectbox("Tình trạng hôn nhân:", ["Độc thân", "Đã kết hôn (chưa con)", "Đã kết hôn (có con)"])
        purpose = st.radio("Mục đích mua nhà:", ["Để ở", "Đầu tư"], horizontal=True)

    if st.button("Xác nhận thông tin"):
        st.success("Cảm ơn bạn! Dựa trên thông tin này, đây là những căn nhà dành cho bạn:")
        
        
        if income == "Trên 50 triệu" or purpose == "Đầu tư":
            target_segment = "Cao cấp"
        else:
            target_segment = "Phổ thông"

        st.info(f"💎 **Đề xuất:** Phân khúc {target_segment}")
        
        # Tìm nhà có chữ 'Phổ thông' hoặc 'Cao cấp' trong cột segment_name
        recommend_list = df[df['segment_name'].str.contains(target_segment, case=False, na=False)].sample(3)
        
        if not recommend_list.empty:
            cols_rec = st.columns(3)
            for i, (idx, house) in enumerate(recommend_list.iterrows()):
                with cols_rec[i]:
                    st.write(f"🏠 **{house['tieu_de'][:40]}...**")
                    st.write(f"💰 Giá: **{house['gia_ban_trieu']} tr**")
                
                    # SỬA DÒNG NÀY:
                    quan_val = house['quan']
                    # Nếu quan_val vẫn là Series, lấy giá trị đầu tiên
                    display_quan = quan_val.iloc[0] if hasattr(quan_val, 'iloc') else quan_val
                    st.caption(f"📍 {display_quan}")
        else:
            st.warning("Hiện tại chưa tìm thấy nhà tiêu biểu, mời bạn xem ở trang Gợi ý nhà nhé!")

elif choice == "Gợi ý nhà tương đồng":
    st.title("🎯 Tìm căn nhà phù hợp nhất với bạn")
    
    st.subheader("🔍 Tìm kiếm theo đặc điểm riêng")
    user_search = st.text_input("Ví dụ: hẻm xe hơi, sân thượng, Quận 1...", placeholder="Nhập nhu cầu của bạn...")
    
    if user_search:
        # 1. Tách các từ khóa dựa trên dấu phẩy (ví dụ: 'hẻm xe hơi, 7' -> ['hẻm xe hơi', '7'])
        keywords = [k.strip().lower() for k in user_search.split(',')]
        
        # 2. Bắt đầu với toàn bộ dữ liệu
        search_results = df.copy()
        
        # 3. Lọc dần dần qua từng từ khóa (Logic AND)
        for k in keywords:
            search_results = search_results[search_results['tieu_de'].str.contains(k, case=False, na=False)]
        
        # 4. Hiển thị kết quả
        if not search_results.empty:
            st.write(f"Tìm thấy {len(search_results)} căn phù hợp với từ khóa '{user_search}':")
            
            # Xử lý trùng cột (nếu có)
            display_df = search_results.loc[:, ~search_results.columns.duplicated()]
            
            # Kiểm tra xem các cột này có tồn tại trong file của chị không nhé
            cols_to_show = ['tieu_de', 'gia_ban_trieu', 'quan', 'segment_name']
            # Chỉ lọc những cột thực sự có trong dataframe để tránh lỗi
            existing_cols = [c for c in cols_to_show if c in display_df.columns]
            
            st.dataframe(display_df[existing_cols].head(10))
        else:
            st.warning("Không tìm thấy căn nhà nào khớp với tất cả các từ khóa trên.")
    
    st.write("---")
    st.subheader("🏠 Gợi ý dựa trên căn nhà mẫu")
    house_options = df[['tieu_de']].copy()
    selected_house = st.selectbox("Chọn căn nhà mẫu:", house_options.index, 
                                  format_func=lambda x: house_options.loc[x, 'tieu_de'])

    if selected_house is not None:
        curr = df.iloc[selected_house]
        st.info(f"📍 **Bạn đang xem:** {curr['tieu_de']}  \n💰 **Giá:** {curr['gia_ban_trieu']} triệu | **Phân khúc:** {curr.get('segment_name', 'N/A')}")

        sim_scores = list(enumerate(hybrid_matrix[selected_house]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:6]

        cols = st.columns(5)
        for i, (idx, score) in enumerate(sim_scores):
            match = df.iloc[idx]
            with cols[i]:
                st.metric("Độ tương đồng", f"{score*100:.1f}%")
                st.write(f"**{match['tieu_de'][:50]}...**")
                st.caption(f"💎 {match.get('segment_name', 'N/A')}")
                st.write(f"💰 **{match['gia_ban_trieu']} tr**")
                st.write(f"📍 {match.get('quan', 'N/A')}")
                if st.button(f"Xem chi tiết ID {idx}", key=f"btn_{idx}"):
                    # Hiện tiêu đề nếu không có content
                    st.write(f"Chi tiết: {match['tieu_de']}")

elif choice == "Phân tích phân khúc (K-Means)":
    st.title("📊 Phân tích đặc trưng các phân khúc thị trường")
    col_chart1, col_chart2 = st.columns(2)
    with col_chart1:
        st.write("#### Số lượng nhà theo từng Cụm")
        cluster_counts = df['cluster_km'].value_counts().sort_index()
        st.bar_chart(cluster_counts)
    with col_chart2:
        st.write("#### Giá trung bình theo từng Cụm (triệu đồng)")
        avg_price = df.groupby('cluster_km')['gia_ban_trieu'].mean()
        st.line_chart(avg_price)
    st.write("#### 📋 Bảng dữ liệu chi tiết theo phân khúc")
    df_display = df.loc[:, ~df.columns.duplicated()]
    st.dataframe(df_display[['tieu_de', 'gia_ban_trieu', 'quan', 'cluster_km', 'segment_name']].head(20))

else:
    st.title("👥 Thông tin thực hiện")
    st.write("### Danh sách thành viên nhóm:")
    member_data = {
        "Họ và tên": ["Nguyễn Lý Kim Ngân", "Phan Yến Nhi", "Trương Đình Huy Du"],
        "Email": ["ngan.nguyen.287@gmail.com", "nhiphan2427@gmail.com", "truongdinhhuydu123@gmail.com"]
    }
    st.table(member_data)
    st.write("---")
    st.write("**Dự án:** Capstone Project - Data Science")
    st.write("**Giảng viên:** Khuất Thùy Phương | **Trường:** ĐH Khoa học Tự nhiên")