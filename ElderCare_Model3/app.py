import streamlit as st
import pandas as pd
import numpy as np
import joblib
import gspread
from oauth2client.service_account import ServiceAccountCredentials
import uuid
import plotly.express as px  # สำหรับทำ Visualization

# =====================================
# 1. DATABASE & COORDS CONFIG
# =====================================
BKK_DISTRICTS_COORDS = {
    "พระนคร": {"lat": 13.7542, "long": 100.4930}, "ดุสิต": {"lat": 13.7768, "long": 100.5204},
    "หนองจอก": {"lat": 13.8554, "long": 100.8643}, "บางรัก": {"lat": 13.7283, "long": 100.5270},
    "บางเขน": {"lat": 13.8738, "long": 100.5963}, "บางกะปิ": {"lat": 13.7658, "long": 100.6471},
    "ปทุมวัน": {"lat": 13.7444, "long": 100.5234}, "ป้อมปราบศัตรูพ่าย": {"lat": 13.7580, "long": 100.5131},
    "พระโขนง": {"lat": 13.7022, "long": 100.6016}, "มีนบุรี": {"lat": 13.8138, "long": 100.7210},
    "ลาดกระบัง": {"lat": 13.7223, "long": 100.7825}, "ยานนาวา": {"lat": 13.6963, "long": 100.5431},
    "สัมพันธวงศ์": {"lat": 13.7391, "long": 100.5074}, "พญาไท": {"lat": 13.7800, "long": 100.5400},
    "ธนบุรี": {"lat": 13.7250, "long": 100.4858}, "บางกอกใหญ่": {"lat": 13.7227, "long": 100.4764},
    "ห้วยขวาง": {"lat": 13.7767, "long": 100.5793}, "คลองสาน": {"lat": 13.7303, "long": 100.5098},
    "ตลิ่งชัน": {"lat": 13.7762, "long": 100.4568}, "บางกอกน้อย": {"lat": 13.7534, "long": 100.4761},
    "บางขุนเทียน": {"lat": 13.6267, "long": 100.4358}, "ภาษีเจริญ": {"lat": 13.7147, "long": 100.4572},
    "หนองแขม": {"lat": 13.7047, "long": 100.3489}, "ราษฎร์บูรณะ": {"lat": 13.6822, "long": 100.5050},
    "บางพลัด": {"lat": 13.7930, "long": 100.5050}, "ดินแดง": {"lat": 13.7697, "long": 100.5527},
    "บึงกุ่ม": {"lat": 13.7853, "long": 100.6692}, "สาทร": {"lat": 13.7082, "long": 100.5264},
    "บางซื่อ": {"lat": 13.8079, "long": 100.5375}, "จตุจักร": {"lat": 13.8286, "long": 100.5597},
    "บางคอแหลม": {"lat": 13.6933, "long": 100.5025}, "ประเวศ": {"lat": 13.6997, "long": 100.6521},
    "คลองเตย": {"lat": 13.7081, "long": 100.5838}, "สวนหลวง": {"lat": 13.7303, "long": 100.6288},
    "จอมทอง": {"lat": 13.6771, "long": 100.4678}, "ดอนเมือง": {"lat": 13.9126, "long": 100.5966},
    "ราชเทวี": {"lat": 13.7589, "long": 100.5344}, "ลาดพร้าว": {"lat": 13.8036, "long": 100.6075},
    "วัฒนา": {"lat": 13.7422, "long": 100.5858}, "บางแค": {"lat": 13.6922, "long": 100.3944},
    "หลักสี่": {"lat": 13.8875, "long": 100.5786}, "สายไหม": {"lat": 13.9139, "long": 100.6433},
    "คันนายาว": {"lat": 13.8271, "long": 100.6753}, "สะพานสูง": {"lat": 13.7700, "long": 100.6847},
    "วังทองหลาง": {"lat": 13.7864, "long": 100.6086}, "คลองสามวา": {"lat": 13.8597, "long": 100.7042},
    "บางนา": {"lat": 13.6658, "long": 100.6044}, "ทวีวัฒนา": {"lat": 13.7844, "long": 100.3542},
    "ทุ่งครุ": {"lat": 13.6461, "long": 100.5050}, "บางบอน": {"lat": 13.6592, "long": 100.3992}
}

st.set_page_config(page_title="ElderCare Match AI", layout="wide")

@st.cache_resource
def init_connection():
    scope = ["https://spreadsheets.google.com/feeds", "https://www.googleapis.com/auth/drive"]
    creds = ServiceAccountCredentials.from_json_keyfile_name("eldercarematch-fdb3c03a4ef3.json", scope)
    return gspread.authorize(creds)

client = init_connection()
spreadsheet = client.open("ElderCareMatch_Data")

# ฟังก์ชันโหลดข้อมูลแบบ Cache เพื่อความรวดเร็ว
def get_data(sheet_name):
    return pd.DataFrame(spreadsheet.worksheet(sheet_name).get_all_records())

# =====================================
# 2. AI MATCHING LOGIC
# =====================================
def run_ai_matching(elder_data, model_name):
    df_cg = get_data("Caregiver_Data")
    feature_cols = joblib.load("model_features.pkl")
    model = joblib.load(f"{model_name.lower().replace(' ', '_')}_model.pkl")

    # คำนวณระยะทาง
    df_cg['dist_km'] = np.sqrt(((elder_data['lat'] - df_cg['caregiver_lat']) * 111.1)**2 + 
                               ((elder_data['long'] - df_cg['caregiver_long']) * 108.1)**2)
    
    # เตรียม Input สำหรับ AI
    X = pd.DataFrame(index=df_cg.index)
    X['dependency_level'] = 1 if elder_data['a1'] < 2 or elder_data['a3'] < 3 else 0
    X['experience_years'] = pd.to_numeric(df_cg['experience_years'], errors='coerce').fillna(0)
    X['distance_km'] = df_cg['dist_km']
    
    # ตรวจสอบสกิลที่จำเป็น
    X['need_feeding'] = 1 if elder_data['a1'] < 2 else 0
    X['skill_feeding'] = df_cg['skill_feeding']
    X = X.reindex(columns=feature_cols, fill_value=0)
    
    # ทำนายผล
    df_cg['ai_prob'] = model.predict_proba(X)[:, 1] * 100
    wage_penalty = np.where(df_cg['wage'] > elder_data['budget'], 20, 0)
    df_cg['match_score'] = (df_cg['ai_prob'] - wage_penalty - (df_cg['dist_km'] * 0.5)).clip(0, 100)
    
    return df_cg.sort_values('match_score', ascending=False).head(5)

# =====================================
# 3. UI - MULTI-PAGE
# =====================================
menu = st.sidebar.radio("เมนูหลัก", ["🏠 หน้าแรก", "📝 ลงทะเบียน", "🎯 ค้นหาคู่แมตช์", "📊 วิเคราะห์ข้อมูล (EDA)"])

if menu == "🏠 หน้าแรก":
    st.title("👵 ElderCare Match AI")
    st.subheader("ระบบจับคู่ผู้ดูแลผู้สูงอายุอัจฉริยะ (DTB Showcase 2025)")
    st.markdown("---")
    st.write("แพลตฟอร์มนี้ใช้ Machine Learning ในการวิเคราะห์สภาวะสุขภาพ ADL เพื่อค้นหาผู้ดูแลที่เหมาะสมที่สุดในพื้นที่กรุงเทพมหานคร")
    st.info("💡 กรุณาเลือก 'ลงทะเบียน' เพื่อเริ่มใช้งาน")

elif menu == "📝 ลงทะเบียน":
    st.header("📝 ลงทะเบียนผู้สูงอายุ (ไม่เก็บชื่อ)")
    with st.form("reg_form"):
        c1, c2 = st.columns(2)
        with c1:
            age = st.number_input("อายุ", 60, 100, 70)
            gender = st.selectbox("เพศ", ["ชาย", "หญิง"])
            location = st.selectbox("เขตที่พักอาศัย", list(BKK_DISTRICTS_COORDS.keys()))
        with c2:
            care_time = st.selectbox("รูปแบบการดูแล", ["อยู่ประจำ", "รายวัน", "ไปกลับ"])
            budget = st.number_input("งบประมาณ (บาท/เดือน)", 0, 100000, 15000)

        st.write("📊 **ประเมิน ADL (0-2/3)**")
        a1 = st.slider("การรับประทานอาหาร", 0, 2, 2)
        a3 = st.slider("การลุกนั่งจากเตียง", 0, 3, 3)
        a4 = st.slider("การใช้ห้องน้ำ", 0, 2, 2)
        a5 = st.slider("การเคลื่อนที่ภายในบ้าน", 0, 3, 3)

        if st.form_submit_button("บันทึกข้อมูล"):
            e_id = f"E{uuid.uuid4().hex[:4].upper()}"
            coords = BKK_DISTRICTS_COORDS[location]
            new_row = [e_id, age, gender, a1, 0, a3, a4, a5, 0, 0, 0, 0, "N/A", "N/A", 1, 1, care_time, location, coords['lat'], coords['long'], budget]
            spreadsheet.worksheet("Elder_ADL_Data").append_row(new_row)
            st.success(f"บันทึกสำเร็จ! รหัสของคุณคือ {e_id}")

elif menu == "🎯 ค้นหาคู่แมตช์":
    st.header("🎯 ค้นหาผู้ดูแลด้วย AI")
    elder_df = get_data("Elder_ADL_Data")
    if not elder_df.empty:
        target_id = st.selectbox("เลือก ID ผู้สูงอายุ", elder_df['elder_id'].iloc[::-1])
        model_choice = st.sidebar.selectbox("เลือก AI Model", ["Random Forest", "Neural Network", "KNN", "Logistic Regression"])
        
        if st.button("เริ่มประมวลผลการจับคู่"):
            e_row = elder_df[elder_df['elder_id'] == target_id].iloc[0]
            e_data = {"lat": e_row['elder_lat'], "long": e_row['elder_long'], 
                      "a1": e_row['ADL_1_eating'], "a3": e_row['ADL_3_transfer'], "budget": e_row['wage_need']}
            
            with st.spinner('AI กำลังคำนวณ...'):
                results = run_ai_matching(e_data, model_choice)
                
            st.subheader(f"✅ ผลลัพธ์ 5 อันดับแรกโดย {model_choice}")
            for i, row in results.iterrows():
                with st.expander(f"อันดับ {i+1}: {row['caregiver_id']} (Match: {row['match_score']:.1f}%)"):
                    col1, col2, col3 = st.columns(3)
                    col1.metric("AI Probability", f"{row['ai_prob']:.1f}%")
                    col2.metric("ระยะทาง", f"{row['dist_km']:.1f} กม.")
                    col3.metric("ค่าจ้าง", f"{row['wage']}.-")
                    if st.button(f"เลือกผู้ดูแล {row['caregiver_id']}", key=row['caregiver_id']):
                        spreadsheet.worksheet("Match_Requests").append_row([target_id, row['caregiver_id'], "Pending"])
                        st.toast("ส่งคำขอเรียบร้อย!")
    else:
        st.warning("ยังไม่มีข้อมูลผู้สูงอายุในระบบ")

elif menu == "📊 วิเคราะห์ข้อมูล (EDA)":
    st.header("📊 Exploratory Data Analysis (EDA)")
    st.write("ข้อมูลเชิงลึกจากระบบ ElderCare Match")
    
    df_e = get_data("Elder_ADL_Data")
    df_c = get_data("Caregiver_Data")
    
    tab1, tab2 = st.tabs(["กลุ่มผู้สูงอายุ", "กลุ่มผู้ดูแล"])
    
    with tab1:
        c1, c2 = st.columns(2)
        # กราฟกลุ่ม ADL
        if 'ADL_group' in df_e.columns:
            fig1 = px.pie(df_e, names='ADL_group', title='สัดส่วนกลุ่มผู้สูงอายุตามสภาวะสุขภาพ')
            c1.plotly_chart(fig1)
        
        # กราฟความต้องการตามเขต
        fig2 = px.bar(df_e['location'].value_counts().reset_index(), x='location', y='count', 
                      title='จำนวนความต้องการแยกตามเขต', color='count')
        c2.plotly_chart(fig2)

    with tab2:
        c3, c4 = st.columns(2)
        # กราฟหลักสูตรการอบรม
        fig3 = px.pie(df_c, names='training_course', title='ระดับการอบรมของผู้ดูแล')
        c3.plotly_chart(fig3)
        
        # กราฟประสบการณ์เทียบกับค่าจ้าง
        fig4 = px.scatter(df_c, x='experience_years', y='wage', color='training_course',
                          title='ความสัมพันธ์ของประสบการณ์และค่าจ้าง', trendline="ols")
        c4.plotly_chart(fig4)