import pandas as pd
import numpy as np
import joblib
import gspread
from oauth2client.service_account import ServiceAccountCredentials

# =====================================
# 1. CONFIG & CONNECTION
# =====================================
SERVICE_ACCOUNT_FILE = "eldercarematch-fdb3c03a4ef3.json"
GOOGLE_SHEET_NAME = "ElderCareMatch_Data"

MODELS = {
    "RandomForest": "random_forest_model.pkl",
    "NeuralNetwork": "neural_network_model.pkl",
    "LogisticRegression": "logistic_regression_model.pkl",
    "KNN": "knn_model.pkl"
}

feature_columns = joblib.load("model_features.pkl") 
scope = ["https://spreadsheets.google.com/feeds", "https://www.googleapis.com/auth/drive"]
creds = ServiceAccountCredentials.from_json_keyfile_name(SERVICE_ACCOUNT_FILE, scope)
client = gspread.authorize(creds)
spreadsheet = client.open(GOOGLE_SHEET_NAME)

print("📥 กำลังโหลดข้อมูล Elder และ Caregiver...")
elder_raw = pd.DataFrame(spreadsheet.worksheet("Elder_ADL_Data").get_all_records())
caregiver_raw = pd.DataFrame(spreadsheet.worksheet("Caregiver_Data").get_all_records())

# แปลงข้อมูลตัวเลข
num_cols_e = ['ADL_1_eating', 'ADL_3_transfer', 'ADL_4_toilet', 'ADL_5_mobility', 
              'ADL_6_dressing', 'ADL_8_bathing', 'dependency_level', 'elder_lat', 'elder_long', 'wage_need']
for col in num_cols_e:
    if col in elder_raw.columns:
        elder_raw[col] = pd.to_numeric(elder_raw[col], errors='coerce').fillna(0)

num_cols_c = ['caregiver_lat', 'caregiver_long', 'experience_years', 'wage',
              'skill_feeding', 'skill_transfer', 'skill_toileting', 'skill_wheelchair', 'skill_dressing', 'skill_bathing']
for col in num_cols_c:
    if col in caregiver_raw.columns:
        caregiver_raw[col] = pd.to_numeric(caregiver_raw[col], errors='coerce').fillna(0)

# =====================================
# 2. MATCHING LOGIC (With Skill & ID Focus)
# =====================================
def run_match_optimized(model_name, model_file):
    print(f"🔄 กำลัง Ranking ด้วยโมเดล: {model_name}...")
    try:
        model = joblib.load(model_file)
    except:
        print(f"❌ ไม่พบไฟล์โมเดล {model_file}")
        return []

    all_results = []

    for _, elder in elder_raw.iterrows():
        df = caregiver_raw.copy()
        
        # 1. คำนวณระยะทาง
        df['dist_km'] = np.sqrt(
            ((elder['elder_lat'] - df['caregiver_lat']) * 111.1)**2 + 
            ((elder['elder_long'] - df['caregiver_long']) * 108.1)**2
        )
        
        # 2. เตรียม Feature และสร้าง Skill Report
        input_data = pd.DataFrame(index=df.index)
        input_data['dependency_level'] = elder['dependency_level']
        input_data['experience_years'] = df['experience_years']
        input_data['distance_km'] = df['dist_km']
        
        adl_map = {
            'Feeding': ('ADL_1_eating', 2, 'skill_feeding'),
            'Transfer': ('ADL_3_transfer', 3, 'skill_transfer'),
            'Toileting': ('ADL_4_toilet', 2, 'skill_toileting'),
            'Wheelchair': ('ADL_5_mobility', 3, 'skill_wheelchair'),
            'Dressing': ('ADL_6_dressing', 2, 'skill_dressing'),
            'Bathing': ('ADL_8_bathing', 1, 'skill_bathing')
        }
        
        penalty_count = np.zeros(len(df))
        skill_reports = [[] for _ in range(len(df))]

        for key, (adl_col, threshold, skill_col) in adl_map.items():
            is_needed = 1 if elder[adl_col] < threshold else 0
            input_data[f'need_{key.lower()}'] = is_needed
            input_data[skill_col] = df[skill_col]
            
            if is_needed == 1:
                # สร้างสัญลักษณ์ ✅/❌ รายคน
                for i, has_skill in enumerate(df[skill_col]):
                    status = f"✅{key}" if has_skill == 1 else f"❌{key}"
                    skill_reports[i].append(status)
                # สะสมโทษ: ต้องการแต่ไม่มี
                penalty_count += (df[skill_col] == 0).astype(int)

        # สรุปผล Skill Match รายบรรทัด
        df['skill_match'] = [", ".join(r) if r else "เฝ้าระวัง" for r in skill_reports]
        
        input_data['skill_gap_penalty'] = penalty_count
        
        # Time Match
        e_time = str(elder['Elder_care_time']).strip()
        for t in ["อยู่ประจำ", "รายวัน", "ไปกลับ"]:
            input_data[f"Elder_care_time_{t}"] = 1 if e_time == t else 0
            input_data[f"Caregiver_care_time_{t}"] = (df['Caregiver_care_time'].str.strip() == t).astype(int)

        # 3. Predict Probability
        input_data = input_data.reindex(columns=feature_columns, fill_value=0)
        df['ai_raw_%'] = model.predict_proba(input_data)[:, 1] * 100
        
        # 4. คะแนน Match Score
        penalty_score = np.where(penalty_count > 1, 75, np.where(penalty_count == 1, 40, -5))
        df['match_score'] = df['ai_raw_%'] - penalty_score - (df['dist_km'] * 1.2)
        df['match_score'] = df['match_score'].clip(0, 100).round(2)
        
        # รวบรวมข้อมูล: จัดเรียง ID ไว้หน้าสุดตามด้วย Skill Match
        for idx, row in df.iterrows():
            all_results.append({
                "elder_id": elder['elder_id'],
                "caregiver_id": row['caregiver_id'],
                "skill_match": row['skill_match'],
                "match_score": row['match_score'],
                "ai_raw_%": round(row['ai_raw_%'], 2),
                "dist_km": round(row['dist_km'], 2),
                "exp": row['experience_years'],
                "wage": row['wage'],
                "budget": elder['wage_need']
            })
            
    return all_results

# =====================================
# 3. RUN & SAVE
# =====================================
for m_name, m_file in MODELS.items():
    results = run_match_optimized(m_name, m_file)
    if not results: continue
    
    df_res = pd.DataFrame(results).sort_values(by=['elder_id', 'match_score'], ascending=[True, False])
    
    sheet_name = f"Insight_{m_name}" 
    try:
        spreadsheet.del_worksheet(spreadsheet.worksheet(sheet_name))
    except:
        pass
    
    ws = spreadsheet.add_worksheet(title=sheet_name, rows=len(df_res)+1, cols=len(df_res.columns))
    ws.update([df_res.columns.values.tolist()] + df_res.fillna(0).values.tolist())
    print(f"✅ บันทึกหน้า '{sheet_name}' เรียบร้อย")

print("\n🚀 เสร็จสิ้นภารกิจ! ข้อมูลพร้อม Insight สกิลอัปเดตลง Google Sheets แล้วครับ")