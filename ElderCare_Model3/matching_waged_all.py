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

# ล้างข้อมูลตัวเลขป้องกัน TypeError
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
# 2. MATCHING LOGIC (ID Focus)
# =====================================
def run_match_optimized(model_name, model_file):
    print(f"🔄 กำลังประมวลผลโมเดล: {model_name}...")
    try:
        model = joblib.load(model_file)
    except:
        print(f"⚠️ ไม่พบไฟล์ {model_file}")
        return []

    all_results = []

    for _, elder in elder_raw.iterrows():
        df = caregiver_raw.copy()
        
        # คำนวณระยะทาง
        df['dist_km'] = np.sqrt(
            ((elder['elder_lat'] - df['caregiver_lat']) * 111.1)**2 + 
            ((elder['elder_long'] - df['caregiver_long']) * 108.1)**2
        )
        
        # เตรียม Feature
        input_df = pd.DataFrame(index=df.index)
        input_df['dependency_level'] = elder['dependency_level']
        input_df['experience_years'] = df['experience_years']
        input_df['distance_km'] = df['dist_km']
        
        adl_rules = {
            'Feeding': ('ADL_1_eating', 2, 'skill_feeding'),
            'Transfer': ('ADL_3_transfer', 3, 'skill_transfer'),
            'Toileting': ('ADL_4_toilet', 2, 'skill_toileting'),
            'Mobility': ('ADL_5_mobility', 3, 'skill_wheelchair'),
            'Dressing': ('ADL_6_dressing', 2, 'skill_dressing'),
            'Bathing': ('ADL_8_bathing', 1, 'skill_bathing')
        }
        
        penalty_count = np.zeros(len(df))
        skill_status_list = [[] for _ in range(len(df))]

        for key, (adl_col, threshold, skill_col) in adl_rules.items():
            is_needed = 1 if elder[adl_col] < threshold else 0
            input_df[f'need_{key.lower()}'] = is_needed
            input_df[skill_col] = df[skill_col]
            
            if is_needed == 1:
                # เช็คแมตช์รายคน
                for i, has_skill in enumerate(df[skill_col]):
                    status = f"✅{key}" if has_skill == 1 else f"❌{key}"
                    skill_status_list[i].append(status)
                # สะสมจำนวน Penalty (ขาดสกิลที่ต้องการ)
                penalty_count += (df[skill_col] == 0).astype(int)

        df['skill_match_report'] = [", ".join(s) if s else "เฝ้าระวัง" for s in skill_status_list]

        # Time Match One-Hot
        e_time = str(elder['Elder_care_time']).strip()
        for t in ["อยู่ประจำ", "รายวัน", "ไปกลับ"]:
            input_df[f"Elder_care_time_{t}"] = 1 if e_time == t else 0
            input_df[f"Caregiver_care_time_{t}"] = (df['Caregiver_care_time'].str.strip() == t).astype(int)

        # AI Prediction (Batch)
        input_df = input_df.reindex(columns=feature_columns, fill_value=0)
        df['ai_raw_%'] = model.predict_proba(input_df)[:, 1] * 100
        
        # Calculate Score
        penalty_score = np.where(penalty_count > 1, 75, np.where(penalty_count == 1, 40, -5))
        df['match_score'] = df['ai_raw_%'] - penalty_score - (df['dist_km'] * 1.2)
        
        e_budget = float(elder['wage_need'])
        df.loc[(e_budget > 0) & (df['wage'] > e_budget), 'match_score'] -= ((df['wage'] - e_budget) / 1000) * 5
        df['match_score'] = df['match_score'].clip(0, 100).round(2)
        
        # ✨ ย้าย elder_id และ caregiver_id มาไว้คู่กันที่หน้าสุด ✨
        for _, row in df.iterrows():
            all_results.append({
                "elder_id": elder['elder_id'],
                "caregiver_id": row['caregiver_id'],
                "skill_match": row['skill_match_report'],
                "match_score": row['match_score'],
                "ai_raw_%": round(row['ai_raw_%'], 2),
                "dist_km": round(row['dist_km'], 2),
                "wage": row['wage'],
                "budget": e_budget
            })
            
    return all_results

# =====================================
# 3. RUN & SAVE
# =====================================
for m_name, m_file in MODELS.items():
    results = run_match_optimized(m_name, m_file)
    if not results: continue
    
    df_res = pd.DataFrame(results).sort_values(by=['elder_id', 'match_score'], ascending=[True, False])
    
    sheet_name = f"Compare_{m_name}" 
    try: spreadsheet.del_worksheet(spreadsheet.worksheet(sheet_name))
    except: pass
    
    ws = spreadsheet.add_worksheet(title=sheet_name, rows=len(df_res)+1, cols=len(df_res.columns))
    ws.update([df_res.columns.values.tolist()] + df_res.fillna(0).values.tolist())
    print(f"✅ บันทึกหน้า '{sheet_name}' สำเร็จ (ID คู่กันหน้าสุด)")

print("\n🚀 เรียบร้อยครับ! ข้อมูลอัปเดตลง Google Sheets ตามลำดับที่ต้องการแล้ว")