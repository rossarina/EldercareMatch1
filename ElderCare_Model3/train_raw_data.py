import pandas as pd
import numpy as np
import gspread
from oauth2client.service_account import ServiceAccountCredentials
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

# =====================================
# 1. CONFIG
# =====================================
GOOGLE_SHEET_NAME = "ElderCareMatch_Data"
SERVICE_ACCOUNT_FILE = "eldercarematch-fdb3c03a4ef3.json"
INPUT_SHEET_NAME = "DemandSkill_Gemini" 

TEST_SIZE = 0.2
RANDOM_STATE = 42

OUTPUT_SHEETS = {
    "train_raw": "ML_Train_Raw",
    "test_raw": "ML_Test_Raw",
    "train_scaled": "ML_Train_Scaled",
    "test_scaled": "ML_Test_Scaled"
}

# =====================================
# 2. CONNECT GOOGLE SHEET
# =====================================
scope = ["https://spreadsheets.google.com/feeds", "https://www.googleapis.com/auth/drive"]
creds = ServiceAccountCredentials.from_json_keyfile_name(SERVICE_ACCOUNT_FILE, scope)
client = gspread.authorize(creds)
spreadsheet = client.open(GOOGLE_SHEET_NAME)

df_raw = pd.DataFrame(spreadsheet.worksheet(INPUT_SHEET_NAME).get_all_records())
df = df_raw[df_raw['elder_id'].astype(str).str.strip() != ""].copy()

print(f"📊 โหลดข้อมูลสำเร็จ: {df.shape[0]} แถว")

# =====================================
# 3. FEATURE LIST (ปรับตามโครงสร้าง Match Score ใหม่)
# =====================================
FEATURE_COLS = [
    "dependency_level", "distance_km", "caretime_final_score",
    "dep_exp_interaction", # ตัวแทนประสบการณ์เพียงหนึ่งเดียว
    "match_feeding", "match_transfer", "match_toileting", 
    "match_mobility", "match_dressing", "match_bathing"
]
TARGET_COL = "match_label"
GROUP_COL = "elder_id"

# จัดการค่าจ้างและฟีเจอร์ให้เป็นตัวเลข
numeric_cols = FEATURE_COLS + [TARGET_COL, "wage", "wage_need"]
for col in numeric_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

# =====================================
# 4. GROUP SHUFFLE SPLIT (แบ่งตาม Elder)
# =====================================
gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
train_idx, test_idx = next(gss.split(df, groups=df[GROUP_COL]))

train_df = df.iloc[train_idx].copy()
test_df = df.iloc[test_idx].copy()

# =====================================
# 5. SCALING
# =====================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(train_df[FEATURE_COLS])
X_test_scaled = scaler.transform(test_df[FEATURE_COLS])

# ชุด Scaled (สำหรับ Model Training)
train_scaled_df = pd.DataFrame(X_train_scaled, columns=FEATURE_COLS)
train_scaled_df[TARGET_COL] = train_df[TARGET_COL].values

test_scaled_df = pd.DataFrame(X_test_scaled, columns=FEATURE_COLS)
test_scaled_df[TARGET_COL] = test_df[TARGET_COL].values

# =====================================
# 6. RAW DATA (สำหรับ Ranking & Scoring)
# =====================================
# เก็บเฉพาะคอลัมน์ที่จำเป็นต่อการวิเคราะห์และแสดงผลในภายหลัง
keep_cols = ["elder_id", "caregiver_id", "wage", "wage_need"] + FEATURE_COLS + [TARGET_COL]
train_raw_df = train_df[keep_cols]
test_raw_df = test_df[keep_cols]

# =====================================
# 7. SAVE TO GOOGLE SHEETS
# =====================================
def save_to_sheet(df_to_save, sheet_name):
    try:
        spreadsheet.del_worksheet(spreadsheet.worksheet(sheet_name))
    except:
        pass
    
    rows, cols = df_to_save.shape
    ws = spreadsheet.add_worksheet(title=sheet_name, rows=str(rows+5), cols=str(cols+2))
    ws.update([df_to_save.columns.values.tolist()] + df_to_save.values.tolist())
    print(f"✅ บันทึก '{sheet_name}' เรียบร้อย")

save_to_sheet(train_raw_df, OUTPUT_SHEETS["train_raw"])
save_to_sheet(test_raw_df, OUTPUT_SHEETS["test_raw"])
save_to_sheet(train_scaled_df, OUTPUT_SHEETS["train_scaled"])
save_to_sheet(test_scaled_df, OUTPUT_SHEETS["test_scaled"])

print("\n🚀 สำเร็จ! ข้อมูลชุดใหม่สะอาดและพร้อมสำหรับเทรนโมเดลแล้วครับ")