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
INPUT_SHEET_NAME = "DemandSkill_Training_Data" 

TEST_SIZE = 0.2
RANDOM_STATE = 42

OUTPUT_SHEETS = {
    "train_raw": "ML_Train_Raw",
    "test_raw": "ML_Test_Raw",
    "train_scaled": "ML_Train_Scaled",
    "test_scaled": "ML_Test_Scaled"
}

# =====================================
# 2. CONNECT & LOAD DATA
# =====================================
scope = ["https://spreadsheets.google.com/feeds", "https://www.googleapis.com/auth/drive"]
creds = ServiceAccountCredentials.from_json_keyfile_name(SERVICE_ACCOUNT_FILE, scope)
client = gspread.authorize(creds)
spreadsheet = client.open(GOOGLE_SHEET_NAME)

df = pd.DataFrame(spreadsheet.worksheet(INPUT_SHEET_NAME).get_all_records())

# ล้างช่องว่างและข้อมูลขยะ
df = df[df['elder_id'].astype(str).str.strip() != ""].copy()
print(f"📊 โหลดข้อมูล Raw Data สำเร็จ: {df.shape[0]} แถว")

# =====================================
# 3. PREPARE RAW FEATURES
# =====================================
RAW_NUMERIC_COLS = [
    "dependency_level", "experience_years", "distance_km",
    "need_feeding", "skill_feeding",
    "need_transfer", "skill_transfer",
    "need_toileting", "skill_toileting",
    "need_mobility", "skill_wheelchair",
    "need_dressing", "skill_dressing",
    "need_bathing", "skill_bathing"
]
CAT_COLS = ["Elder_care_time", "Caregiver_care_time"]

TARGET_COL = "match_label"
GROUP_COL = "elder_id"

# แปลง numeric ป้องกัน Error
for col in RAW_NUMERIC_COLS + [TARGET_COL]:
    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

# -------------------------------------
# 🔥 STEP: One-Hot Encoding & Type Fix
# -------------------------------------
# ทำ One-Hot และบังคับให้ผลลัพธ์เป็น int (0/1) แทนที่ True/False
df_encoded = pd.get_dummies(df, columns=CAT_COLS).replace({True: 1, False: 0})

# รายชื่อฟีเจอร์ทั้งหมดที่จะใช้เทรน
final_feature_list = [c for c in df_encoded.columns if c in RAW_NUMERIC_COLS or any(cat in c for cat in CAT_COLS)]

# =====================================
# 4. GROUP SHUFFLE SPLIT (แบ่งตาม Elder)
# =====================================
gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
train_idx, test_idx = next(gss.split(df_encoded, groups=df_encoded[GROUP_COL]))

train_df = df_encoded.iloc[train_idx].copy()
test_df = df_encoded.iloc[test_idx].copy()

# =====================================
# 5. SCALING (Standardization)
# =====================================
scaler = StandardScaler()

# บังคับข้อมูลเป็น Float ก่อน Scale เพื่อให้ได้ค่าทศนิยมที่ละเอียด
X_train_scaled = scaler.fit_transform(train_df[final_feature_list].astype(float))
X_test_scaled = scaler.transform(test_df[final_feature_list].astype(float))

# สร้าง DataFrame สำหรับเก็บข้อมูลที่สเกลแล้ว
train_scaled_df = pd.DataFrame(X_train_scaled, columns=final_feature_list)
train_scaled_df[TARGET_COL] = train_df[TARGET_COL].values

test_scaled_df = pd.DataFrame(X_test_scaled, columns=final_feature_list)
test_scaled_df[TARGET_COL] = test_df[TARGET_COL].values

# =====================================
# 6. SAVE TO GOOGLE SHEETS
# =====================================
def save_to_sheet(df_to_save, sheet_name):
    try:
        spreadsheet.del_worksheet(spreadsheet.worksheet(sheet_name))
    except:
        pass
    
    rows, cols = df_to_save.shape
    ws = spreadsheet.add_worksheet(title=sheet_name, rows=str(rows+2), cols=str(cols+2))
    
    # แปลงข้อมูลเป็น List เพื่ออัปเดต (จัดการค่า NaN ถ้ามี)
    data_to_upload = [df_to_save.columns.values.tolist()] + df_to_save.fillna(0).values.tolist()
    
    ws.update(data_to_upload)
    print(f"✅ บันทึก '{sheet_name}' เรียบร้อย")

# บันทึก Raw (ที่ทำ One-Hot และแก้ True/False เป็น 1/0 แล้ว)
save_to_sheet(train_df[["elder_id", "caregiver_id"] + final_feature_list + [TARGET_COL]], OUTPUT_SHEETS["train_raw"])
save_to_sheet(test_df[["elder_id", "caregiver_id"] + final_feature_list + [TARGET_COL]], OUTPUT_SHEETS["test_raw"])

# บันทึก Scaled
save_to_sheet(train_scaled_df, OUTPUT_SHEETS["train_scaled"])
save_to_sheet(test_scaled_df, OUTPUT_SHEETS["test_scaled"])

print("\n🚀 เตรียมข้อมูลเสร็จสมบูรณ์! พร้อมนำไปเข้าโมเดล LR, KNN, RF, NN แล้วครับ")