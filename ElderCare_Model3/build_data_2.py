import pandas as pd
import numpy as np
from itertools import product
import gspread
from oauth2client.service_account import ServiceAccountCredentials

# ==========================================
# 1. CONFIG & CONNECTION
# ==========================================
GOOGLE_SHEET_NAME = "ElderCareMatch_Data"
SERVICE_ACCOUNT_FILE = "eldercarematch-fdb3c03a4ef3.json"

ELDER_SHEET = "Elder_ADL_Data"
CAREGIVER_SHEET = "Caregiver_Data"
OUTPUT_SHEET = "DemandSkill_Training_Data"

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

scope = ["https://spreadsheets.google.com/feeds", "https://www.googleapis.com/auth/drive"]
creds = ServiceAccountCredentials.from_json_keyfile_name(SERVICE_ACCOUNT_FILE, scope)
client = gspread.authorize(creds)
spreadsheet = client.open(GOOGLE_SHEET_NAME)

elder_df = pd.DataFrame(spreadsheet.worksheet(ELDER_SHEET).get_all_records())
caregiver_df = pd.DataFrame(spreadsheet.worksheet(CAREGIVER_SHEET).get_all_records())

# ==========================================
# 2. CLEANING & PAIRING
# ==========================================
num_cols_elder = ["ADL_1_eating","ADL_3_transfer","ADL_4_toilet","ADL_5_mobility","ADL_6_dressing","ADL_8_bathing","dependency_level","elder_lat"]
num_cols_cg = ["skill_feeding","skill_transfer","skill_toileting","skill_wheelchair","skill_dressing","skill_bathing","experience_years","caregiver_lat"]

for col in num_cols_elder: elder_df[col] = pd.to_numeric(elder_df[col], errors="coerce").fillna(0)
for col in num_cols_cg: caregiver_df[col] = pd.to_numeric(caregiver_df[col], errors="coerce").fillna(0)

pairs = pd.DataFrame(list(product(elder_df.index, caregiver_df.index)), columns=["elder_idx", "caregiver_idx"])
pairs = pairs.merge(elder_df, left_on="elder_idx", right_index=True).merge(caregiver_df, left_on="caregiver_idx", right_index=True, suffixes=("_elder", "_caregiver"))

# ==========================================
# 3. FEATURE GENERATION & LOGIC MATCHING
# ==========================================

# คำนวณระยะทาง
pairs["distance_km"] = abs(pairs["elder_lat"] - pairs["caregiver_lat"]) * 111

# แปลง ADL เป็น Need (0/1)
pairs["need_feeding"] = (pairs["ADL_1_eating"] < 2).astype(int)
pairs["need_transfer"] = (pairs["ADL_3_transfer"] < 3).astype(int)
pairs["need_toileting"] = (pairs["ADL_4_toilet"] < 2).astype(int)
pairs["need_mobility"] = (pairs["ADL_5_mobility"] < 3).astype(int)
pairs["need_dressing"] = (pairs["ADL_6_dressing"] < 2).astype(int)
pairs["need_bathing"] = (pairs["ADL_8_bathing"] < 1).astype(int)

# --- 🔥 NEW BALANCED LOGIC FOR MATCH LABEL ---

# 1. คะแนนพื้นฐาน
base_score = 40 

# 2. ความเข้ากันของเวลา (Must-have!)
def calculate_time_score(row):
    if str(row["Elder_care_time"]) == str(row["Caregiver_care_time"]):
        return 25 
    return -45  # ถ้าเวลาไม่ตรงกัน หักหนักมาก

time_score = pairs.apply(calculate_time_score, axis=1)

# 3. ทักษะที่จำเป็น (Priority #1)
# ถ้า Need=1 แต่ Skill=0 หักคะแนนรุนแรง (-30 ต่อทักษะ)
skill_penalty = (
    ((pairs["need_feeding"] == 1) & (pairs["skill_feeding"] == 0)) * -30 +
    ((pairs["need_transfer"] == 1) & (pairs["skill_transfer"] == 0)) * -30 +
    ((pairs["need_toileting"] == 1) & (pairs["skill_toileting"] == 0)) * -30 +
    ((pairs["need_mobility"] == 1) & (pairs["skill_wheelchair"] == 0)) * -30 +
    ((pairs["need_dressing"] == 1) & (pairs["skill_dressing"] == 0)) * -20 +
    ((pairs["need_bathing"] == 1) & (pairs["skill_bathing"] == 0)) * -20
)

# 4. ระยะทาง (Deal-breaker: ยิ่งไกลโอกาส Match ยิ่งริบหรี่)
distance_penalty = pairs["distance_km"] * 2.2

# 5. ประสบการณ์ทั่วไป
exp_bonus = pairs["experience_years"] * 1.5

# 6. ✨ เงื่อนไขพิเศษ: เคสป่วยหนัก (Dep 2) + คนเก่ง (Exp 5+) + อยู่ใกล้ (Dist <= 10)
def get_special_match_bonus(row):
    # เฉพาะ Elder ที่ Dependency สูง (2)
    if row["dependency_level"] == 2:
        # ต้องมีประสบการณ์ 5 ปีขึ้นไป และอยู่ใกล้ไม่เกิน 10 กม. ถึงจะได้โบนัสทองคำ
        if row["experience_years"] >= 5 and row["distance_km"] <= 10:
            return 30 
    return 0

special_bonus = pairs.apply(get_special_match_bonus, axis=1)

# รวมคะแนนทั้งหมด
total_score = (
    base_score + 
    time_score + 
    skill_penalty + 
    exp_bonus + 
    special_bonus - 
    distance_penalty
)

# 7. สร้าง Label (ตัดเกณฑ์ที่ 45 คะแนน) + Noise เล็กน้อย (8% เพื่อความท้าทาย)
noise = np.random.normal(0, 6, len(pairs))
pairs["match_label"] = ((total_score + noise) > 45).astype(int)

# ==========================================
# 4. FINAL OUTPUT
# ==========================================
final_cols = [
    "elder_id", "caregiver_id",
    "dependency_level", "experience_years", "distance_km",
    "Elder_care_time", "Caregiver_care_time",
    "need_feeding", "skill_feeding",
    "need_transfer", "skill_transfer",
    "need_toileting", "skill_toileting",
    "need_mobility", "skill_wheelchair",
    "need_dressing", "skill_dressing",
    "need_bathing", "skill_bathing",
    "match_label"
]

final_df = pairs[final_cols]

# ==========================================
# 5. SAVE TO GOOGLE SHEET
# ==========================================
try:
    spreadsheet.del_worksheet(spreadsheet.worksheet(OUTPUT_SHEET))
except:
    pass

worksheet = spreadsheet.add_worksheet(title=OUTPUT_SHEET, rows=str(len(final_df)+1), cols=str(len(final_df.columns)))
# จัดการข้อมูลที่เป็น Boolean หรือ NaN ก่อนเซฟ
upload_data = [final_df.columns.values.tolist()] + final_df.fillna(0).values.tolist()
worksheet.update(upload_data)

print(f"\n✅ รีเซ็ตข้อมูล RAW DATA ใหม่เรียบร้อย (Balanced Logic)!")
print(f"📊 จำนวนคู่ทั้งหมด: {len(final_df)} แถว")
print(f"🎯 อัตราการ Match (Label=1): {final_df['match_label'].mean()*100:.2f}%")