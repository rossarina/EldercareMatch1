import pandas as pd
import gspread
import joblib
from oauth2client.service_account import ServiceAccountCredentials
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# =====================================
# 1. CONNECT & LOAD DATA
# =====================================
SERVICE_ACCOUNT_FILE = "eldercarematch-fdb3c03a4ef3.json"
GOOGLE_SHEET_NAME = "ElderCareMatch_Data"

scope = ["https://spreadsheets.google.com/feeds", "https://www.googleapis.com/auth/drive"]
creds = ServiceAccountCredentials.from_json_keyfile_name(SERVICE_ACCOUNT_FILE, scope)
client = gspread.authorize(creds)
spreadsheet = client.open(GOOGLE_SHEET_NAME)

print("📥 กำลังโหลดข้อมูลสำหรับเทรน Logistic Regression...")
train_df = pd.DataFrame(spreadsheet.worksheet("ML_Train_Scaled").get_all_records())
test_df = pd.DataFrame(spreadsheet.worksheet("ML_Test_Scaled").get_all_records())

# ฟังก์ชันจัดการ Skill Gap (หัวใจสำคัญเพื่อให้โมเดลรู้ว่าขาดทักษะไหน)
def add_skill_integrity_feature(df):
    skill_pairs = [('need_feeding', 'skill_feeding'), ('need_transfer', 'skill_transfer'), 
                   ('need_toileting', 'skill_toileting'), ('need_mobility', 'skill_wheelchair'), 
                   ('need_dressing', 'skill_dressing'), ('need_bathing', 'skill_bathing')]
    conflict_count = pd.Series(0, index=df.index)
    for need, skill in skill_pairs:
        # ถ้าความต้องการ (Need) สูง แต่ทักษะ (Skill) ต่ำ ให้บวกโทษสะสม
        conflict_count += ((df[need] > 0.5) & (df[skill] < 0.5)).astype(int)
    df['skill_gap_penalty'] = conflict_count
    return df

train_df = add_skill_integrity_feature(train_df)
test_df = add_skill_integrity_feature(test_df)

X_train = train_df.drop(columns=['match_label'])
y_train = train_df['match_label']
X_test = test_df.drop(columns=['match_label'])
y_test = test_df['match_label']

# =====================================
# 2. TRAINING (Optimized for Real-World Ranking)
# =====================================
print("🚀 Training Logistic Regression (C=0.5, Balanced)...")

model = LogisticRegression(
    class_weight='balanced', # ช่วยให้โมเดลไม่มองข้ามกลุ่มที่เป็น Match (1) แม้จะมีข้อมูลน้อย
    C=0.5,                    # ปรับลดความเข้มงวด เพื่อให้คะแนน ai_raw_% กระจายตัวสวยงาม
    max_iter=1000, 
    random_state=42,
    solver='lbfgs'            # อัลกอริทึมมาตรฐานที่เสถียรสำหรับข้อมูลขนาดเล็ก-กลาง
)

model.fit(X_train, y_train)

# =====================================
# 3. EVAL & SAVE
# =====================================
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print("\n" + "="*30)
print(f"📈 LR Accuracy: {acc:.4f}")
print("="*30)
print(classification_report(y_test, y_pred))

# บันทึกโมเดล
joblib.dump(model, "logistic_regression_model.pkl")
# บันทึกรายชื่อฟีเจอร์เพื่อให้โมเดลอื่นๆ ใช้มาตรฐานเดียวกัน
joblib.dump(X_train.columns.tolist(), "model_features.pkl") 

print("\n💾 Saved: logistic_regression_model.pkl")
print("🚀 พร้อมรันไฟล์ Matching เพื่อดูผล Insight ของ Logistic Regression แล้วครับ!")