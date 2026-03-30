import pandas as pd
import gspread
import joblib
from oauth2client.service_account import ServiceAccountCredentials
from sklearn.ensemble import RandomForestClassifier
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

print("📥 กำลังโหลดข้อมูลสำหรับเทรน Random Forest...")
train_df = pd.DataFrame(spreadsheet.worksheet("ML_Train_Scaled").get_all_records())
test_df = pd.DataFrame(spreadsheet.worksheet("ML_Test_Scaled").get_all_records())

def add_skill_integrity_feature(df):
    skill_pairs = [('need_feeding', 'skill_feeding'), ('need_transfer', 'skill_transfer'), 
                   ('need_toileting', 'skill_toileting'), ('need_mobility', 'skill_wheelchair'), 
                   ('need_dressing', 'skill_dressing'), ('need_bathing', 'skill_bathing')]
    conflict_count = pd.Series(0, index=df.index)
    for need, skill in skill_pairs:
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
# 2. TRAINING (Optimized for Smooth Probabilities)
# =====================================
print("🚀 Training Random Forest (150 Trees, Balanced)...")

model = RandomForestClassifier(
    n_estimators=150, 
    max_depth=10, 
    min_samples_leaf=5,    # เพิ่มเพื่อให้คะแนนความน่าจะเป็น (Probability) นิ่งและกระจายตัวดีขึ้น
    class_weight='balanced', 
    random_state=42,
    n_jobs=-1              # ใช้ CPU ทุกคอร์เพื่อความรวดเร็ว
)

model.fit(X_train, y_train)

# =====================================
# 3. EVAL & SAVE
# =====================================
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print("\n" + "="*30)
print(f"🌲 RF Accuracy: {acc:.4f}")
print("="*30)
print(classification_report(y_test, y_pred))

# บันทึกโมเดล
joblib.dump(model, "random_forest_model.pkl")
joblib.dump(X_train.columns.tolist(), "model_features.pkl") 

print("\n💾 Saved: random_forest_model.pkl")