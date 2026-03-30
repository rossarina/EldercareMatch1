import pandas as pd
import gspread
import joblib
from oauth2client.service_account import ServiceAccountCredentials
from sklearn.neighbors import KNeighborsClassifier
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

print("📥 กำลังโหลดข้อมูลสำหรับเทรน KNN...")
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
# 2. TRAINING (Optimized for Smooth Ranking)
# =====================================
print("🚀 Training KNN (k=11, weights='distance')...")

# ปรับ k เป็น 11 เพื่อให้คะแนน ai_raw_% กระจายตัวดีขึ้น ไม่ตัดจบแค่ 0 หรือ 1
model = KNeighborsClassifier(
    n_neighbors=11, 
    weights='distance', 
    metric='euclidean'  # ใช้การวัดระยะห่างแบบมาตรฐาน
)

model.fit(X_train, y_train)

# =====================================
# 3. EVAL & SAVE
# =====================================
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print("\n" + "="*30)
print(f"👥 KNN Accuracy: {acc:.4f}")
print("="*30)
print(classification_report(y_test, y_pred))

joblib.dump(model, "knn_model.pkl")
joblib.dump(X_train.columns.tolist(), "model_features.pkl") 

print("\n💾 Saved: knn_model.pkl")