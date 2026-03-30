import pandas as pd
import gspread
import joblib
from oauth2client.service_account import ServiceAccountCredentials
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report

# =====================================
# 1. LOAD DATA
# =====================================
SERVICE_ACCOUNT_FILE = "eldercarematch-fdb3c03a4ef3.json"
GOOGLE_SHEET_NAME = "ElderCareMatch_Data"

scope = ["https://spreadsheets.google.com/feeds", "https://www.googleapis.com/auth/drive"]
creds = ServiceAccountCredentials.from_json_keyfile_name(SERVICE_ACCOUNT_FILE, scope)
client = gspread.authorize(creds)
spreadsheet = client.open(GOOGLE_SHEET_NAME)

train_df = pd.DataFrame(spreadsheet.worksheet("ML_Train_Scaled").get_all_records())
test_df = pd.DataFrame(spreadsheet.worksheet("ML_Test_Scaled").get_all_records())

# (ฟังก์ชันจัดการ Skill Gap เหมือนเดิม)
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
# 2. TRAINING NEURAL NETWORK (THE "BALANCED" MODEL)
# =====================================
print("🚀 Training Neural Network for Real-World Ranking...")
model = MLPClassifier(
    hidden_layer_sizes=(32, 16),    # ขนาดกำลังดี ไม่เล็กจนโง่ ไม่ใหญ่จนจำ
    activation='tanh',              # สำคัญ! ทำให้คะแนนลื่นไหลกว่า logistic/relu
    solver='adam', 
    alpha=0.01,                     # บทลงโทษน้อยลง เพื่อให้โมเดลกล้า "มั่นใจ" ขึ้น
    learning_rate_init=0.001, 
    max_iter=3000, 
    random_state=42, 
    early_stopping=True,
    validation_fraction=0.1         # ใช้ข้อมูลตรวจสอบน้อยลง เพื่อให้มีข้อมูลเทรนมากขึ้น
)

model.fit(X_train, y_train)

# =====================================
# 3. EVAL & SAVE
# =====================================
y_pred = model.predict(X_test)
print(f"\n🧠 NN Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(classification_report(y_test, y_pred))

joblib.dump(model, "neural_network_model.pkl")
joblib.dump(X_train.columns.tolist(), "model_features.pkl") 
print("💾 Saved: neural_network_model.pkl (Ready for App)")