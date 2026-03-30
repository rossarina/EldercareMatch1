import pandas as pd
import joblib
import gspread
import matplotlib.pyplot as plt
from oauth2client.service_account import ServiceAccountCredentials
from sklearn.metrics import (accuracy_score, f1_score, precision_score, 
                             recall_score, confusion_matrix, ConfusionMatrixDisplay,
                             roc_auc_score, roc_curve)

# =====================================
# 1. CONFIG & LOAD DATA
# =====================================
SERVICE_ACCOUNT_FILE = "eldercarematch-fdb3c03a4ef3.json"
GOOGLE_SHEET_NAME = "ElderCareMatch_Data"

MODELS = {
    "RandomForest": "random_forest_model.pkl",
    "NeuralNetwork": "neural_network_model.pkl",
    "LogisticRegression": "logistic_regression_model.pkl",
    "KNN": "knn_model.pkl"
}

scope = ["https://spreadsheets.google.com/feeds", "https://www.googleapis.com/auth/drive"]
creds = ServiceAccountCredentials.from_json_keyfile_name(SERVICE_ACCOUNT_FILE, scope)
client = gspread.authorize(creds)
spreadsheet = client.open(GOOGLE_SHEET_NAME)

print("📥 กำลังโหลดข้อมูลชุดทดสอบ...")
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

test_df = add_skill_integrity_feature(test_df)
X_test = test_df.drop(columns=['match_label'])
y_test = test_df['match_label']

# =====================================
# 2. EVALUATION & ROC CURVE
# =====================================
comparison_data = []
plt.figure(figsize=(10, 8)) # สำหรับวาด ROC Curve รวมกัน

print("\n🚀 เริ่มการประเมินประสิทธิภาพ (รวม ROC-AUC)...")

for name, file in MODELS.items():
    try:
        model = joblib.load(file)
        y_pred = model.predict(X_test)
        
        # สำหรับ ROC-AUC ต้องใช้ความน่าจะเป็น (Probability)
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
        else:
            # ถ้าเป็นโมเดลที่ไม่มี predict_proba (ซึ่ง 4 ตัวนี้มีหมด)
            y_prob = y_pred 

        # คำนวณ Metrics
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_prob)
        
        comparison_data.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "F1-Score": round(f1, 4),
            "ROC-AUC": round(auc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4)
        })
        
        # วาดเส้น ROC Curve
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        plt.plot(fpr, tpr, label=f'{name} (AUC = {auc:.3f})')

    except Exception as e:
        print(f"❌ เกิดข้อผิดพลาดกับโมเดล {name}: {e}")

# ปรับแต่งกราฟ ROC
plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
plt.xlabel('False Positive Rate (คนที่ไม่ใช่แต่ AI บอกใช่)')
plt.ylabel('True Positive Rate (คนที่เป็นเพชร AI หาเจอจริง)')
plt.title('Comparison of ROC Curves (ความสามารถในการแยกแยะคนดูแล)')
plt.legend(loc='lower right')
plt.grid(alpha=0.3)
plt.show()

# =====================================
# 3. SHOW SUMMARY TABLE
# =====================================
comparison_df = pd.DataFrame(comparison_data)
print("\n📋 ตารางสรุปผลเปรียบเทียบ (เรียงตาม ROC-AUC):")
print(comparison_df.sort_values(by="ROC-AUC", ascending=False).to_string(index=False))

# บันทึกลง Google Sheet
try:
    ws_name = "Final_Model_Comparison"
    try: spreadsheet.del_worksheet(spreadsheet.worksheet(ws_name))
    except: pass
    ws = spreadsheet.add_worksheet(title=ws_name, rows="20", cols="10")
    ws.update([comparison_df.columns.values.tolist()] + comparison_df.values.tolist())
    print(f"\n✅ รายงานฉบับสมบูรณ์บันทึกลงใน '{ws_name}' แล้ว!")
except Exception as e:
    print(f"⚠️ บันทึก Sheet ไม่สำเร็จ: {e}")