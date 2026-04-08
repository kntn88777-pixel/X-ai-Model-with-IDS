# =====================================================
# SPARSITY_TEST_FIXED.PY - ĐÃ SỬA KeyError: 1
# =====================================================

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd
import pickle
import tensorflow as tf
from lime.lime_tabular import LimeTabularExplainer
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')
tf.get_logger().setLevel('ERROR')

# ====================== PATHS ======================
DATA_DIR = Path(r"D:\luanvsn\.venv\final\data\preprocessed")
MODEL_DIR = Path("saved_models")
SAVE_DIR = Path("sparsity_test_fixed")
SAVE_DIR.mkdir(exist_ok=True)

# ====================== CẤU HÌNH ======================
dataset_name = "NSL-KDD"
model_name = "RandomForest"        # Bạn có thể đổi thành DNN, MLP, LightGBM...
N_SAMPLES = 30

print(f"=== TEST SPARSITY LIME - DATASET: {dataset_name} | MODEL: {model_name} ===\n")

# Load dữ liệu
X_test = np.load(DATA_DIR / f"preprocessed_nsl-kdd_X_test.npy")
y_test = np.load(DATA_DIR / f"preprocessed_nsl-kdd_y_test.npy")

if y_test.ndim > 1:
    y_test = np.argmax(y_test, axis=1)

total_features = X_test.shape[1]
feature_names = [f"Feature_{i}" for i in range(total_features)]

print(f"Total features: {total_features}")

# ==================== LOAD MODEL ====================
print(f"Đang load model: {model_name}")

if model_name in ["DNN", "CNN"]:
    model = tf.keras.models.load_model(MODEL_DIR / f"{dataset_name}_{model_name}.h5")
    is_deep = True
    needs_3d = (model_name == "CNN")
else:
    with open(MODEL_DIR / f"{dataset_name}_{model_name}.pkl", "rb") as f:
        model = pickle.load(f)
    is_deep = False
    needs_3d = False

# ==================== PREDICT WRAPPER ====================
def predict_wrapper(X):
    if needs_3d:
        X = X.reshape((X.shape[0], 1, X.shape[1]))
    if is_deep:
        preds = model.predict(X, verbose=0)
        if preds.shape[1] == 1:
            preds = np.hstack([1 - preds, preds])
        return preds
    else:
        # RandomForest và các model sklearn thường dùng predict_proba
        return model.predict_proba(X)

# ==================== TẠO LIME EXPLAINER ====================
lime_explainer = LimeTabularExplainer(
    X_test[:100],
    feature_names=feature_names,
    class_names=["Benign", "Attack"],
    mode="classification"
)

print(f"Đang tính Sparsity cho {N_SAMPLES} samples...\n")

sparsity_values = []
num_features_used = []

for i in range(N_SAMPLES):
    idx = np.random.randint(0, len(X_test))
    x_sample = X_test[idx]

    try:
        # Tạo explanation - Quan trọng: chỉ rõ num_features và top_labels
        exp = lime_explainer.explain_instance(
            x_sample,
            predict_wrapper,
            num_features=total_features,      # Cho phép nhiều features nhất có thể
            top_labels=1
        )

        # SỬA LỖI KeyError: Lấy explanation cho class 1 (Attack)
        if 1 in exp.local_exp:
            label = 1
        elif 0 in exp.local_exp:
            label = 0
        else:
            label = list(exp.local_exp.keys())[0]

        # Lấy danh sách features và weights
        exp_list = exp.local_exp[label]
        weights = [abs(v) for _, v in exp_list]

        non_zero_count = sum(1 for w in weights if w > 1e-5)
        sparsity = round(non_zero_count / total_features, 6)

        sparsity_values.append(sparsity)
        num_features_used.append(non_zero_count)

        print(f"Sample {i+1:2d} | Features used: {non_zero_count:2d}/{total_features} | Sparsity = {sparsity:.4f}")

    except Exception as e:
        print(f"Sample {i+1:2d} | Lỗi: {e}")
        continue

# ====================== KẾT QUẢ TỔNG HỢP ======================
if sparsity_values:
    print("\n" + "="*75)
    print("KẾT QUẢ TỔNG HỢP SPARSITY LIME")
    print("="*75)
    print(f"Mean Sparsity  : {np.mean(sparsity_values):.4f}")
    print(f"Std  Sparsity  : {np.std(sparsity_values):.4f}")
    print(f"Min Sparsity   : {min(sparsity_values):.4f}")
    print(f"Max Sparsity   : {max(sparsity_values):.4f}")
    print(f"Trung bình số features LIME dùng: {np.mean(num_features_used):.1f} / {total_features}")

    # Lưu kết quả
    df = pd.DataFrame({
        "sample_id": range(1, len(sparsity_values) + 1),
        "sparsity_lime": sparsity_values,
        "num_features_used": num_features_used
    })

    output_file = SAVE_DIR / f"{dataset_name}_{model_name}_sparsity_result.xlsx"
    df.to_excel(output_file, index=False)

    print(f"\n✅ Đã lưu kết quả tại: {output_file}")
else:
    print("Không có sample nào tính được sparsity.")

print("\nHoàn tất test Sparsity.")