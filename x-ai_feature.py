# =====================================================
# XAI GUI VIEWER (FIXED - SAME PIPELINE AS YOUR CODE)
# =====================================================

import numpy as np
import pickle
import shap
import tensorflow as tf
import tkinter as tk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt
from lime.lime_tabular import LimeTabularExplainer
from pathlib import Path

# ================= PATH (GIỮ NGUYÊN CỦA BẠN) =================
DATA_DIR = Path(r"D:\luanvsn\.venv\final\data\preprocessed")
MODEL_DIR = Path("saved_models")

DATASET_NAME = "CIC17"
MODEL_NAME = "RandomForest"  # 👉 đổi nếu cần

# ================= LOAD DATA =================
X_test = np.load(DATA_DIR / f"preprocessed_{DATASET_NAME.lower()}_X_test.npy")
y_test = np.load(DATA_DIR / f"preprocessed_{DATASET_NAME.lower()}_y_test.npy")

if y_test.ndim > 1:
    y_test = np.argmax(y_test, axis=1)

feature_names = [f"F_{i}" for i in range(X_test.shape[1])]

# ================= LOAD MODEL =================
is_deep = MODEL_NAME in ["DNN", "CNN", "LSTM"]
needs_3d = MODEL_NAME in ["CNN", "LSTM"]

if is_deep:
    model = tf.keras.models.load_model(MODEL_DIR / f"{DATASET_NAME}_{MODEL_NAME}.h5")

    def predict_fn(X):
        if needs_3d:
            X = X.reshape((X.shape[0], 1, X.shape[1]))
        p = model.predict(X)
        return p if p.shape[1] > 1 else np.hstack([1-p, p])

else:
    with open(MODEL_DIR / f"{DATASET_NAME}_{MODEL_NAME}.pkl", "rb") as f:
        model = pickle.load(f)

    predict_fn = model.predict_proba

# ================= SHAP =================
if is_deep:
    background = X_test[:50]
    if needs_3d:
        background = background.reshape((background.shape[0], 1, background.shape[1]))
    explainer = shap.DeepExplainer(model, background)
else:
    if MODEL_NAME in ["RandomForest", "LightGBM"]:
        explainer = shap.TreeExplainer(model)
    else:
        explainer = shap.KernelExplainer(predict_fn, X_test[:50])

# ================= LIME =================
lime_explainer = LimeTabularExplainer(
    X_test[:100],
    feature_names=feature_names,
    class_names=["Benign", "Attack"],
    mode="classification"
)
# =====================================================
# GUI
# =====================================================

root = tk.Tk()
root.title(f"XAI Viewer - {MODEL_NAME} - {DATASET_NAME}")
root.geometry("1000x700")

frame_top = tk.Frame(root)
frame_top.pack(pady=10)

tk.Label(frame_top, text="Sample Index: ").pack(side=tk.LEFT)

entry_idx = tk.Entry(frame_top, width=10)
entry_idx.pack(side=tk.LEFT)

result_text = tk.Text(root, height=15)
result_text.pack(fill="x", padx=10, pady=10)
# ===== COLOR TAGS =====
result_text.tag_config("positive", foreground="red")
result_text.tag_config("negative", foreground="blue")
result_text.tag_config("title", foreground="black", font=("Arial", 10, "bold"))
result_text.tag_config("highlight", background="yellow")
frame_plot = tk.Frame(root)
frame_plot.pack(fill="both", expand=True)

canvas = None

def explain_sample(event=None):  # 👈 thêm event để dùng Enter
    global canvas

    result_text.delete(1.0, tk.END)

    try:
        idx = int(entry_idx.get())
    except:
        result_text.insert(tk.END, "❌ Index không hợp lệ\n")
        return

    if idx >= len(X_test):
        result_text.insert(tk.END, "❌ Index vượt dataset\n")
        return

    x = X_test[idx]

    # ===== TRUE =====
    result_text.insert(tk.END, f"Sample: {idx}\n")
    result_text.insert(tk.END, f"True: {y_test[idx]}\n")

    # ===== PRED =====
    try:
        pred = model.predict(x.reshape(1, -1))
        pred_label = pred[0] if pred.ndim == 1 else np.argmax(pred)
    except:
        pred = model.predict(x.reshape(1, 1, -1))
        pred_label = np.argmax(pred)

    result_text.insert(tk.END, f"Pred: {pred_label}\n")

    # ===== PROBA =====
    proba = predict_fn(x.reshape(1, -1))
    result_text.insert(tk.END, f"Proba: {proba}\n\n")

    # ===== CLEAR PLOT CŨ =====
    if canvas:
        canvas.get_tk_widget().destroy()
        plt.close('all')

    # ===== SHAP =====
    result_text.insert(tk.END, "--- SHAP ---\n")

    x_input = x.reshape(1, -1) if not needs_3d else x.reshape(1, 1, -1)

    sv = explainer.shap_values(x_input)
    sv = sv[1] if isinstance(sv, list) else sv

    if sv.ndim == 3:
        sv = sv[:, 0, :]

    top_idx = np.argsort(np.abs(sv[0]))[::-1][:10]

    result_text.insert(tk.END, "--- SHAP ---\n", "title")

    top_idx = np.argsort(np.abs(sv[0]))[::-1][:10]

    for i in top_idx:
        val = sv[0][i]
        fname = feature_names[i]

        tag = "positive" if val > 0 else "negative"

        # highlight top 3
        if i in top_idx[:3]:
            result_text.insert(tk.END, f"{fname}: {val:.4f}\n", (tag, "highlight"))
        else:
            result_text.insert(tk.END, f"{fname}: {val:.4f}\n", tag)

    # ===== SHAP PLOT =====
    if isinstance(explainer.expected_value, (list, np.ndarray)):
        base_value = explainer.expected_value[1]
    else:
        base_value = explainer.expected_value

    fig = plt.figure(figsize=(8, 3))  # 👈 nhỏ lại cho mượt

    shap.force_plot(
        base_value,
        sv[0],
        x,
        feature_names=feature_names,
        matplotlib=True,
        show=False
    )

    canvas = FigureCanvasTkAgg(fig, master=frame_plot)
    canvas.draw()
    canvas.get_tk_widget().pack(fill="both", expand=True)

    # ===== LIME =====
    result_text.insert(tk.END, "\n--- LIME ---\n")

    exp = lime_explainer.explain_instance(
        x,
        predict_fn,
        num_features=10
    )

    result_text.insert(tk.END, "\n--- LIME ---\n", "title")

    for feat, val in exp.as_list():
        tag = "positive" if val > 0 else "negative"

        if abs(val) > 0.1:
            result_text.insert(tk.END, f"{feat}: {val:.4f}\n", (tag, "highlight"))
        else:
            result_text.insert(tk.END, f"{feat}: {val:.4f}\n", tag)
# BUTTON
btn = tk.Button(root, text="Explain", command=explain_sample)
btn.pack(pady=5)

root.mainloop()