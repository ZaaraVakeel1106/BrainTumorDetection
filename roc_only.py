import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.preprocessing import label_binarize

# =========================
# PATH TO DATA
# =========================
data_dir = r"C:\Users\zaara\OneDrive\Desktop\Train Data-20260425T101045Z-3-001\Train Data"

# =========================
# LOAD MODEL
# =========================
model = load_model("best_model.h5")

# =========================
# DATA GENERATOR
# =========================
img_size = (256, 256)
batch_size = 32

datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

val_data = datagen.flow_from_directory(
    data_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

# =========================
# PREDICTIONS
# =========================
print("Predicting...")
y_pred_probs = model.predict(val_data)
y_true = val_data.classes

# =========================
# BINARIZE LABELS
# =========================
y_true_bin = label_binarize(y_true, classes=range(val_data.num_classes))

# =========================
# ROC CURVE
# =========================
print("Generating ROC Curve...")

plt.figure(figsize=(8,6))

for i, class_name in enumerate(val_data.class_indices.keys()):
    fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_probs[:, i])
    auc_score = roc_auc_score(y_true_bin[:, i], y_pred_probs[:, i])
    
    plt.plot(fpr, tpr, label=f"{class_name} (AUC = {auc_score:.2f})")

# random baseline
plt.plot([0,1], [0,1], 'k--')

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC-AUC Curve")
plt.legend()
plt.grid()

plt.show()