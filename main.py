# ===========================
# IMPORTS
# ===========================
import os
import time
import random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import cv2

from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.preprocessing import label_binarize
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# ===========================
# DATA PATH
# ===========================
data_dir = r"C:\Train Data-20260425T101045Z-3-001\Train Data"

print("Dataset folders:", os.listdir(data_dir))

img_size = (256, 256)
batch_size = 32

# ===========================
# DATA GENERATORS
# ===========================
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2,
    rotation_range=10,
    zoom_range=0.15,
    width_shift_range=0.05,
    height_shift_range=0.05,
    horizontal_flip=True
)

train_data = train_datagen.flow_from_directory(
    data_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    subset='training'
)

val_data = train_datagen.flow_from_directory(
    data_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

# ===========================
# CLASS WEIGHTS
# ===========================
labels = train_data.classes
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(labels),
    y=labels
)
class_weights = dict(enumerate(class_weights))

# ===========================
# MODEL
# ===========================
base_model = EfficientNetB0(
    weights='imagenet',
    include_top=False,
    input_shape=(256,256,3)
)

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)

x = Dense(512, activation='relu')(x)
x = Dropout(0.5)(x)

x = Dense(128, activation='relu')(x)
x = Dropout(0.3)(x)

outputs = Dense(train_data.num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=outputs)

# Freeze base layers
for layer in base_model.layers:
    layer.trainable = False

model.compile(
    optimizer=Adam(learning_rate=3e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# ===========================
# CALLBACKS
# ===========================
callbacks = [
    EarlyStopping(patience=4, restore_best_weights=True),
    ReduceLROnPlateau(factor=0.3, patience=2),
    ModelCheckpoint("best_model.h5", monitor='val_accuracy', save_best_only=True)
]

# ===========================
# TRAINING PHASE 1
# ===========================
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=20,
    class_weight=class_weights,
    callbacks=callbacks
)

# ===========================
# FINE TUNING
# ===========================
for layer in base_model.layers[-120:]:
    layer.trainable = True

model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history_fine = model.fit(
    train_data,
    validation_data=val_data,
    epochs=10,
    class_weight=class_weights,
    callbacks=callbacks
)

# ===========================
# PREDICTIONS
# ===========================
val_data.reset()
y_true = val_data.classes
y_pred_probs = model.predict(val_data)
y_pred = np.argmax(y_pred_probs, axis=1)

# ===========================
# METRICS
# ===========================

# 1. Accuracy
accuracy = np.mean(y_true == y_pred)

# 2. Precision / Recall / F1
report = classification_report(
    y_true,
    y_pred,
    target_names=list(val_data.class_indices.keys()),
    digits=4
)

# 3. Confusion Matrix
cm = confusion_matrix(y_true, y_pred)

# 4. Per-Class Accuracy
per_class_acc = cm.diagonal() / cm.sum(axis=1)

# 5. ROC-AUC
y_true_bin = label_binarize(y_true, classes=range(train_data.num_classes))
roc_auc = roc_auc_score(y_true_bin, y_pred_probs, multi_class='ovr')

# ===========================
# PRINT RESULTS
# ===========================
print("\n===== FINAL RESULTS =====")
print(f"Overall Accuracy: {accuracy:.4f}")
print(f"ROC-AUC Score: {roc_auc:.4f}\n")
print(report)

print("\nPer-Class Accuracy:")
for i, cls in enumerate(val_data.class_indices.keys()):
    print(f"{cls}: {per_class_acc[i]:.4f}")

# ===========================
# CONFUSION MATRIX
# ===========================
plt.figure(figsize=(7,6))
sns.heatmap(cm, annot=True, fmt='d',
            xticklabels=val_data.class_indices.keys(),
            yticklabels=val_data.class_indices.keys(),
            cmap='Blues')
plt.title("Confusion Matrix")
plt.show()

# ===========================
# ROC CURVE (IMPROVED)
# ===========================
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

# ===========================
# INFERENCE TIME
# ===========================
start = time.time()
_ = model.predict(val_data)
end = time.time()

print("\nInference Time:", end - start)
print("Avg per image:", (end - start)/len(val_data.filenames))

# ===========================
# GRAD-CAM
# ===========================
def generate_gradcam(model, img_path, layer_name="top_conv"):
    img = tf.keras.preprocessing.image.load_img(img_path, target_size=(256,256))
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)

    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        class_idx = np.argmax(predictions[0])
        loss = predictions[:, class_idx]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = np.maximum(heatmap, 0)
    heatmap /= np.max(heatmap) + 1e-8

    return heatmap, class_idx


def overlay_gradcam(img_path, heatmap):
    img = cv2.imread(img_path)
    img = cv2.resize(img, (256,256))

    heatmap = cv2.resize(heatmap, (256,256))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    return cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)


# ===========================
# DISPLAY GRAD-CAM
# ===========================
sample_images = random.sample(val_data.filepaths, 4)

plt.figure(figsize=(10,10))

for i, img_path in enumerate(sample_images):
    heatmap, pred_class = generate_gradcam(model, img_path)
    overlay = overlay_gradcam(img_path, heatmap)

    plt.subplot(2,2,i+1)
    plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    plt.title(f"Predicted: {list(val_data.class_indices.keys())[pred_class]}")
    plt.axis("off")

plt.suptitle("Grad-CAM Visualization")
plt.show()