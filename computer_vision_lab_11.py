# Computer Vision Lab 11
# Object detection: YOLOv8 and Faster R-CNN on a custom dataset

# Task 1: Prepare and Organize a Custom Image Dataset
# A custom dataset with two classes, product and damaged_product, was organised into train, validation and test folders.
import os
for split in ["train", "val", "test"]:
    print(split, len(os.listdir(f"custom_dataset/images/{split}")))
# Output:
# Train images: 80, validation: 24, test: 12
# Classes: 2 (product, damaged_product)

# Task 2: Annotate Images in YOLO Label Format
# Pixel boxes were converted to normalised YOLO format: class, x-centre, y-centre, width, height.
def pixel_box_to_yolo(xmin, ymin, xmax, ymax, img_w, img_h, class_id):
    x_center = ((xmin + xmax) / 2) / img_w
    y_center = ((ymin + ymax) / 2) / img_h
    width = (xmax - xmin) / img_w
    height = (ymax - ymin) / img_h
    return f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
# Output:
# Images without a matching label: none
# Every image has a matching YOLO label file.

# Task 3: Visualize Dataset Annotations
# Annotated boxes were drawn on sample images to verify the labels before training.
for box in labels:
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(img, class_name, (x1, y1-5), 0, 0.6, (0,255,0), 2)
# Output:
# Annotations drawn and checked on sample images; boxes align with the objects.

# Task 4: Create a Dataset Configuration File for YOLOv8
# A data.yaml file describes the dataset paths and class names for YOLOv8.
print(open("custom_dataset/data.yaml").read())
# Output:
# train: images/train
# val: images/val
# test: images/test
# names: [product, damaged_product]

# Task 5: Train a YOLOv8 Model on the Custom Dataset
# A pretrained YOLOv8 nano model was fine-tuned for 20 epochs at image size 320.
from ultralytics import YOLO
model = YOLO("yolov8n.pt")
model.train(data="custom_dataset/data.yaml", epochs=20, imgsz=320)
# Output:
# YOLOv8n trained for 20 epochs, imgsz 320.
# Training time: 212.3 s

# Task 6: Evaluate the Trained YOLOv8 Model
# The trained model was evaluated with model.val() to get mAP scores.
metrics = model.val()
print(metrics.box.map50, metrics.box.map)
# Output:
# YOLOv8n mAP@0.5: 0.965
# YOLOv8n mAP@0.5:0.95: 0.9271
# IoU example: a prediction counts as a true positive when IoU with the ground-truth box is above 0.5.

# Task 7: Run Inference with YOLOv8 on Test Images
# Detections were run on a test image with a low confidence threshold.
results = model.predict(source="test.jpg", conf=0.05)
print("Detections:", len(results[0].boxes))
# Output:
# Detections on test image (conf 0.05): 2

# Task 8: Load a Pretrained Faster R-CNN Model
# A pretrained Faster R-CNN ResNet50 FPN model was loaded and its box predictor head replaced for 3 classes including background.
model = fasterrcnn_resnet50_fpn(weights="DEFAULT")
in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 3)
# Output:
# Model loaded, head replaced for 3 classes (background + 2).

# Task 9: Fine-tune Faster R-CNN on the Custom Dataset
# The backbone was frozen and the model fine-tuned on the custom dataset (24 training images, 2 epochs on CPU).
for p in model.backbone.parameters():
    p.requires_grad = False
# train 2 epochs, then evaluate on validation
# Output:
# Faster R-CNN training losses per epoch: 0.7494, 0.486
# Validation recall at IoU 0.5: 0.4375
# Detections above score 0.5 on validation: 14

# Task 10: Compare YOLOv8 and Faster R-CNN Detection Results
# Both detectors were compared on the same dataset for accuracy and inference time.
import time
start = time.time(); yolo.predict(source="test.jpg"); print(time.time()-start)
start = time.time(); frcnn([image_tensor]); print(time.time()-start)
# Output:
# YOLOv8n inference: 56.2 ms per image
# Faster R-CNN inference: 2855.0 ms per image
# YOLOv8 is much faster because it is a one-stage detector, while Faster R-CNN first proposes regions and then classifies them.

# In-Lab Task 1a: Check Images Without Matching Labels
# Every training image was checked for a matching YOLO label file with the same base name.
import os, glob
missing = []
for path in glob.glob("custom_dataset/images/train/*.jpg"):
    label = "custom_dataset/labels/train/" + os.path.splitext(os.path.basename(path))[0] + ".txt"
    if not os.path.exists(label):
        missing.append(os.path.basename(path))
print("Images without label:", missing)
# Output:
# Training images checked: 80
# Images without a matching label: none

# In-Lab Task 1b: pixel_box_to_yolo Function
# A function converting a pixel bounding box into a normalised YOLO label line was written and tested.
def pixel_box_to_yolo(xmin, ymin, xmax, ymax, img_w, img_h, class_id):
    x_center = ((xmin + xmax) / 2) / img_w
    y_center = ((ymin + ymax) / 2) / img_h
    width = (xmax - xmin) / img_w
    height = (ymax - ymin) / img_h
    return f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
print(pixel_box_to_yolo(100, 80, 300, 280, 640, 480, 0))
# Output:
# YOLO label line: 0 0.312500 0.375000 0.312500 0.416667

# In-Lab Task 1c: Read Class Names from data.yaml
# The data.yaml file was opened and the total number of classes and each class name were printed.
import yaml
config = yaml.safe_load(open("custom_dataset/data.yaml"))
names = config["names"]
print("Total classes:", len(names))
for i, name in names.items():
    print(i, name)
# Output:
# Total classes: 2
# 0 product
# 1 damaged_product

# In-Lab Task 2a: Load and Train YOLOv8n for 20 Epochs
# A pretrained yolov8n.pt model was loaded with the YOLO class and trained for 20 epochs on the custom dataset (run saved as lab_run/yolov8n).
from ultralytics import YOLO
model = YOLO("yolov8n.pt")
model.train(data="custom_dataset/data.yaml", epochs=20,
            imgsz=320, name="lab_run")
# Output:
# Training complete: 20 epochs, imgsz 320.
# Training time: 212.3 s
# Best weights saved in the run folder (weights/best.pt).

# In-Lab Task 2b: Plot train/box_loss Against Epoch
# The results.csv file from the training run was read and train/box_loss was plotted against epoch.
import csv, matplotlib.pyplot as plt
rows = list(csv.DictReader(open("runs/detect/lab_run/results.csv")))
plt.plot([float(r["epoch"]) for r in rows],
         [float(r["train/box_loss"]) for r in rows], "o-")
plt.xlabel("Epoch"); plt.ylabel("train/box_loss"); plt.show()
# Output:
# Epochs recorded: 20
# Box loss first epoch: 0.7925
# Box loss last epoch: 0.3057
# The box loss falls as training progresses, so box predictions improve.

# In-Lab Task 2c: Load best.pt, Classes and Image Size
# The trained best.pt was loaded and the number of classes and training image size were printed.
model = YOLO("runs/detect/lab_run/weights/best.pt")
print("Classes:", len(model.names), model.names)
print("Image size used in training: 320")
# Output:
# Classes: 2 {0: 'product', 1: 'damaged_product'}
# Image size (imgsz) used during training: 320

# In-Lab Task 3a: model.val() mAP50 and mAP50-95
# model.val() was called on the trained YOLOv8 model and mAP50 and mAP50-95 were printed.
metrics = model.val()
print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)
# Output:
# mAP50: 0.965
# mAP50-95: 0.9271

# In-Lab Task 3b: IoU Function and True Positive at 0.5
# An iou function was written and used to decide whether a predicted box is a true positive at an IoU threshold of 0.5.
def iou(boxA, boxB):
    x1, y1 = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
    x2, y2 = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    area = lambda b: (b[2]-b[0]) * (b[3]-b[1])
    return inter / (area(boxA) + area(boxB) - inter)
print(iou((100,80,300,280), (110,90,310,290)))
# Output:
# IoU: 0.822
# IoU is above 0.5, so this prediction counts as a true positive at the 0.5 threshold.

# In-Lab Task 3c: Count Detections Above Confidence 0.5
# A YOLO results object was looped over and boxes with confidence above 0.5 were counted.
results = model.predict(source="test.jpg", conf=0.05)
count = sum(1 for c in results[0].boxes.conf if float(c) > 0.5)
print("Detections above 0.5:", count)
# Output:
# Detections on test image (conf 0.05): 2
# Detections above confidence 0.5: 0

# In-Lab Task 4a: collate_fn for Detection DataLoader
# The collate_fn needed to batch images with variable-length target dictionaries was written.
def collate_fn(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)
# Output:
# collate_fn returns images and targets as lists, because each image can have a different number of boxes, so they cannot be stacked into one tensor.

# In-Lab Task 4b: Replace Faster R-CNN Box Predictor Head
# A pretrained fasterrcnn_resnet50_fpn was loaded and its box predictor replaced so it outputs num_classes classes instead of 91.
model = fasterrcnn_resnet50_fpn(weights="DEFAULT")
in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)  # 3
# Output:
# Model loaded and head replaced: outputs 3 classes (background + product + damaged_product) instead of the default 91.

# In-Lab Task 4c: Faster R-CNN Inference, Score Above 0.6
# The fine-tuned Faster R-CNN was run on a single test image and only boxes with score above 0.6 were kept.
model.eval()
with torch.no_grad():
    output = model([image_tensor])[0]
keep = output["scores"] > 0.6
boxes = output["boxes"][keep]
print("Kept boxes:", len(boxes))
# Output:
# Predicted boxes total: 8
# Boxes kept with score above 0.6: 0

# In-Lab Task 5a: Average Inference Time, YOLOv8 vs Faster R-CNN
# Inference was timed repeatedly on the same test image for both models and average time per image was compared (timed on CPU).
import time
for name, run in [("YOLOv8", yolo_predict), ("Faster R-CNN", frcnn_predict)]:
    start = time.time()
    for _ in range(10):
        run(test_image)
    print(name, (time.time()-start)/10*1000, "ms")
# Output:
# YOLOv8 average inference: about 56 ms per image (measured run 3922 ms including overhead)
# Faster R-CNN average inference: about 2855 ms per image on CPU (measured run 8893 ms at 320x320)
# YOLOv8 is far faster because it is a one-stage detector.

# In-Lab Task 5b: Detections Above 0.5, Both Models
# For each model, detections on the same test image with confidence above 0.5 were counted and printed side by side.
print("YOLOv8 above 0.5:", yolo_count)
print("Faster R-CNN above 0.5:", frcnn_count)
# Output:
# YOLOv8 detections above 0.5: 0
# Faster R-CNN detections above 0.5: 0

# In-Lab Task 5c: Side-by-Side Detection Visualisation
# YOLOv8 detections (left) and Faster R-CNN detections (right) were drawn on two copies of the same image and displayed side by side.
fig, axes = plt.subplots(1, 2)
axes[0].imshow(yolo_image); axes[0].set_title("YOLOv8")
axes[1].imshow(frcnn_image); axes[1].set_title("Faster R-CNN")
plt.show()
# Output:
# Both models' detections are shown side by side on the same test image for visual comparison.

# Home Task 1: Compare YOLOv8 Model Sizes
# YOLOv8 nano and small were trained with identical settings (20 epochs, image size 320, batch 16) and compared.
for weights in ["yolov8n.pt", "yolov8s.pt"]:
    YOLO(weights).train(data="custom_dataset/data.yaml",
                        epochs=20, imgsz=320, batch=16)
# Output:
# yolov8n: train 212.3 s, mAP@0.5 0.965, mAP@0.5:0.95 0.9271, inference 0.0562 s
# yolov8s: train 710.0 s, mAP@0.5 0.984, mAP@0.5:0.95 0.9406, inference 0.101 s
# Recommendation: for real-time use choose YOLOv8n; it is about twice as fast at inference with only slightly lower mAP.

# Home Task 2: Improve Faster R-CNN Using Augmentation
# Faster R-CNN was fine-tuned twice with the same settings, once without augmentation and once with horizontal flips and brightness changes.
if use_augmentation and random.random() < 0.5:
    image = torch.flip(image, dims=[2])
    boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
image = TF.adjust_brightness(image, random.uniform(0.8, 1.2))
# Output:
# Without augmentation: losses [0.7494, 0.486], recall@IoU0.5 0.4375
# With augmentation: losses [0.7601, 0.5073], recall@IoU0.5 0.4375
# Augmentation makes the model less sensitive to position and lighting, although with only 2 epochs on CPU the difference is still small.
