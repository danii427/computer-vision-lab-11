# Computer Vision Lab 11

This is my Computer Vision Lab 11 work from NIIT.

In this lab I made a small custom dataset with two classes, product and damaged_product, and split it into train, validation and test folders. I converted the boxes to YOLO label format, checked that every image had a matching label, and drew the boxes on a few images to make sure they lined up.

Then I trained YOLOv8n for 20 epochs and also fine-tuned a pretrained Faster R-CNN on the same data. YOLOv8 got an mAP@0.5 of 0.965 and ran in about 56 ms per image. Faster R-CNN took about 2855 ms per image on CPU, so it was much slower. That makes sense because YOLO checks the image in one pass, while Faster R-CNN first proposes regions and then classifies them.

I also compared YOLOv8n with YOLOv8s. The small model scored a bit higher, but the nano model was about twice as fast, so I would pick nano for real-time use.

Run it with:

```bash
pip install ultralytics torch torchvision opencv-python numpy matplotlib
python computer_vision_lab_11.py
```

You will need your own custom dataset in YOLO format with a data.yaml file. The training parts take a while on CPU.
