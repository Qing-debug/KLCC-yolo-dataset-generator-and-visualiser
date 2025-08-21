from ultralytics import YOLO
from pathlib import Path
from utils import drawUsingInferenceData
import cv2
import time

model = YOLO(r"") #path to model
test_img_dir = Path(r"") #directory containing test images
output_img_dir = Path(r"") #directory to output images we ran inference on
i = 0
for imgPath in test_img_dir.glob("*.png"):
    # i = i + 1
    #Most of the prediction issues should be fixed after we increase our training data size.
    results = model.predict(source=str(imgPath), imgsz=800, iou = 0.5, conf = 0.1, agnostic_nms=True, save = True)
    img = cv2.imread(str(imgPath))
    print(results[0].obb)
    print(results[0].obb.xywhr)
    clss = results[0].obb.cls.tolist()
    confidences = results[0].obb.conf.tolist()
    bounding_boxes_coords = results[0].obb.xyxyxyxy.tolist()
    print(clss, confidences)
    drawn_img = drawUsingInferenceData(img,clss, confidences, bounding_boxes_coords)
    output_img_name = imgPath.name[:-4]
    output_img_path = str(output_img_dir / output_img_name) + ".png"
    cv2.imwrite(output_img_path, drawn_img)
    # if i >= 4:
    #     break


