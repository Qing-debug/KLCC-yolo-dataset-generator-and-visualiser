import cv2
from typeguard import install_import_hook
from utils import BoundingBox, denormalise, drawBoundingBoxes, drawExtractedMeterReading, getCoordsFromOBBFormattedTxtFile
import re
from pathlib import Path
install_import_hook('utils')

#filenames in imgDirectory and LabelDirectory must abide by these rules: same file name (Barring the file type) and same total number of files
ImgDirectory = Path(r"")  #directory containing images
LabelDirectory = Path(r"") #directory containing label.txt file corresponding to each image
outputDrawnImgDirectory = Path(r"") #directory to output annotated images
imgWidth = 800
imgHeight = 800
for imgPath, labelPath in zip(ImgDirectory.glob("*.png"), LabelDirectory.glob("*.txt")):
    img = cv2.imread(str(imgPath))
    with open(str(labelPath), "r") as f:
        lines = f.readlines()
        drawnImage = None
        categories = []
        for line in lines:
            category = int(re.search(r'\d+', line).group())
            categories.append(category)
            bbox = BoundingBox(category, *getCoordsFromOBBFormattedTxtFile(line))
            bboxDenorm = denormalise(bbox, imgWidth, imgHeight)
            drawnImage = drawBoundingBoxes(bboxDenorm, img)
        drawnImage = drawExtractedMeterReading(drawnImage, categories, imgPath, labelPath)
        cv2.imwrite(str(outputDrawnImgDirectory) + '\\' + imgPath.name, drawnImage)
