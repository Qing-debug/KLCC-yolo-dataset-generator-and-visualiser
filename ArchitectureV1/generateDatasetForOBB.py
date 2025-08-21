from typeguard import install_import_hook
import re
from pathlib import Path
install_import_hook('utils')
from utils import *



# algorithm for creating rotated images:
inputImgDirectory = Path(r"") #directory containing images at 0 degree rotation (upright)
outputImgDirectory = Path(r"") #directory to output images rotated by 0, 90, 180, 270 degrees
#
error_list = []
for imgPath in inputImgDirectory.glob("*.jpg"):
    img = cv2.imread(str(imgPath))
    imgLength, imgWidth = img.shape[:2]
    if not (795 <= imgLength <= 805) or not (795 <= imgWidth <= 805):
        error_list.append(str(imgPath))
if error_list:
    for error_location in error_list:
        print("Please resize image at the following path to 800x800:", error_location)
    raise Exception("There exists incorrectly formatted images in our input image directory. Please format them to the"
                    "appropriate size or remove them and their corresponding txt label files completely.")


for imgPath in inputImgDirectory.glob("*.jpg"):
    imgNameLen = len(imgPath.name)
    ImgName = imgPath.name[0 : imgNameLen - 4]
    img = cv2.imread(str(imgPath))
    rotated_0 = img
    rotated_90 = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    rotated_180 = cv2.rotate(img, cv2.ROTATE_180)
    rotated_270 = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    cv2.imwrite(str(outputImgDirectory) + '\\' + ImgName + "rotated_0.png", rotated_0)
    cv2.imwrite(str(outputImgDirectory) + '\\' + ImgName + "rotated_90.png", rotated_90)
    cv2.imwrite(str(outputImgDirectory) + '\\' + ImgName + "rotated_180.png", rotated_180)
    cv2.imwrite(str(outputImgDirectory) + '\\' + ImgName + "rotated_270.png", rotated_270)


# algorithm for creating corresponding label txt files:
imgWidth = 800
imgHeight = 800
inputLabelDirectory = Path(r"") #directory path containing label.txt files for images at 0 degree rotation in yolo OBB format
outputLabelDirectory = Path(r"") #directory path  to output matching label.txt files for each of the newly rotated images
for txtFilePath in inputLabelDirectory.glob("*.txt"):
    txtFileNameLen = len(str(txtFilePath.name))
    txtFileName = txtFilePath.name[0: txtFileNameLen - 4]
    with open(str(txtFilePath), "r") as inF:
        for rotationAngle in RotationAngles:
            endOfOutputFileName = "rotated_0.txt" if rotationAngle.value == 0 else "rotated_90.txt" if rotationAngle.value == 90 else "rotated_180.txt" if rotationAngle.value == 180 else "rotated_270.txt"
            outputFile = str(outputLabelDirectory) + "\\" + txtFileName + endOfOutputFileName
            with open(outputFile, "x") as outF:
                inF.seek(0)
                for line in inF:
                    category = int(re.search(r'\d+', line).group()) ##get class
                    bbox = BoundingBox(category, *getCoordsFromOBBFormattedTxtFile(line))
                    bboxDenorm = denormalise(bbox, imgWidth, imgHeight)
                    listOfCoords = []
                    for x, y in bboxDenorm.getPoints():
                        xCenterAsOrigin, yCenterAsOrigin = TopLeftToCenterCoords(x, y, imgWidth, imgHeight)
                        xRotated, yRotated = RotatePointClockwise(rotationAngle.value, xCenterAsOrigin, yCenterAsOrigin)
                        xTopleftAsOrigin, yTopleftAsOrigin = CenterToTopLeftCoords(xRotated, yRotated, imgWidth, imgHeight)
                        listOfCoords.append(xTopleftAsOrigin)
                        listOfCoords.append(yTopleftAsOrigin)
                    bboxNorm = normalise(BoundingBox(bbox.getCategory(), *listOfCoords), imgWidth, imgHeight)
                    listOfStrCoords = [str(bbox.getCategory())] + [str(s) for tup in bboxNorm.getPoints() for s in tup]
                    listOfStrCoords[-1] = listOfStrCoords[-1] + '\n'
                    outputLine = ' '.join(listOfStrCoords)
                    outF.write(outputLine)



