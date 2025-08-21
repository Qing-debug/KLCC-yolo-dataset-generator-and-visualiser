from pathlib import Path
import cv2
import shutil
from utils import simplifyName

inputImgDir = Path(r"") #directory containing images at 0 degree rotation (upright)
error_list = []
for imgPath in inputImgDir.glob("*.jpg"):
    # imgNameLen = len(imgPath.name)
    # ImgName = imgPath.name[0 : imgNameLen - 4]
    img = cv2.imread(str(imgPath))
    imgLength, imgWidth = img.shape[:2]
    if not (795 <= imgLength <= 805) or not (795 <= imgWidth <= 805):
        error_list.append(str(imgPath))
if error_list:
    for error_location in error_list:
        print("Please resize image at the following path to 800x800:", error_location)
    raise Exception("There exists incorrectly formatted images in our input image directory. Please format them to the"
                    "appropriately.")


outputImgDir = Path(r"") #directory to output rotated (0, 90, 180, 270) images such that it's in the correct format for training classification model
if outputImgDir.exists():
    print("outputImgDir already exists. Recursively deleting it.")
    shutil.rmtree(str(outputImgDir), ignore_errors=False)


print("creating outputImgDir and subdirectories within it")
path_0_rotated = outputImgDir / "0_rotated"
path_0_rotated.mkdir(parents=True)
path_90_rotated = outputImgDir / "90_rotated"
path_90_rotated.mkdir()
path_180_rotated = outputImgDir / "180_rotated"
path_180_rotated.mkdir()
path_270_rotated = outputImgDir / "270_rotated"
path_270_rotated.mkdir()

print("creating rotated copies of img and placing them in corresponding subdirectory")
for imgPath in inputImgDir.glob("*.jpg"):
    img_name_len = len(imgPath.name)
    img_name = simplifyName(imgPath.name)
    img = cv2.imread(str(imgPath))
    rotated_0 = img
    rotated_90 = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    rotated_180 = cv2.rotate(img, cv2.ROTATE_180)
    rotated_270 = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    cv2.imwrite(str(path_0_rotated / (img_name + "rotated_0.png")), rotated_0)
    cv2.imwrite(str(path_90_rotated / (img_name + "rotated_90.png")), rotated_90)
    cv2.imwrite(str(path_180_rotated / (img_name + "rotated_180.png")), rotated_180)
    cv2.imwrite(str(path_270_rotated / (img_name + "rotated_270.png")), rotated_270)