from typeguard import check_type
from enum import Enum
import math
from cv2.typing import MatLike
import cv2
from pathlib import Path
from PIL.FontFile import WIDTH
from fontTools.ttLib import newTable
from numpy.f2py.auxfuncs import throw_error
from dataclasses import dataclass, astuple



class RotationAngles(Enum):
    DEG_0 = 0
    DEG_90 = 90
    DEG_180 = 180
    DEG_270 = 270

class Colours(Enum):
    RED = (0, 0, 255)
    GREEN = (0, 255, 0)
    BLUE = (255, 0, 0)
    CYAN = (255, 255, 0)
    MAGENTA = (255, 0, 255)
    YELLOW = (0, 255, 255)
    ORANGE = (0, 165, 255)
    PURPLE = (128, 0, 128)
    BROWN = (19, 69, 139)
    PINK = (180, 105, 255)
    GRAY = (128, 128, 128)

class BoundingBox:
    def __init__(self, category: int, x1: float, y1: float, x2: float, y2: float, x3: float, y3: float, x4: float, y4: float):
        self.category = category
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2
        self.x3 = x3
        self.y3 = y3
        self.x4 = x4
        self.y4 = y4

    def getPoints(self):
        return [(self.x1, self.y1), (self.x2, self.y2), (self.x3, self.y3), (self.x4, self.y4)]

    def getCategory(self):
        return self.category


#Rotate point (x,y) clockwise by angle_deg around origin (0,0)
def RotatePointClockwise(angleInDegrees : int, originalX : float, originalY: float) -> tuple[float,float]:
    theta = -(angleInDegrees * (math.pi / 180.0))
    newX = originalX * math.cos(theta) - originalY * math.sin(theta)
    newY = originalX * math.sin(theta) + originalY * math.cos(theta)
    return newX, newY


#Convert center-origin coordinates to top-left origin pixel coordinates
def CenterToTopLeftCoords(x : float, y: float, imgWidth: int, imgHeight: int) -> tuple[float, float]:
    centerX, centerY = round(imgWidth / 2), round(imgHeight / 2)
    newX = round(imgWidth / 2) + x
    newY = round(imgHeight / 2) - y

    if newX < 0 or newY < 0 or newX > centerX * 2 or newY > centerY * 2:
        raise ValueError("calculated pixel distance from true origin is out of bounds")
    return newX, newY


# Convert top-left origin pixel coordinates to center-origin coordinates
def TopLeftToCenterCoords(x: float, y: float, imgWidth: int, imgHeight: int) -> tuple[float,float]:
    centerX, centerY = round(imgWidth / 2), round(imgHeight / 2)
    newX = x - centerX
    newY = centerY - y
    if newX > centerX or newX < -centerX or newY > centerY or newY < -centerY:
        raise ValueError("calculated pixel distance from center origin is out of bounds")
    return newX, newY

#
def getCoordsFromOBBFormattedTxtFile(line: str):
    coords = line.split()[1:]
    coords = map(lambda normalized_coord: float(1) if float(normalized_coord) > 1 else float(normalized_coord), coords)
    return coords

#turn normalised coords into pixel coords, pixel coords is relative to topleft as origin
def denormalise(boundingBox: BoundingBox, imgWidth: int, imgHeight: int) -> BoundingBox:
    points = boundingBox.getPoints()
    #check type explicitly
    for x, y in points:
        check_type(x, float)
        check_type(y, float)
    category = boundingBox.getCategory()
    x1, y1, x2, y2, x3, y3, x4, y4  = [value for tup in points for value in tup]
    return BoundingBox(category, x1 * imgWidth, y1 * imgHeight, x2 * imgWidth, y2 * imgHeight, x3 * imgWidth, y3 * imgHeight, x4 * imgWidth, y4 * imgHeight)

# turn pixel coords back into normalised coords, pixel coords is relative to topleft as origin
def normalise(boundingBox: BoundingBox, imgWidth: int, imgHeight: int) -> BoundingBox:
    points = boundingBox.getPoints()
    for x, y in points:
        check_type(x, float)
        check_type(y, float)
    category = boundingBox.getCategory()
    x1, y1, x2, y2, x3, y3, x4, y4  = [value for tup in points for value in tup]
    return BoundingBox(category, x1 / imgWidth, y1 / imgHeight, x2 / imgWidth, y2 / imgHeight, x3 / imgWidth, y3 / imgHeight, x4 / imgWidth, y4 / imgHeight)



def drawBoundingBoxes(bbox: BoundingBox, img : MatLike) -> MatLike:
    colour = None
    match bbox.getCategory():
        case 0:
            colour = Colours.RED.value
        case 1:
            colour = Colours.BLUE.value
        case 2:
            colour = Colours.CYAN.value
        case 3:
            colour = Colours.GREEN.value
        case 4:
            colour = Colours.MAGENTA.value
        case 5:
            colour = Colours.YELLOW.value
        case 6:
            colour = Colours.ORANGE.value
        case 7:
            colour = Colours.PURPLE.value
        case 8:
            colour = Colours.BROWN.value
        case 9:
            colour = Colours.PINK.value
        #colour for meter display
        case 10:
            colour = Colours.GRAY.value

    points = [(int(round(x)),int(round(y))) for x,y in bbox.getPoints()]
    cv2.line(img, points[0], points[1], colour, 3)
    cv2.line(img, points[1], points[2], colour, 3)
    cv2.line(img, points[2], points[3], colour, 3)
    cv2.line(img, points[3], points[0], colour, 3)
    return img


font = cv2.FONT_HERSHEY_SIMPLEX
bottomLeftCornerOfImg = (10, 750)
fontScale = 1
fontColor = (255, 255, 255)
thickness = 2
lineType = 2

def drawExtractedMeterReading(img: MatLike, categories: list[int], imgPath, labelPath) -> MatLike:
    # Helper function to add text to image
    def add_text_to_image(img, text: str) -> MatLike:
        return cv2.putText(img, text,
                           bottomLeftCornerOfImg,
                           font,
                           fontScale,
                           fontColor,
                           thickness,
                           lineType)

    # Split categories into double-digit and single-digit
    doubleDigitCategories = [x for x in categories if x == 10]
    singleDigitCategories = [x for x in categories if 0 <= x <= 9]

    # Case for ArchitectureV1: one double-digit (10) and some single digits
    if len(doubleDigitCategories) == 1:
        displayWindowCategory = str(doubleDigitCategories[0])
        meterReadingCategory = ''.join(map(str, singleDigitCategories))
        textCategories = meterReadingCategory + ' ' + displayWindowCategory
        return add_text_to_image(img, textCategories)

    # Case for ArchitectureV2: no double-digit (only single digits)
    elif not doubleDigitCategories:
        displayWindowCategory = str(singleDigitCategories[0])
        return add_text_to_image(img, displayWindowCategory)

    # Error handling (anything aside from our two cases at the top should not be possible)
    else:
        print("current imgPath and labelPath:", imgPath, labelPath)
        print("categories:", categories)
        print("doubleDigitCategories:", doubleDigitCategories)
        print("singleDigitCategories:", singleDigitCategories)
        raise Exception("There should only be one double-digit number and it must be 10 (for the display window category).")



#note - cls and conf is unused for now.
def drawUsingInferenceData(img : MatLike, clss: list[int], confidences: list[int], bounding_boxes_coords: list[list[list[int]]]) -> MatLike:
    colour = None
    drawn_img = None
    if len(clss) == len(confidences) == len(bounding_boxes_coords):
        for prediction_metadata in zip(clss, confidences, bounding_boxes_coords):
            current_clss = prediction_metadata[0]
            current_bounding_box = prediction_metadata[2]
            match current_clss:
                case 0:
                    colour = Colours.RED.value
                case 1:
                    colour = Colours.BLUE.value
                case 2:
                    colour = Colours.CYAN.value
                case 3:
                    colour = Colours.GREEN.value
                case 4:
                    colour = Colours.MAGENTA.value
                case 5:
                    colour = Colours.YELLOW.value
                case 6:
                    colour = Colours.ORANGE.value
                case 7:
                    colour = Colours.PURPLE.value
                case 8:
                    colour = Colours.BROWN.value
                case 9:
                    colour = Colours.PINK.value
                #colour for meter display
                case 10:
                    colour = Colours.GRAY.value

            bbox_coord = [(round(x),round(y)) for x,y in current_bounding_box]
            cv2.line(img, bbox_coord[0], bbox_coord[1], colour, 2)
            cv2.line(img, bbox_coord[1], bbox_coord[2], colour, 2)
            cv2.line(img, bbox_coord[2], bbox_coord[3], colour, 2)
            cv2.line(img, bbox_coord[3], bbox_coord[0], colour, 2)

            img = cv2.putText(img, str(int(current_clss)),
                              bbox_coord[0],
                              cv2.FONT_HERSHEY_SIMPLEX,
                              1,
                              (255, 255, 255),
                              2,
                              2)
    return img

def simplifyName(file_name: str):
    earliest_position = len(file_name)

    substrings = ["jpg", "jpeg", "png"]
    # Iterate over each candidate substring
    for substring in substrings:
        # Find the position of the substring in the main string
        position = file_name.find(substring)
        # If the substring is found and appears earlier than the current earliest
        if position != -1 and position < earliest_position:
            earliest_position = position
            file_name = file_name[0:earliest_position]
    return file_name


