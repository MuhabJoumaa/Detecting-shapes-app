import random

import cv2
import numpy as np


def is_background_red(image):
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lower_red = np.array([0, 50, 50])
    upper_red = np.array([10, 255, 255])
    red_mask1 = cv2.inRange(hsv_image, lower_red, upper_red)
    lower_red = np.array([170, 50, 50])
    upper_red = np.array([180, 255, 255])
    red_mask2 = cv2.inRange(hsv_image, lower_red, upper_red)
    red_mask = cv2.bitwise_or(red_mask1, red_mask2)
    red_pixel_count = cv2.countNonZero(red_mask)
    total_pixel_count = image.shape[0] * image.shape[1]
    red_pixel_ratio = red_pixel_count / total_pixel_count
    return red_pixel_ratio > 0.5


def detect_and_count_objects(path):
    image = cv2.imread(path)
    if image is None:
        print("Не удалось загрузить изображение.")
        return
    if is_background_red(image):
        hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        lower_red = np.array([0, 50, 50])
        upper_red = np.array([10, 255, 255])
        red_mask1 = cv2.inRange(hsv_image, lower_red, upper_red)
        lower_red = np.array([170, 50, 50])
        upper_red = np.array([180, 255, 255])
        red_mask2 = cv2.inRange(hsv_image, lower_red, upper_red)
        red_mask = cv2.bitwise_or(red_mask1, red_mask2)
        image = cv2.bitwise_and(image, image, mask=red_mask)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, threshold = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    count = 0
    for i, contour in enumerate(contours):
        area = cv2.contourArea(contour)
        if area > 300:
            count += 1
            color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
            cv2.drawContours(image, [contour], -1, color, 2)
            x, y, _, _ = cv2.boundingRect(contour)
            cv2.putText(image, str(count), (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    print("Количество найденных объектов:", count)
    image = cv2.resize(image, (1280, 720))
    cv2.imshow("Objects", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


image_path = input("Введите путь к изображению: ")
detect_and_count_objects(image_path)
