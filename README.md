# EXP-12 -PROJECT: Face Detection with Haar Cascades
## NAME: ALAGESHWARI V
## REG NO: 212224240010

## AIM:

To perform ROI (Region of Interest) segmentation in an image using the Bitwise AND operation in OpenCV.

## PROCEDURE:

1. Import the required libraries such as OpenCV, NumPy and Matplotlib.

2. Read the input image using cv2.imread().

3. Convert the image from BGR to RGB format.

4. Create a mask to select the required region of interest (ROI).

5. Apply the Bitwise AND operation using cv2.bitwise_and().

6. Extract the selected region from the original image.

7. Display the segmented image using Matplotlib.

## CODE

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

image = cv2.imread('photo.png')
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('on')
plt.show()

roi = image[100:420, 200:550]

mask = np.zeros_like(image)

mask[100:420, 200:550] = roi

segmented_roi = cv2.bitwise_and(image, mask)

segmented_roi_rgb = cv2.cvtColor(segmented_roi, cv2.COLOR_BGR2RGB)

plt.imshow(segmented_roi_rgb)
plt.title("Segmented ROI")
plt.axis('off')
plt.show()
import cv2
import numpy as np
import matplotlib.pyplot as plt

image = cv2.imread('img.webp')
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('off')

gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0)

edges = cv2.Canny(blurred_image, 50, 150)

plt.imshow(edges, cmap='gray')
plt.title("Canny Edge Detection")
plt.axis('off')

contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

result_image = image.copy()

for contour in contours:
    if cv2.contourArea(contour) > 50:
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(result_image, (x, y), (x + w, y + h), (0, 255, 0), 2)

plt.imshow(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
plt.title("Handwriting Detection")
plt.axis('off')
import cv2
import numpy as np
import matplotlib.pyplot as plt

net = cv2.dnn.readNetFromCaffe(
    'deploy.prototxt',
    'mobilenet_iter_73000.caffemodel'
)

class_labels = {
    0: 'background', 1: 'aeroplane', 2: 'bicycle', 3: 'bird',
    4: 'boat', 5: 'bottle', 6: 'bus', 7: 'car', 8: 'cat',
    9: 'chair', 10: 'cow', 11: 'diningtable', 12: 'dog',
    13: 'horse', 14: 'motorbike', 15: 'person',
    16: 'pottedplant', 17: 'sheep', 18: 'sofa',
    19: 'train', 20: 'tvmonitor'
}

image = cv2.imread('dog.jpeg')

(h, w) = image.shape[:2]

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

blob = cv2.dnn.blobFromImage(image, 0.007843, (300, 300), 127.5)

net.setInput(blob)
detections = net.forward()

for i in range(detections.shape[2]):
    confidence = detections[0, 0, i, 2]

    if confidence > 0.5:
        index = int(detections[0, 0, i, 1])
        label = class_labels[index]

        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])

        (startX, startY, endX, endY) = box.astype("int")

        cv2.rectangle(image_rgb, (startX, startY), (endX, endY), (0, 255, 0), 2)

        cv2.putText(
            image_rgb, label, (startX, startY - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2
        )

plt.imshow(image_rgb)
plt.title("Object Detection with MobileNet-SSD")
plt.axis("off")
plt.show()
```

## OUTPUT:

<img width="472" height="541" alt="image" src="https://github.com/user-attachments/assets/21d33711-1c60-4c3b-89f7-8858e84e7518" />

<img width="365" height="507" alt="image" src="https://github.com/user-attachments/assets/e2f1bd4d-7f70-4caf-a87c-b0ec8398b5f8" />

<img width="705" height="527" alt="image" src="https://github.com/user-attachments/assets/9c3adcb8-d183-497b-a758-c22a80e27345" />

<img width="701" height="532" alt="image" src="https://github.com/user-attachments/assets/470712f7-f82e-4f2b-8ac8-05c29c19d48a" />

<img width="686" height="547" alt="image" src="https://github.com/user-attachments/assets/b35d7ccd-13d1-470a-ad59-07180f32bc33" />

<img width="618" height="380" alt="image" src="https://github.com/user-attachments/assets/68ccd485-954b-4d68-b10f-7085e25ae8c8" />



## RESULT:

Thus, ROI segmentation was successfully performed on the input image using the Bitwise AND operation in OpenCV.
