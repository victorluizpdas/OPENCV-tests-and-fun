import cv2
import numpy as np

img = cv2.imread("assets/test-1.jpeg", cv2.IMREAD_COLOR).astype(np.float64)


noise = np.random.normal(0,40,img.shape)



#TÃOOOOOOOOOOOOOOOOO SEM GRAÇA
output = img + noise

output = np.clip(output, 0, 255)
output = output.astype(np.uint8)


cv2.imwrite("assets/noiseIMG.jpg", output)
