import cv2
import numpy as np


img = cv2.imread("assetsFnp/blurTest-1.jpeg", cv2.IMREAD_GRAYSCALE)
img = img.astype(np.float32)


blurryMatriz = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
], dtype=np.float32)

height, width = img.shape
mask_height, mask_width = blurryMatriz.shape


output = np.zeros_like(img, dtype=np.float32)


for i in range(height):
    for j in range(width):
        soma = 0.0
        for k in range(mask_height):
            for l in range(mask_width):
                x = i + k - mask_height // 2
                y = j + l - mask_width // 2
                if 0 <= x < height and 0 <= y < width:
                    soma += img[x, y] * blurryMatriz[k, l]
        output[i, j] = soma


output = np.clip(output, 0, 255)
output = output.astype(np.uint8)

cv2.imwrite("assets/testBorda.jpg", output)
print("Imagem de borda salva com sucesso!")
