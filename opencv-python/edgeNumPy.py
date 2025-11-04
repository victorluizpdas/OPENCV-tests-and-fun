import numpy as np
import cv2
from scipy import signal


#chama a imagem
img = cv2.imread("assetsFnp/blurTest-1.jpeg", cv2.IMREAD_GRAYSCALE)

#matrizes para identificar borda
#horizontal
sobelX = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
], dtype=np.float64)
#vertical
sobelY = np.array([
    [-1, -2, -1],
    [0, 0, 0],
    [1, 2, 1]
], dtype=np.float64)


#faz a convolução com a imagem por meio de fourier transform
edgeX = signal.fftconvolve(img, sobelX, mode='same')

#faz a convolução com a imagem por meio de fourier transform
edgeY = signal.fftconvolve(img, sobelY, mode='same')


#regra de 3 para os valores normalizarem e serem computados pelo cv2
edgeX = np.clip(edgeX, 0, 255).astype(np.uint8)

#regra de 3 para os valores normalizarem e serem computados pelo cv2
edgeY = np.clip(edgeY, 0, 255).astype(np.uint8)

#soma as bordas horizontais e verticais
# essa soma é oq mais demora pra fazer :\
edge = edgeY + edgeX

#regra de 3 para os valores normalizarem e serem computados pelo cv2
edge = np.clip(edge, 0, 255).astype(np.uint8)

#guarda a imagem
cv2.imwrite("assetsFnp/edgePesca.jpg", edgeX)