import numpy as np
import cv2
from scipy import signal


#chama a imagem
img = cv2.imread("assets/test-1.jpeg", cv2.IMREAD_GRAYSCALE)



#inicia a matriz gaussiana para fazer o borrão
#soma dos elementos == 1, tem mais peso no centro
#signal.windows.gaussian(X, Y) 
#X == tamanho
#Y == quão pesado o centro vai ser
kernel = np.outer(signal.windows.gaussian(40, 2),
                  signal.windows.gaussian(40, 2))
kernel = kernel / kernel.sum()


#faz a convolução com a imagem por meio de fourier transform
blurred = signal.fftconvolve(img, kernel, mode='same')

#regra de 3 para os valores normalizarem e serem computados pelo cv2
blurred = np.clip(blurred, 0, 255).astype(np.uint8)

#guarda a imagem
cv2.imwrite("assetsFnp/blurTest-1.jpeg", blurred)