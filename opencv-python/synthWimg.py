import numpy as np
import cv2
import pyaudio 
import matplotlib.pyplot as plt


def normalize_wave(wave):
    wave = wave - np.mean(wave)           # centraliza em torno de 0
    wave = wave / np.max(np.abs(wave))    # normaliza entre -1 e 1
    return wave

def img_to_wave(img):
    wave = np.add.reduce(img, axis=0)     # soma verticalmente (colunas)
    return normalize_wave(wave)

img = cv2.imread("assetsFnp/blurTest-1.jpeg", cv2.IMREAD_GRAYSCALE)

img = np.array(img, dtype=np.float64)

blur = cv2.GaussianBlur(img,(9,9),8)
edge = cv2.Sobel(img, cv2.CV_64F, 1, 1, ksize=3)

cv2.imwrite("assets/blurredWave.jpg",blur)


waveBlur = img_to_wave(blur)
waveImg = img_to_wave(img)   
waveEdge = img_to_wave(edge)    


waveFinal = waveImg + waveEdge

samples  = np.tile(waveFinal, 2)

samplesIMG  = np.tile(waveImg, 2)
samplesBlur = np.tile(waveBlur, 2)
samplesEdge  = np.tile(waveEdge, 2)




plt.figure(figsize=(10, 4))
plt.plot(waveFinal, color='black')
# plt.plot(samplesIMG, color='blue')
# plt.plot(samplesBlur, color='purple')
# plt.plot(samplesEdge, color='red')
plt.title("Perfil de intensidade (waveImg)")
plt.xlabel("Posição da coluna (x)")
plt.ylabel("Soma dos pixels (intensidade)")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()



samples = samples.astype(np.float32)


p = pyaudio.PyAudio()
stream = p.open(format=pyaudio.paFloat32, channels=1, rate=100000, output=True)


stream.write(samples.tobytes())

stream.stop_stream()
stream.close()
p.terminate()