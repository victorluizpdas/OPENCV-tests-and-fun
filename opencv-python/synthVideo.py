import numpy as np
import cv2
import pyaudio
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

def normalize_wave(wave):
    wave = wave - np.mean(wave)
    wave = wave / np.max(np.abs(wave))
    return wave

def img_to_wave(img):
    wave = np.add.reduce(img, axis=0)
    return normalize_wave(wave)


p = pyaudio.PyAudio()
RATE = 44100
stream = p.open(format=pyaudio.paFloat32, channels=1, rate=RATE, output=True)


cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Erro ao abrir o vídeo.")
    exit()


plt.ion()
fig, ax = plt.subplots(figsize=(10, 4))
plt.subplots_adjust(left=0.25, right=0.95)

line, = ax.plot([], [], color='red')
ax.set_title("Perfil de intensidade (waveFinal)")
ax.set_xlabel("Posição da coluna (x)")
ax.set_ylabel("Soma dos pixels (intensidade)")
ax.grid(True, linestyle="--", alpha=0.5)


slider_height = 0.5
slider_width = 0.03
ax_img = fig.add_axes([0.05, 0.25, slider_width, slider_height],)
ax_blur = fig.add_axes([0.10, 0.25, slider_width, slider_height])
ax_edge = fig.add_axes([0.15, 0.25, slider_width, slider_height])

slider_img = Slider(ax_img, "IMG", -10, 10, valinit=1 ,orientation="vertical")
slider_blur = Slider(ax_blur, "Blurred", -10, 10, valinit=1,orientation="vertical")
slider_edge = Slider(ax_edge, "Edges", -5, 5, valinit=1,orientation="vertical")


while True:
    ret, frame = cap.read()
    if not ret:
        break

    img = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float64)
    blur = cv2.GaussianBlur(img, (9, 9), 8)
    edge = cv2.Sobel(img, cv2.CV_64F, 1, 1, ksize=3)
    

    waveImg = img_to_wave(img)
    waveBlur = img_to_wave(blur)
    waveEdge = img_to_wave(edge)


    waveFinal = normalize_wave(
        waveImg * slider_img.val +
        waveBlur * slider_blur.val +
        waveEdge * slider_edge.val
    ) * -1

    samples = np.tile(waveFinal, 1).astype(np.float32)
    stream.write(samples.tobytes())


    line.set_data(np.arange(len(samples)), samples)
    ax.relim()
    ax.autoscale_view()
    plt.pause(0.01)


cap.release()
stream.stop_stream()
stream.close()
p.terminate()
cv2.destroyAllWindows()
