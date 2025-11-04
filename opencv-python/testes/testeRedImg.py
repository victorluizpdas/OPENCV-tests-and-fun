import cv2

img = cv2.imread("assets/test-1.jpeg", cv2.IMREAD_COLOR)


gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

for i in range(len(gray)):
    for j in range(len(gray[0])):

        #gray[i][j] = (gray[i][j]/100)*20
        img[i][j][2] = img[i][j][2] *1.5
        img[i][j][0] = 0#img[i][j][0]*0.2
        img[i][j][1] = 0#img[i][j][1]*0.2


cv2.imwrite("assets/testRed.jpg", img)