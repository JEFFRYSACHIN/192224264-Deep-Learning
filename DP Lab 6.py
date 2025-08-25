import cv2
import matplotlib.pyplot as plt

img = cv2.imread(cv2.samples.findFile("C:/Users/Jeffry/Downloads/Sudoku5.jpg"), 0)   # sample image from OpenCV

_, th1 = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

_, th2 = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

blur = cv2.GaussianBlur(img, (5,5), 0)
_, th3 = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

titles = ['Original Image', 'Global Thresholding (127)', 
          "Otsu's Thresholding", "Gaussian + Otsu's Thresholding"]
images = [img, th1, th2, th3]

plt.figure(figsize=(10,8))
for i in range(4):
    plt.subplot(2,2,i+1)
    plt.imshow(images[i], 'gray')
    plt.title(titles[i])
    plt.axis('off')

plt.show()
