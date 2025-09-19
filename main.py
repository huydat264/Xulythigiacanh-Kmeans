import cv2
from segmentation import kmeans_segmentation

if __name__ == "__main__":
    img = cv2.imread(r"C:\Users\Dat\Pictures\anh.jpeg")
    segmented, mask, obj, outlined = kmeans_segmentation(img, k=2)

    cv2.imshow("Anh goc", img)
    cv2.imshow("Mask", mask)
    cv2.imshow("Doi tuong", obj)
    cv2.imshow("Doi tuong voi vien", outlined)

    cv2.waitKey(0)
    cv2.destroyAllWindows()
