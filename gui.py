import sys
import cv2
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QLabel, QPushButton, QFileDialog,
    QVBoxLayout, QWidget, QHBoxLayout, QSpinBox, QFrame, QGridLayout
)
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt
from segmentation import kmeans_segmentation


def cv2_to_pixmap(img):
    """Chuyển ảnh OpenCV -> QPixmap và scale cho vừa khung"""
    rgb_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb_image.shape
    bytes_per_line = ch * w
    qimg = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
    return QPixmap.fromImage(qimg).scaled(300, 300, Qt.KeepAspectRatio, Qt.SmoothTransformation)


class KMeansApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Ứng dụng tách nền & đối tượng - KMeans")
        self.setGeometry(200, 100, 1300, 850)

        # ====== Nút và input ======
        self.btn_open = QPushButton("📂 Chọn ảnh")
        self.btn_run = QPushButton("▶ Chạy KMeans")
        self.btn_save_mask = QPushButton("💾 Lưu Mask")
        self.btn_save_object = QPushButton("💾 Lưu Đối tượng")
        self.btn_save_outline = QPushButton("💾 Lưu Ảnh có viền")
        self.btn_save_segmented = QPushButton("💾 Lưu Ảnh phân cụm")

        self.spin_k = QSpinBox()
        self.spin_k.setRange(2, 10)
        self.spin_k.setValue(2)

        # ====== Event ======
        self.btn_open.clicked.connect(self.open_image)
        self.btn_run.clicked.connect(self.run_kmeans)
        self.btn_save_mask.clicked.connect(self.save_mask)
        self.btn_save_object.clicked.connect(self.save_object)
        self.btn_save_outline.clicked.connect(self.save_outline)
        self.btn_save_segmented.clicked.connect(self.save_segmented)

        # ====== Tạo card hiển thị ảnh ======
        self.card_original, self.lbl_original = self.create_image_card("Ảnh gốc")
        self.card_segmented, self.lbl_segmented = self.create_image_card("Ảnh phân cụm")
        self.card_mask, self.lbl_mask = self.create_image_card("Mask")
        self.card_object, self.lbl_object = self.create_image_card("Đối tượng")
        self.card_outline, self.lbl_outline = self.create_image_card("Đối tượng + viền")

        # ====== Layout ======
        self.setup_ui()

        # ====== Style sheet ======
        self.setStyleSheet("""
            QWidget {
                background-color: #f5f6fa;
                font-family: Arial;
                font-size: 14px;
            }
            QPushButton {
                background-color: #4CAF50;
                color: white;
                border: none;
                padding: 10px 15px;
                border-radius: 8px;
                font-size: 14px;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
            QPushButton:pressed {
                background-color: #3e8e41;
            }
            QSpinBox {
                border: 1px solid #ccc;
                border-radius: 6px;
                padding: 5px;
                font-size: 14px;
                min-width: 60px;
            }
        """)

        # ====== Biến lưu ảnh ======
        self.image = None
        self.segmented = None
        self.mask = None
        self.object = None
        self.outlined = None

    def create_image_card(self, title):
        """Tạo card ảnh + caption"""
        img_label = QLabel()
        img_label.setFixedSize(300, 300)
        img_label.setStyleSheet("""
            QLabel {
                background: #fafafa;
                border: 1px solid #ddd;
                border-radius: 10px;
            }
        """)
        img_label.setAlignment(Qt.AlignCenter)

        caption = QLabel(title)
        caption.setAlignment(Qt.AlignCenter)
        caption.setStyleSheet("font-size: 13px; color: #333; margin-top: 5px;")

        layout = QVBoxLayout()
        layout.addWidget(img_label)
        layout.addWidget(caption)

        frame = QFrame()
        frame.setLayout(layout)
        frame.setStyleSheet("""
            QFrame {
                border: none;
                border-radius: 10px;
                background: #fff;
            }
            QFrame:hover {
                background: #f0f8ff;
                border: 1px solid #4CAF50;
            }
        """)

        return frame, img_label

    def setup_ui(self):
        # Sidebar (control)
        sidebar = QVBoxLayout()
        sidebar.addWidget(self.btn_open)
        sidebar.addWidget(self.spin_k)
        sidebar.addWidget(self.btn_run)
        sidebar.addSpacing(20)
        sidebar.addWidget(self.btn_save_segmented)
        sidebar.addWidget(self.btn_save_mask)
        sidebar.addWidget(self.btn_save_object)
        sidebar.addWidget(self.btn_save_outline)
        sidebar.addStretch()

        sidebar_frame = QFrame()
        sidebar_frame.setLayout(sidebar)
        sidebar_frame.setFixedWidth(220)
        sidebar_frame.setStyleSheet("QFrame { background: #fff; border: 1px solid #ddd; border-radius: 8px; padding: 10px; }")

        # Main panel (images)
        img_layout = QGridLayout()
        img_layout.addWidget(self.card_original, 0, 0)
        img_layout.addWidget(self.card_segmented, 0, 1)
        img_layout.addWidget(self.card_mask, 0, 2)
        img_layout.addWidget(self.card_object, 1, 0)
        img_layout.addWidget(self.card_outline, 1, 1)

        main_frame = QFrame()
        main_frame.setLayout(img_layout)
        main_frame.setStyleSheet("QFrame { background: #fff; border: 1px solid #ddd; border-radius: 8px; padding: 15px; }")

        # Layout chính
        layout = QHBoxLayout()
        layout.addWidget(sidebar_frame)
        layout.addWidget(main_frame, stretch=1)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

    # ====== Các hàm xử lý ảnh ======
    def open_image(self):
        file, _ = QFileDialog.getOpenFileName(self, "Chọn ảnh", "", "Image Files (*.png *.jpg *.jpeg)")
        if file:
            self.image = cv2.imread(file)
            self.lbl_original.setPixmap(cv2_to_pixmap(self.image))

    def run_kmeans(self):
        if self.image is not None:
            k = self.spin_k.value()
            segmented, mask, obj, outlined = kmeans_segmentation(self.image, k=k)

            self.segmented = segmented
            self.mask = mask
            self.object = obj
            self.outlined = outlined

            self.lbl_segmented.setPixmap(cv2_to_pixmap(segmented))
            self.lbl_mask.setPixmap(cv2_to_pixmap(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)))
            self.lbl_object.setPixmap(cv2_to_pixmap(obj))
            self.lbl_outline.setPixmap(cv2_to_pixmap(outlined))

    def save_segmented(self):
        if self.segmented is not None:
            file, _ = QFileDialog.getSaveFileName(self, "Lưu ảnh phân cụm", "", "PNG Files (*.png);;JPEG Files (*.jpg)")
            if file:
                cv2.imwrite(file, self.segmented)

    def save_mask(self):
        if self.mask is not None:
            file, _ = QFileDialog.getSaveFileName(self, "Lưu mask", "", "PNG Files (*.png);;JPEG Files (*.jpg)")
            if file:
                cv2.imwrite(file, self.mask)

    def save_object(self):
        if self.object is not None:
            file, _ = QFileDialog.getSaveFileName(self, "Lưu đối tượng", "", "PNG Files (*.png);;JPEG Files (*.jpg)")
            if file:
                cv2.imwrite(file, self.object)

    def save_outline(self):
        if self.outlined is not None:
            file, _ = QFileDialog.getSaveFileName(self, "Lưu ảnh có viền", "", "PNG Files (*.png);;JPEG Files (*.jpg)")
            if file:
                cv2.imwrite(file, self.outlined)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = KMeansApp()
    window.show()
    sys.exit(app.exec_())
