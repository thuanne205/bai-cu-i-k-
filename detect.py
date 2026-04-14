from ultralytics import YOLO
import cv2
import os
from prices import prices


def find_model_weights():
    if os.path.exists('best.pt'):
        return 'best.pt'
    if os.path.exists('runs/detect/train2/weights/best.pt'):
        return 'runs/detect/train2/weights/best.pt'
    if os.path.exists('runs/detect/train/weights/best.pt'):
        return 'runs/detect/train/weights/best.pt'
    for root, _, files in os.walk('runs/detect'):
        for f in files:
            if f.endswith('.pt'):
                return os.path.join(root, f)
    return None

model_path = find_model_weights()
if model_path is None:
    print('Không tìm thấy weights custom. Sử dụng yolov8n.pt mặc định.')
    model = YOLO('yolov8n.pt')
else:
    print(f'Tải model từ: {model_path}')
    model = YOLO(model_path)

print('Model class names:', model.names)
print('Product prices keys:', list(prices.keys()))


def detect_products(image_path):
    results = model(image_path, conf=0.1, iou=0.6)
    detections = results[0].boxes.data
    product_counts = {}
    total_price = 0
    unpriced = {}
    for det in detections:
        class_id = int(det[5])
        class_name = model.names[class_id]
        if class_name in prices:
            product_counts[class_name] = product_counts.get(class_name, 0) + 1
            total_price += prices[class_name]
        else:
            unpriced[class_name] = unpriced.get(class_name, 0) + 1
    return product_counts, total_price, unpriced


def single_capture_detection():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError('Không thể mở camera.')



    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Hiển thị live feed
        cv2.putText(frame, 'Press SPACE to capture & detect | Q to quit', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow('Smart Retail Detection', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord(' '):  # SPACE key
            # Detect trên frame đã chụp (tăng độ nhạy với conf=0.1)
            results = model(frame, conf=0.1, iou=0.6)
            annotated_frame = results[0].plot()
            detections = results[0].boxes.data
            product_counts = {}
            total_price = 0
            unpriced = {}
            for det in detections:
                class_id = int(det[5])
                class_name = model.names[class_id]
                if class_name in prices:
                    product_counts[class_name] = product_counts.get(class_name, 0) + 1
                    total_price += prices[class_name]
                else:
                    unpriced[class_name] = unpriced.get(class_name, 0) + 1

            text = f'Products: {product_counts} | Total: {total_price} VND'
            cv2.putText(annotated_frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            if unpriced:
                cv2.putText(annotated_frame, f'Unpriced: {unpriced}', (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)

            # Hiển thị kết quả tĩnh
            cv2.imshow('Smart Retail Detection', annotated_frame)
            print(f'Detected: {product_counts}, Total Price: {total_price} VND')
            if unpriced:
                print(f'Unpriced items: {unpriced}')

            # Chờ nhấn phím tiếp theo
            while True:
                key2 = cv2.waitKey(0) & 0xFF
                if key2 == ord('q'):
                    cap.release()
                    cv2.destroyAllWindows()
                    return
                elif key2 == ord(' '):
                    break  # Quay lại capture mới

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    single_capture_detection()
