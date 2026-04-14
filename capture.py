import cv2
import os

class_names = ['water', 'chocopie', 'custas', 'book']
splits = ['train', 'valid', 'test']


def choose_option(prompt, options):
    while True:
        print(prompt)
        for idx, option in enumerate(options):
            print(f'{idx}: {option}')
        choice = input('Nhập số lựa chọn: ').strip()
        if choice.isdigit():
            index = int(choice)
            if 0 <= index < len(options):
                return index
        print('Lựa chọn không hợp lệ. Vui lòng thử lại.\n')


def ensure_directory(path):
    os.makedirs(path, exist_ok=True)


def normalize_bbox(x1, y1, x2, y2, width, height):
    x_center = ((x1 + x2) / 2) / width
    y_center = ((y1 + y2) / 2) / height
    bbox_w = (x2 - x1) / width
    bbox_h = (y2 - y1) / height
    return x_center, y_center, bbox_w, bbox_h


def main():
    print('Danh sách class:')
    class_id = choose_option('Chọn class sản phẩm:', class_names)
    class_name = class_names[class_id]

    print('\nDanh sách split:')
    split_id = choose_option('Chọn split dữ liệu:', splits)
    split = splits[split_id]

    save_images_dir = os.path.join('dataset', split, 'images')
    save_labels_dir = os.path.join('dataset', split, 'labels')
    ensure_directory(save_images_dir)
    ensure_directory(save_labels_dir)

    existing_images = [f for f in os.listdir(save_images_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    count = len(existing_images)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError('Không thể mở camera.')

    window_name = 'Capture'
    cv2.namedWindow(window_name)

    selection = None
    selecting = False
    start_point = None
    end_point = None

    def mouse_callback(event, x, y, flags, param):
        nonlocal selection, selecting, start_point, end_point
        if event == cv2.EVENT_LBUTTONDOWN:
            selecting = True
            start_point = (x, y)
            end_point = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and selecting:
            end_point = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            selecting = False
            end_point = (x, y)
            if start_point and end_point:
                x1, y1 = start_point
                x2, y2 = end_point
                selection = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))

    cv2.setMouseCallback(window_name, mouse_callback)

    print('\nHướng dẫn:')
    print('- Dùng chuột kéo chọn vùng sản phẩm.')
    print('- Nhấn SPACE để lưu ảnh và annotation.')
    print('- Nhấn c để xóa vùng chọn.')
    print('- Nhấn ESC hoặc q để thoát.')

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        display_frame = frame.copy()
        if selection is not None:
            x1, y1, x2, y2 = selection
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        if selecting and start_point and end_point:
            x1, y1 = start_point
            x2, y2 = end_point
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), (255, 0, 0), 1)

        cv2.putText(display_frame, f'Class: {class_name} ({class_id}) Split: {split}', (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(display_frame, 'SPACE: save | c: clear | ESC/q: exit', (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        cv2.imshow(window_name, display_frame)
        key = cv2.waitKey(1) & 0xFF

        if key == 27 or key == ord('q'):
            break
        elif key == ord('c'):
            selection = None
            start_point = None
            end_point = None
            print('Đã xóa vùng chọn.')
        elif key == 32:
            if selection is None:
                print('Chưa chọn bounding box. Kéo chọn vùng sản phẩm rồi nhấn SPACE.')
                continue

            x1, y1, x2, y2 = selection
            h, w = frame.shape[:2]
            if x2 <= x1 or y2 <= y1:
                print('Vùng chọn không hợp lệ. Vui lòng chọn lại.')
                continue

            img_filename = f'{class_name}_{count}.jpg'
            label_filename = f'{class_name}_{count}.txt'
            img_path = os.path.join(save_images_dir, img_filename)
            label_path = os.path.join(save_labels_dir, label_filename)

            x_center, y_center, norm_w, norm_h = normalize_bbox(x1, y1, x2, y2, w, h)

            cv2.imwrite(img_path, frame)
            with open(label_path, 'w', encoding='utf-8') as f:
                f.write(f'{class_id} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}\n')

            print(f'Lưu ảnh: {img_path}')
            print(f'Lưu nhãn: {label_path}')
            count += 1

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
