# Smart Retail System

Hệ thống hỗ trợ bán hàng tự động sử dụng YOLOv8 để nhận diện sản phẩm trên kệ hàng.

## Cấu trúc Dataset

- **Classes**: Don-simon, coca-cola, prices, water
- **Train/Val/Test**: Chia theo thư mục tương ứng
- **Format**: YOLO annotation (.txt files)

## Files

- `train.py`: Script để train model YOLOv8
- `detect.py`: Script để detect sản phẩm từ ảnh hoặc real-time webcam
- `prices.py`: Dictionary chứa giá sản phẩm
- `dataset/data.yaml`: Cấu hình dataset

## Cách sử dụng

1. Train model (đã xong):
   ```
   python train.py
   ```

2. Detect từ ảnh:
   Sửa `image_path` trong `detect.py` và chạy:
   ```
   python detect.py
   ```

3. Real-time detection:
   Chạy `python detect.py` và chọn real_time_detection()

## Giá sản phẩm

- Don-simon: 15,000 VND
- Coca-cola: 10,000 VND
- Water: 5,000 VND
- Prices: 0 VND (nhãn giá)

## Kết quả Training

- mAP50-95: 0.995
- Model saved at: `runs/detect/train2/weights/best.pt`