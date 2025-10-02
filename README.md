# Sentinel-2 Time Series Tensor API

API này được xây dựng bằng FastAPI để tải dữ liệu ảnh vệ tinh Sentinel-2 dưới dạng một tensor time series (chuỗi thời gian). Dữ liệu trả về có định dạng file `.npy` (NumPy array) với shape `(T, C, H, W)`, trong đó:
- `T`: Số lượng khung hình (frames) theo thời gian.
- `C`: Số lượng kênh quang phổ (bands).
- `H`: Chiều cao của ảnh (height).
- `W`: Chiều rộng của ảnh (width).

API được tối ưu để tải nhiều khung hình song song, giúp giảm đáng kể thời gian chờ.

## Tính năng chính

- **Tải dữ liệu theo chuỗi thời gian**: Lấy dữ liệu từ nhiều mốc thời gian khác nhau và đóng gói thành một tensor duy nhất.
- **Tùy chỉnh linh hoạt**: Cho phép người dùng tùy chọn khu vực (BBox), khoảng thời gian, các kênh quang phổ (bands) và độ phân giải.
- **Xử lý song song**: Tăng tốc độ tải dữ liệu bằng cách gửi nhiều yêu cầu đến Sentinel Hub cùng lúc.
- **Tự động điều chỉnh**:
    - Tự động điều chỉnh độ phân giải nếu khu vực (BBox) quá lớn để không vượt quá giới hạn 2500x2500 pixel của API Sentinel Hub.
    - Tự động lấy mẫu (subsample) các khoảng thời gian để đảm bảo số lượng khung hình không vượt quá giới hạn (`~90 frames`), giúp phân bố đều trong khoảng thời gian đã chọn.
- **Giao diện Demo**: Cung cấp một trang giao diện HTML đơn giản để dễ dàng thử nghiệm các tham số.
- **Tài liệu API tự động**: Tích hợp sẵn Swagger UI (`/docs`) và ReDoc (`/redoc`) để khám phá và kiểm thử API.

## Cài đặt

1.  **Clone repository (Tải mã nguồn về)**
    ```bash
    # Nếu bạn dùng git
    git clone <your-repo-url>
    cd <your-repo-name>
    ```

2.  **Tạo và kích hoạt môi trường ảo (khuyến khích)**
    ```bash
    python3.12 -m venv venv
    source venv/bin/activate
    # Trên Windows: venv\Scripts\activate
    ```

3.  **Cài đặt các thư viện cần thiết**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Cấu hình Sentinel Hub Credentials**
    Mở file `test.py` và thay thế các giá trị `sh_client_id` và `sh_client_secret` của bạn:
    ```python
    # Dòng 18-19 trong file test.py
    config.sh_client_id = "YOUR_SENTINEL_HUB_CLIENT_ID"
    config.sh_client_secret = "YOUR_SENTINEL_HUB_CLIENT_SECRET"
    ```

## Cách chạy ứng dụng

Sử dụng `uvicorn` để khởi động server. Chạy lệnh sau từ thư mục gốc của dự án:

```bash
python3.12 -m uvicorn test:app --reload --host 0.0.0.0 --port 8000
```
- `--reload`: Tự động khởi động lại server khi có thay đổi trong mã nguồn.
- `--host 0.0.0.0`: Cho phép truy cập API từ các thiết bị khác trong cùng mạng.
- `--port 8000`: Chạy ứng dụng trên cổng 8000.

Sau khi chạy lệnh trên, bạn có thể:
-   Truy cập giao diện demo tại: `http://localhost:8000`
-   Xem tài liệu API (Swagger UI) tại: `http://localhost:8000/docs`
-   Xem tài liệu API (ReDoc) tại: `http://localhost:8000/redoc`

## API Endpoint

### `GET /image`

Endpoint chính để tải tensor dữ liệu.

**Tham số truy vấn (Query Parameters):**

| Tham số | Kiểu dữ liệu | Mô tả | Giá trị mặc định |
| :--- | :--- | :--- | :--- |
| `lon1` | float | Kinh độ của góc trái-dưới (longitude) | `108.43` |
| `lat1` | float | Vĩ độ của góc trái-dưới (latitude) | `11.94` |
| `lon2` | float | Kinh độ của góc phải-trên (longitude) | `108.44` |
| `lat2` | float | Vĩ độ của góc phải-trên (latitude) | `11.95` |
| `start_date` | str | Ngày bắt đầu, định dạng `YYYY-MM-DD` | `2025-09-01` |
| `end_date` | str | Ngày kết thúc, định dạng `YYYY-MM-DD` | `2025-09-03` |
| `bands` | str | Danh sách các band, cách nhau bởi dấu phẩy | `"B01,B02,...,B12"` |
| `resolution`| float | Độ phân giải của ảnh (mét/pixel) | `10` |

**Ví dụ sử dụng:**

Mở trình duyệt hoặc dùng `curl` để gọi API:
```bash
curl -o tensor.npy "http://localhost:8000/image?lon1=108.43&lat1=11.94&lon2=108.44&lat2=11.95&start_date=2025-09-01&end_date=2025-09-10&resolution=20"
```
Lệnh trên sẽ tải về một file có tên `tensor.npy` chứa dữ liệu ảnh cho khu vực và thời gian đã chỉ định với độ phân giải 20m/pixel.