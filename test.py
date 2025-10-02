from fastapi import FastAPI, Query
from fastapi.responses import Response, HTMLResponse
from sentinelhub import (
    SHConfig, SentinelHubRequest, DataCollection,
    MimeType, CRS, BBox, bbox_to_dimensions
)
import datetime
import numpy as np
from io import BytesIO
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

# ==============================
# 1. Cấu hình Sentinel Hub
# ==============================
config = SHConfig()
config.sh_client_id = "f1f5e3a0-413f-4458-b04f-32e16e4c6a25"
config.sh_client_secret = "Fgy1NoeVFKW1bXYNXiWd0nS6rowOAtVL"

# ==============================
# 2. Input/Output mặc định
# ==============================
DEFAULT_BBOX = [108.43, 11.94, 108.44, 11.95]  # Khu vực nhỏ quanh Vườn Hoa Thành Phố Đà Lạt (khoảng 1.1km x 1.1km)
DEFAULT_BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]  # 12 bands cho S2L2A (loại bỏ B10 vì không có trong L2A)
FRAMES = 90  # ~90 frames for 1 year
TIME_STEP_DAYS = 4  # 4-day interval
DEFAULT_RESOLUTION = 10  # Độ phân giải mặc định 10m/pixel
MAX_CONCURRENT_REQUESTS = 5  # Giới hạn số request song song để tránh rate limit của SentinelHub

# ==============================
# 3. Hàm tải và xử lý ảnh Sentinel-2 thành tensor (tối ưu hóa song song)
# ==============================
def fetch_single_frame(request, idx):
    """Hàm fetch một frame riêng lẻ để chạy song song"""
    try:
        data = request.get_data()[0]
        logger.info(f"Fetched frame {idx + 1} data shape: {data.shape} (H, W, C)")
        return data
    except Exception as e:
        logger.error(f"Error fetching frame {idx + 1}: {e}")
        return None  # Hoặc raise tùy nhu cầu

def get_sentinel_tensor(bbox_coords, start_date, end_date, bands, resolution=DEFAULT_RESOLUTION):
    logger.info(f"Starting data fetch for bbox: {bbox_coords}, time range: {start_date} to {end_date}, bands: {bands}, resolution: {resolution}m/pixel")
    
    bbox = BBox(bbox=bbox_coords, crs=CRS.WGS84)
    size = bbox_to_dimensions(bbox, resolution=resolution)  # Sử dụng độ phân giải để tính size
    logger.info(f"Initial bbox size calculation: {size} (H x W)")

    # Đảm bảo kích thước không vượt quá giới hạn 2500x2500 mà không làm mất thông tin (tăng resolution nếu cần)
    max_size = 2500
    if size[0] > max_size or size[1] > max_size:
        # Tính resolution mới để fit vào max_size mà giữ nguyên tỷ lệ, tránh resize mất mát
        scale = max(size[0] / max_size, size[1] / max_size)
        new_resolution = resolution * scale
        size = bbox_to_dimensions(bbox, resolution=new_resolution)  # Tính lại size với resolution mới
        logger.info(f"Bbox exceeds max size. Adjusted resolution to {new_resolution:.2f}m/pixel, new size: {size}")

    # Tính toán time intervals cho ~90 frames
    total_days = (end_date - start_date).days
    time_intervals = []
    for i in range(0, total_days, TIME_STEP_DAYS):
        start = start_date + datetime.timedelta(days=i)
        end = min(start + datetime.timedelta(days=TIME_STEP_DAYS), end_date)
        time_intervals.append((start, end))

    original_intervals_len = len(time_intervals)
    if len(time_intervals) > FRAMES:
        # Để phân bố đều hơn (thay vì chỉ lấy đầu), subsample đều
        step = len(time_intervals) // FRAMES
        time_intervals = time_intervals[::step][:FRAMES]
        logger.info(f"Subsampled time intervals evenly from {original_intervals_len} to {len(time_intervals)}")

    logger.info(f"Number of time intervals (frames) to fetch: {len(time_intervals)}")

    # Tạo list các requests trước
    requests_list = []
    for idx, (start, end) in enumerate(time_intervals):
        request = SentinelHubRequest(
            evalscript=f"""
                function setup() {{
                    return {{
                        input: {bands},
                        output: {{ bands: {len(bands)} }}
                    }};
                }}
                function evaluatePixel(sample) {{
                    return {bands}.map(b => sample[b] || 0);
                }}
            """,
            input_data=[
                SentinelHubRequest.input_data(
                    data_collection=DataCollection.SENTINEL2_L2A,
                    time_interval=(start, end)
                )
            ],
            responses=[SentinelHubRequest.output_response("default", MimeType.TIFF)],
            bbox=bbox,
            size=size,
            config=config
        )
        requests_list.append((request, idx))

    # Fetch song song với ThreadPoolExecutor để tối ưu thời gian
    time_series_data = [None] * len(requests_list)
    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT_REQUESTS) as executor:
        future_to_idx = {executor.submit(fetch_single_frame, req, idx): idx for req, idx in requests_list}
        completed = 0
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                data = future.result()
                if data is not None:
                    time_series_data[idx] = data
                    completed += 1
                    logger.info(f"Completed frame {idx + 1}/{len(requests_list)}")
                else:
                    logger.warning(f"Skipping failed frame {idx + 1}")
            except Exception as e:
                logger.error(f"Exception in frame {idx + 1}: {e}")

    # Lọc bỏ None (frames thất bại)
    time_series_data = [d for d in time_series_data if d is not None]
    actual_frames = len(time_series_data)
    logger.info(f"Successfully fetched {actual_frames}/{len(requests_list)} frames")

    if actual_frames == 0:
        raise ValueError("No data fetched successfully. Check logs for errors.")

    # Chuyển thành mảng NumPy với shape gốc (T, H, W, C)
    time_series_array = np.array(time_series_data)
    logger.info(f"Time series array shape before transpose: {time_series_array.shape} (T, H, W, C)")

    # Đảm bảo tensor có shape (T, C, H, W)
    tensor = np.transpose(time_series_array, (0, 3, 1, 2))  # Đổi trục để được (T, C, H, W)
    logger.info(f"Final tensor shape: {tensor.shape} (T, C, H, W)")

    # Chuyển tensor thành bytes để trả về
    buffer = BytesIO()
    np.save(buffer, tensor)
    buffer.seek(0)
    logger.info(f"Tensor saved to buffer, size: {buffer.getbuffer().nbytes} bytes")

    return buffer

# ==============================
# 4. API Endpoint
# ==============================
@app.get("/", response_class=HTMLResponse)
def home():
    """Trang chủ với UI demo đơn giản"""
    html_content = """
    <!DOCTYPE html>
    <html lang="vi">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Sentinel-2 Tensor API Demo</title>
        <style>
            body { font-family: Arial, sans-serif; max-width: 800px; margin: 0 auto; padding: 20px; }
            form { background: #f5f5f5; padding: 20px; border-radius: 8px; }
            label { display: block; margin: 10px 0 5px; font-weight: bold; }
            input, textarea { width: 100%; padding: 8px; margin-bottom: 10px; box-sizing: border-box; }
            button { background: #007bff; color: white; padding: 10px 20px; border: none; border-radius: 4px; cursor: pointer; }
            button:hover { background: #0056b3; }
            .info { background: #d4edda; padding: 10px; border-radius: 4px; margin: 10px 0; }
        </style>
    </head>
    <body>
        <h1>Sentinel-2 Time Series Tensor API Demo</h1>
        <p>Nhập thông số dưới đây và nhấn "Tải Tensor" để download file .npy (shape: T, C, H, W). Mặc định là Vườn Hoa Đà Lạt.</p>
        <div class="info">
            <strong>Lưu ý:</strong> Với bbox lớn, resolution có thể tự điều chỉnh để fit giới hạn API (2500x2500 pixels). 
            Time range dài sẽ subsample ~90 frames đều. Kiểm tra console log để debug.
        </div>
        <form action="/image" method="GET">
            <h3>BBox (Kinh/Vĩ độ - WGS84)</h3>
            <label for="lon1">Kinh độ trái (lon1):</label>
            <input type="number" step="0.0001" id="lon1" name="lon1" value="108.43" required>

            <label for="lat1">Vĩ độ dưới (lat1):</label>
            <input type="number" step="0.0001" id="lat1" name="lat1" value="11.94" required>

            <label for="lon2">Kinh độ phải (lon2):</label>
            <input type="number" step="0.0001" id="lon2" name="lon2" value="108.44" required>

            <label for="lat2">Vĩ độ trên (lat2):</label>
            <input type="number" step="0.0001" id="lat2" name="lat2" value="11.95" required>

            <h3>Thời gian</h3>
            <label for="start_date">Ngày bắt đầu (YYYY-MM-DD):</label>
            <input type="date" id="start_date" name="start_date" value="2025-09-01" required>

            <label for="end_date">Ngày kết thúc (YYYY-MM-DD):</label>
            <input type="date" id="end_date" name="end_date" value="2025-09-03" required>

            <h3>Bands & Độ phân giải</h3>
            <label for="bands">Bands (cách nhau bằng dấu phẩy, mặc định 12 bands):</label>
            <textarea id="bands" name="bands" rows="3" placeholder="B01,B02,B03,B04,B05,B06,B07,B08,B8A,B09,B11,B12">B01,B02,B03,B04,B05,B06,B07,B08,B8A,B09,B11,B12</textarea>

            <label for="resolution">Độ phân giải (m/pixel):</label>
            <input type="number" step="1" id="resolution" name="resolution" value="10" min="5" max="100" required>

            <button type="submit">Tải Tensor (.npy)</button>
        </form>
        <p><a href="/docs">Xem API Docs (Swagger)</a> | <a href="/redoc">Xem ReDoc</a></p>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

@app.get("/image")
def get_image(
    lon1: float = Query(108.43, description="Kinh độ trái"),
    lat1: float = Query(11.94, description="Vĩ độ dưới"),
    lon2: float = Query(108.44, description="Kinh độ phải"),
    lat2: float = Query(11.95, description="Vĩ độ trên"),
    start_date: str = Query("2025-09-01", description="Ngày bắt đầu (YYYY-MM-DD)"),
    end_date: str = Query("2025-09-03", description="Ngày kết thúc (YYYY-MM-DD)"),
    bands: str = Query(",".join(DEFAULT_BANDS), description="Các bands, mặc định 12 bands (không có B10 trong L2A)"),
    resolution: float = Query(DEFAULT_RESOLUTION, description="Độ phân giải (m/pixel), mặc định 10")
):
    """
    Endpoint trả về tensor Sentinel-2 time series với shape (T, C, H, W).
    - Mặc định: Khu vực Vườn Hoa Đà Lạt (nhỏ, ~1km²), thời gian tùy chỉnh.
    - Trả về tensor thô (raw data) với kích thước gốc, không crop/resize.
    - Tối ưu: Fetch song song các frames để giảm thời gian (không mất thông tin).
    - Tự động subsample time intervals đều nếu >90 frames.
    """
    bbox_coords = [lon1, lat1, lon2, lat2]
    start = datetime.datetime.strptime(start_date, "%Y-%m-%d").date()
    end = datetime.datetime.strptime(end_date, "%Y-%m-%d").date()
    selected_bands = list(dict.fromkeys([b.strip() for b in bands.split(",")]))
    logger.info(f"API call with selected bands: {selected_bands}")

    tensor_buffer = get_sentinel_tensor(bbox_coords, start, end, selected_bands, resolution)
    return Response(
        content=tensor_buffer.getvalue(),
        media_type="application/octet-stream",
        headers={"Content-Disposition": "attachment; filename=tensor_data.npy"}
    )