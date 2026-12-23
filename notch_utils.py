import numpy as np
import cv2
import pydicom
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim


def load_xray_image(uploaded_file):
    """Đọc ảnh X-quang từ PNG/JPG hoặc DICOM và chuẩn hóa về float32 [0, 255]."""
    uploaded_file.seek(0)  # Đảm bảo luôn đọc từ đầu buffer khi Streamlit rerun
    filename = uploaded_file.name.lower()
    if filename.endswith(".dcm"):
        ds = pydicom.dcmread(uploaded_file)
        img = ds.pixel_array.astype(np.float32)
        # Đảo ngược thang xám nếu ảnh DICOM dùng chuẩn MONOCHROME1
        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            img = np.max(img) - img
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    else:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError("Không thể giải mã tệp ảnh. Vui lòng kiểm tra định dạng.")
        img = img.astype(np.float32)
    return img


def compute_fft_spectrum(img, use_hanning=True):
    """
    Tính 2D-FFT và trả về 3 giá trị:
    - f_shift: Phổ gốc (dùng để lọc khôi phục ảnh)
    - f_vis: Phổ đã nhân cửa sổ Hanning nếu bật (dùng để dò đốm nhiễu tự động)
    - spectrum_vis: Ảnh phổ Logarithm uint8 [0, 255] để hiển thị
    """
    f = np.fft.fft2(img)
    f_shift = np.fft.fftshift(f)

    if use_hanning:
        M, N = img.shape
        hanning_2d = np.outer(np.hanning(M), np.hanning(N)).astype(np.float32)
        f_vis = np.fft.fftshift(np.fft.fft2(img * hanning_2d))
    else:
        f_vis = f_shift

    magnitude_log = np.log1p(np.abs(f_vis))
    vmax = np.percentile(magnitude_log, 99.8)
    vmin = np.percentile(magnitude_log, 5)
    spectrum_clipped = np.clip(magnitude_log, vmin, vmax)
    spectrum_vis = cv2.normalize(spectrum_clipped, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return f_shift, f_vis, spectrum_vis


def create_bnrf_mask(shape, notch_points, d0, n):
    """
    Tạo mặt nạ Butterworth Notch Reject Filter (BNRF) dạng đốm tròn đối xứng.
    """
    M, N = shape
    u = np.arange(M)
    v = np.arange(N)
    V, U = np.meshgrid(v, u)

    H = np.ones((M, N), dtype=np.float32)
    center_u, center_v = M // 2, N // 2
    eps = 1e-8

    for (u_pt, v_pt) in notch_points:
        uk = u_pt - center_u
        vk = v_pt - center_v

        D_k = np.sqrt((U - center_u - uk) ** 2 + (V - center_v - vk) ** 2)
        D_mk = np.sqrt((U - center_u + uk) ** 2 + (V - center_v + vk) ** 2)

        H_k = 1.0 / (1.0 + (d0 / (D_k + eps)) ** (2 * n))
        H_mk = 1.0 / (1.0 + (d0 / (D_mk + eps)) ** (2 * n))
        H *= (H_k * H_mk)

    return H


def create_strip_notch_mask(shape, stripe_dir="vertical", half_width=8, dc_radius=35, n=2):
    """
    Tạo mặt nạ Butterworth Notch hình dải (Strip Notch) cho nhiễu sọc lưới thực tế.
    """
    M, N = shape
    u = np.arange(M)
    v = np.arange(N)
    V, U = np.meshgrid(v, u)

    center_u, center_v = M // 2, N // 2
    eps = 1e-8

    d_dc = np.sqrt((U - center_u) ** 2 + (V - center_v) ** 2)
    h_dc_protect = 1.0 / (1.0 + (d_dc / (dc_radius + eps)) ** (2 * n))

    H = np.ones((M, N), dtype=np.float32)

    if stripe_dir in ("vertical", "both"):
        d_u = np.abs(U - center_u)
        h_strip_h = 1.0 / (1.0 + (half_width / (d_u + eps)) ** (2 * n))
        H *= (1.0 - (1.0 - h_strip_h) * (1.0 - h_dc_protect))

    if stripe_dir in ("horizontal", "both"):
        d_v = np.abs(V - center_v)
        h_strip_v = 1.0 / (1.0 + (half_width / (d_v + eps)) ** (2 * n))
        H *= (1.0 - (1.0 - h_strip_v) * (1.0 - h_dc_protect))

    return H


def create_glpf_mask(shape, d0):
    """
    Tạo mặt nạ Bộ lọc thông thấp Gauss (GLPF) để so sánh đối chứng với BNRF.
    """
    M, N = shape
    u = np.arange(M)
    v = np.arange(N)
    V, U = np.meshgrid(v, u)

    center_u, center_v = M // 2, N // 2
    D_sq = (U - center_u) ** 2 + (V - center_v) ** 2
    H = np.exp(-D_sq / (2.0 * (d0 ** 2) + 1e-8)).astype(np.float32)
    return H


def apply_notch_filter(f_shift, mask):
    """Nhân phổ với mặt nạ và biến đổi ngược 2D-IFFT."""
    g_shift = f_shift * mask
    g_ishift = np.fft.ifftshift(g_shift)
    img_restored = np.real(np.fft.ifft2(g_ishift))
    img_restored = np.clip(img_restored, 0, 255).astype(np.uint8)
    return img_restored


def evaluate_metrics(clean_img, target_img):
    """Tính PSNR và SSIM giữa ảnh chuẩn và ảnh cần đánh giá."""
    clean_u8 = np.clip(clean_img, 0, 255).astype(np.uint8)
    target_u8 = np.clip(target_img, 0, 255).astype(np.uint8)
    if clean_u8.shape != target_u8.shape:
        clean_u8 = cv2.resize(clean_u8, (target_u8.shape[1], target_u8.shape[0]))
    val_psnr = psnr(clean_u8, target_u8, data_range=255)
    val_ssim = ssim(clean_u8, target_u8, data_range=255)
    return val_psnr, val_ssim


def auto_detect_notches(f_vis, dc_radius=25, threshold_k=4.0, max_pairs=5):
    """
    Tự động phát hiện tọa độ các cặp đốm nhiễu trên phổ 2D-FFT (ưu tiên truyền f_vis đã qua Hanning).
    """
    M, N = f_vis.shape
    mag = np.log1p(np.abs(f_vis)).astype(np.float32)

    background = cv2.GaussianBlur(mag, (21, 21), 0)
    diff = mag - background

    u = np.arange(M)
    v = np.arange(N)
    V, U = np.meshgrid(v, u)
    center_u, center_v = M // 2, N // 2
    dist_dc = np.sqrt((U - center_u) ** 2 + (V - center_v) ** 2)
    diff[dist_dc < dc_radius] = 0

    kernel = np.ones((15, 15), np.uint8)
    local_max = (diff == cv2.dilate(diff, kernel))

    valid_vals = diff[dist_dc >= dc_radius]
    thresh = np.mean(valid_vals) + threshold_k * np.std(valid_vals)
    peaks_mask = local_max & (diff > thresh)

    peaks_u, peaks_v = np.where(peaks_mask)
    candidates = []
    for u_pt, v_pt in zip(peaks_u, peaks_v):
        if u_pt < center_u or (u_pt == center_u and v_pt < center_v):
            candidates.append((diff[u_pt, v_pt], float(u_pt), float(v_pt)))

    candidates.sort(key=lambda x: x[0], reverse=True)
    detected_points = [(u_pt, v_pt) for (_, u_pt, v_pt) in candidates[:max_pairs]]
    return detected_points