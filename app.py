import streamlit as st
import numpy as np
import pandas as pd
import cv2
from PIL import Image
from io import BytesIO
from streamlit_image_coordinates import streamlit_image_coordinates

from notch_utils import (
    load_xray_image,
    compute_fft_spectrum,
    create_bnrf_mask,
    create_strip_notch_mask,
    create_glpf_mask,
    apply_notch_filter,
    evaluate_metrics,
    auto_detect_notches,
)

st.set_page_config(page_title="X-Ray Notch Filter Tool", layout="wide")
st.title("Công cụ loại bỏ nhiễu sọc tuần hoàn trên ảnh X-quang ngực (2D-FFT Notch Filter)")

# Khởi tạo session_state
if "notch_points" not in st.session_state:
    st.session_state.notch_points = []
if "last_click" not in st.session_state:
    st.session_state.last_click = None
if "current_file_id" not in st.session_state:
    st.session_state.current_file_id = None

# --- SIDEBAR: Tải ảnh & Cấu hình bộ lọc ---
with st.sidebar:
    st.header("1. Tải dữ liệu đầu vào")
    noisy_file = st.file_uploader(
        "Tải ảnh X-quang bị nhiễu (PNG, JPG, DCM)",
        type=["png", "jpg", "jpeg", "dcm"],
    )
    clean_file = st.file_uploader(
        "Tải ảnh sạch đối chiếu (Tùy chọn - để tính PSNR/SSIM)",
        type=["png", "jpg", "jpeg", "dcm"],
    )

    st.header("2. Chế độ & Tham số lọc")
    use_hanning = st.checkbox(
        "Dùng cửa sổ Hanning hiển thị & rà phổ",
        value=True,
        help="Khử vệt chữ thập giả ở rìa ảnh để dễ nhìn và rà đúng đốm nhiễu thực tế.",
    )

    filter_mode = st.radio(
        "Chế độ lọc Notch:",
        options=[
            "Lọc đốm tròn (BNRF)",
            "Lọc hình dải (Strip Notch)",
            "Kết hợp cả hai",
        ],
        index=0,
    )

    d0 = st.slider("Bán kính cắt D0 (pixels)", min_value=1, max_value=60, value=12, step=1)
    n_order = st.slider("Bậc lọc n", min_value=1, max_value=5, value=2, step=1)

    # Tham số riêng cho chế độ lọc hình dải (nhiễu lưới thực tế)
    stripe_dir = "vertical"
    strip_width = 6
    dc_protect = 40
    if filter_mode in ("Lọc hình dải (Strip Notch)", "Kết hợp cả hai"):
        st.markdown("**Tham số lọc hình dải (Nhiễu lưới):**")
        stripe_label = st.selectbox(
            "Hướng sọc nhiễu trên ảnh X-quang:",
            [
                "Sọc dọc (chặn dải ngang trên phổ)",
                "Sọc ngang (chặn dải dọc trên phổ)",
                "Cả hai chiều",
            ],
        )
        dir_map = {
            "Sọc dọc (chặn dải ngang trên phổ)": "vertical",
            "Sọc ngang (chặn dải dọc trên phổ)": "horizontal",
            "Cả hai chiều": "both",
        }
        stripe_dir = dir_map[stripe_label]
        strip_width = st.slider("Độ rộng dải chắn (pixels)", min_value=1, max_value=30, value=6, step=1)
        dc_protect = st.slider("Bán kính bảo vệ tâm DC (pixels)", min_value=15, max_value=150, value=40, step=5)

    st.header("3. Quản lý điểm nhiễu")
    sensitivity = st.slider(
        "Độ nhạy rà tự động (k)",
        min_value=2.5,
        max_value=8.0,
        value=4.0,
        step=0.5,
        help="Giảm k nếu không tìm thấy đốm nhiễu; tăng k nếu bắt nhầm quá nhiều điểm.",
    )
    auto_detect_btn = st.button("Tự động rà đốm nhiễu", type="primary", use_container_width=True)

    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("Xóa điểm cuối", use_container_width=True):
            if st.session_state.notch_points:
                st.session_state.notch_points.pop()
                st.session_state.last_click = None
                st.rerun()
    with col_btn2:
        if st.button("Xóa tất cả", use_container_width=True):
            st.session_state.notch_points = []
            st.session_state.last_click = None
            st.rerun()

    st.header("4. Đối chứng lọc Gauss (GLPF)")
    enable_glpf = st.checkbox(
        "So sánh với bộ lọc thông thấp Gauss",
        value=False,
        help="Chạy song song GLPF trên cùng ảnh nhiễu để đối chiếu độ sắc nét và PSNR/SSIM.",
    )
    d0_glpf = 50
    if enable_glpf:
        d0_glpf = st.slider(
            "Tần số cắt GLPF (D0_gauss)",
            min_value=10,
            max_value=200,
            value=50,
            step=5,
        )

# --- XỬ LÝ CHÍNH ---
if noisy_file is None:
    st.info("Hãy tải lên một ảnh X-quang bị nhiễu ở thanh bên trái để bắt đầu.")
    st.stop()

# Reset danh sách điểm nhiễu nếu người dùng đổi sang ảnh mới
file_id = f"{noisy_file.name}_{noisy_file.size}"
if st.session_state.current_file_id != file_id:
    st.session_state.notch_points = []
    st.session_state.last_click = None
    st.session_state.current_file_id = file_id

# Đọc ảnh và tính 2D-FFT
try:
    img_noisy = load_xray_image(noisy_file)
except Exception as e:
    st.error(f"Lỗi khi đọc ảnh đầu vào: {e}")
    st.stop()

M, N = img_noisy.shape
center_u, center_v = M // 2, N // 2
f_shift, f_vis, spectrum_vis = compute_fft_spectrum(img_noisy, use_hanning=use_hanning)

# Xử lý sự kiện bấm nút Tự động rà đốm nhiễu (dùng f_vis đã khử rò rỉ biên)
if auto_detect_btn:
    auto_pts = auto_detect_notches(f_vis, dc_radius=25, threshold_k=sensitivity, max_pairs=5)
    st.session_state.notch_points = auto_pts
    st.session_state.last_click = None
    if len(auto_pts) == 0:
        st.sidebar.warning("Không tìm thấy đốm nhiễu rõ rệt. Hãy thử giảm độ nhạy (k).")
    else:
        st.sidebar.success(f"Đã tự động phát hiện {len(auto_pts)} cặp đốm nhiễu!")

# --- PHẦN 1: CHỌN ĐIỂM NHIỄU TRỰC TIẾP TRÊN PHỔ ---
st.subheader("Bước 1: Nhấp trực tiếp vào các đốm nhiễu sáng trên Phổ biên độ Logarithm")
st.caption("Lưu ý: Bạn chỉ cần nhấp vào 1 đốm trong mỗi cặp, hệ thống sẽ tự động đánh dấu và lọc luôn điểm đối xứng qua tâm.")

# Vẽ dấu cộng xanh tại tâm DC và vòng tròn đánh dấu các điểm đã chọn
spec_rgb = cv2.cvtColor(spectrum_vis, cv2.COLOR_GRAY2RGB)
cv2.drawMarker(
    spec_rgb,
    (center_v, center_u),
    (0, 255, 0),
    markerType=cv2.MARKER_CROSS,
    markerSize=12,
    thickness=1,
)

for (u_pt, v_pt) in st.session_state.notch_points:
    cv2.circle(spec_rgb, (int(v_pt), int(u_pt)), radius=max(5, int(d0)), color=(255, 0, 0), thickness=2)
    sym_u = 2 * center_u - u_pt
    sym_v = 2 * center_v - v_pt
    cv2.circle(spec_rgb, (int(sym_v), int(sym_u)), radius=max(5, int(d0)), color=(255, 165, 0), thickness=2)

# Thu nhỏ ảnh phổ về chiều rộng cố định để dễ nhấp chọn trên trình duyệt
DISPLAY_WIDTH = 500
scale = DISPLAY_WIDTH / float(N)
DISPLAY_HEIGHT = int(M * scale)
spec_pil = Image.fromarray(spec_rgb).resize((DISPLAY_WIDTH, DISPLAY_HEIGHT))

col_spec, col_info = st.columns([2, 1])
with col_spec:
    click_coords = streamlit_image_coordinates(spec_pil, key="spectrum_click")

# Bắt tọa độ click mới và quy đổi về kích thước gốc (M, N)
if click_coords is not None and click_coords != st.session_state.last_click:
    st.session_state.last_click = click_coords
    v_real = click_coords["x"] / scale
    u_real = click_coords["y"] / scale
    st.session_state.notch_points.append((u_real, v_real))
    st.rerun()

with col_info:
    st.markdown(f"**Kích thước ảnh gốc:** `{M} x {N}` pixels")
    st.markdown(f"**Chế độ lọc:** `{filter_mode}`")
    st.markdown(f"**Số cặp đốm nhiễu đã chọn:** `{len(st.session_state.notch_points)}`")
    if st.session_state.notch_points:
        for idx, (u_pt, v_pt) in enumerate(st.session_state.notch_points, 1):
            st.write(
                f"Cặp {idx}: `u = {u_pt:.1f}, v = {v_pt:.1f}` "
                f"(lệch tâm: `{u_pt - center_u:+.1f}, {v_pt - center_v:+.1f}`)"
            )

# --- PHẦN 2: ÁP DỤNG NOTCH FILTER & HIỂN THỊ 3 KHUNG HÌNH SIDE-BY-SIDE ---
mask = np.ones((M, N), dtype=np.float32)

if filter_mode in ("Lọc đốm tròn (BNRF)", "Kết hợp cả hai"):
    mask *= create_bnrf_mask((M, N), st.session_state.notch_points, d0=d0, n=n_order)

if filter_mode in ("Lọc hình dải (Strip Notch)", "Kết hợp cả hai"):
    mask *= create_strip_notch_mask(
        (M, N),
        stripe_dir=stripe_dir,
        half_width=strip_width,
        dc_radius=dc_protect,
        n=n_order,
    )

img_restored = apply_notch_filter(f_shift, mask)
img_noisy_u8 = np.clip(img_noisy, 0, 255).astype(np.uint8)

st.divider()
st.subheader("Bước 2: Kết quả khôi phục ảnh")

c1, c2, c3 = st.columns(3)
with c1:
    st.image(img_noisy_u8, caption="1. Ảnh X-quang bị nhiễu", use_container_width=True)
with c2:
    mask_vis = (mask * 255).astype(np.uint8)
    st.image(mask_vis, caption=f"2. Mặt nạ lọc ({filter_mode})", use_container_width=True)
with c3:
    st.image(img_restored, caption="3. Ảnh sau khi khôi phục (Notch)", use_container_width=True)

# --- PHẦN 2B: SO SÁNH ĐỐI CHỨNG VỚI GLPF (NẾU BẬT) ---
img_glpf = None
if enable_glpf:
    mask_glpf = create_glpf_mask((M, N), d0=d0_glpf)
    img_glpf = apply_notch_filter(f_shift, mask_glpf)

    st.divider()
    st.subheader("So sánh trực quan: Lọc thông thấp Gauss (GLPF) vs. Lọc Notch (BNRF)")
    g1, g2, g3 = st.columns(3)
    with g1:
        st.image((mask_glpf * 255).astype(np.uint8), caption=f"Mặt nạ GLPF (D0 = {d0_glpf})", use_container_width=True)
    with g2:
        st.image(img_glpf, caption="Ảnh sau lọc Gauss (GLPF - mờ biên)", use_container_width=True)
    with g3:
        st.image(img_restored, caption="Ảnh sau lọc Notch (BNRF - giữ nét)", use_container_width=True)

# --- PHẦN 3: ĐÁNH GIÁ ĐỊNH LƯỢNG (NẾU CÓ ẢNH SẠCH) & TẢI XUỐNG ---
if clean_file is not None:
    try:
        img_clean = load_xray_image(clean_file)
        psnr_before, ssim_before = evaluate_metrics(img_clean, img_noisy)
        psnr_after, ssim_after = evaluate_metrics(img_clean, img_restored)

        st.divider()
        st.subheader("Đánh giá định lượng (So với ảnh sạch)")
        m1, m2 = st.columns(2)
        m1.metric("PSNR – Notch (dB)", f"{psnr_after:.2f} dB", delta=f"{psnr_after - psnr_before:+.2f} dB")
        m2.metric("SSIM – Notch", f"{ssim_after:.4f}", delta=f"{ssim_after - ssim_before:+.4f}")

        rows = [
            {"Trạng thái ảnh": "1. Ảnh bị nhiễu sọc", "PSNR (dB)": round(psnr_before, 2), "SSIM": round(ssim_before, 4)},
        ]
        if img_glpf is not None:
            psnr_glpf, ssim_glpf = evaluate_metrics(img_clean, img_glpf)
            rows.append(
                {"Trạng thái ảnh": f"2. Lọc thông thấp Gauss (D0={d0_glpf})", "PSNR (dB)": round(psnr_glpf, 2), "SSIM": round(ssim_glpf, 4)}
            )
        rows.append(
            {"Trạng thái ảnh": f"3. Lọc Notch ({filter_mode})", "PSNR (dB)": round(psnr_after, 2), "SSIM": round(ssim_after, 4)}
        )
        st.table(pd.DataFrame(rows))
    except Exception as e:
        st.error(f"Lỗi khi đọc ảnh sạch đối chiếu: {e}")

# Nút tải ảnh đã khôi phục
buf = BytesIO()
Image.fromarray(img_restored).save(buf, format="PNG")
st.download_button(
    label="Tải ảnh sau khôi phục (PNG)",
    data=buf.getvalue(),
    file_name=f"restored_{noisy_file.name.rsplit('.', 1)[0]}.png",
    mime="image/png",
)