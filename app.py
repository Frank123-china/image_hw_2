import math
from dataclasses import dataclass
import io
from typing import Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st  # type: ignore
from PIL import Image


@dataclass
class RoiBox:
    x: int
    y: int
    w: int
    h: int


def EnsureOdd(value: int, min_value: int = 1, max_value: int = 999) -> int:
    """Ensure `value` is odd and inside [min_value, max_value]."""
    value = int(value)
    value = max(min_value, min(max_value, value))
    if value % 2 == 0:
        # Shift by 1 to keep it odd (prefer increasing if possible).
        if value + 1 <= max_value:
            value += 1
        else:
            value -= 1
    # As a last resort, clamp again.
    value = max(min_value, min(max_value, value))
    return value


def ClampRoi(roi: RoiBox, img_w: int, img_h: int) -> RoiBox:
    """Clamp ROI to be fully inside the image."""
    x = int(max(0, min(roi.x, img_w - 1)))
    y = int(max(0, min(roi.y, img_h - 1)))
    w = int(max(1, min(roi.w, img_w - x)))
    h = int(max(1, min(roi.h, img_h - y)))
    return RoiBox(x=x, y=y, w=w, h=h)


def NormalizeToUint8(img: np.ndarray) -> np.ndarray:
    """Normalize an arbitrary numeric array to uint8 [0..255]."""
    x = img.astype(np.float32)
    mn = float(np.min(x))
    mx = float(np.max(x))
    if mx - mn < 1e-12:
        return np.zeros_like(x, dtype=np.uint8)
    x = (x - mn) * (255.0 / (mx - mn))
    return np.clip(x, 0, 255).astype(np.uint8)


@st.cache_data(show_spinner=False)
def LoadAndPreprocessImage(file_bytes: bytes) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load image bytes and return:
    - gray_u8: HxW uint8 grayscale
    - bgr_u8: HxWx3 uint8 BGR for drawing overlays
    """
    # PIL.Image.open 对“bytes”在部分情况下会尝试当作文件名解析；这里用 BytesIO 强制按字节流读取。
    pil_img = Image.open(io.BytesIO(file_bytes))
    pil_img = pil_img.convert("RGB")
    rgb = np.array(pil_img)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return gray, bgr


def ApplySpatialFilter(gray_u8: np.ndarray, mode: str, ksize: int, sigma: float) -> np.ndarray:
    """Apply spatial-domain filter on grayscale image."""
    ksize = EnsureOdd(ksize, min_value=1, max_value=99)
    sigma = float(sigma)

    if mode == "Box (均值)":
        return cv2.blur(gray_u8, (ksize, ksize))

    if mode == "Gaussian (高斯)":
        # OpenCV expects sigmaX/sigmaY; if sigma is 0, it will infer from ksize.
        return cv2.GaussianBlur(gray_u8, (ksize, ksize), sigmaX=sigma if sigma > 0 else 0)

    if mode == "Median (中值)":
        return cv2.medianBlur(gray_u8, ksize)

    if mode == "Sobel (边缘检测)":
        # Optional denoise before gradients; makes sigma slider meaningful for Sobel too.
        if sigma > 0:
            blur = cv2.GaussianBlur(gray_u8, (ksize, ksize), sigmaX=sigma)
        else:
            blur = gray_u8

        gx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=ksize)
        gy = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=ksize)
        mag = cv2.magnitude(gx, gy)
        return NormalizeToUint8(mag)

    raise ValueError(f"Unknown spatial mode: {mode}")


def ComputeGradientsROI(
    gray_u8: np.ndarray,
    roi: RoiBox,
    sobel_ksize: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute Sobel gradients on ROI and return (roi_u8, mag_u8, ang_rad, quiver_u/v)."""
    roi = ClampRoi(roi, img_w=gray_u8.shape[1], img_h=gray_u8.shape[0])
    x, y, w, h = roi.x, roi.y, roi.w, roi.h
    roi_u8 = gray_u8[y : y + h, x : x + w]

    sobel_ksize = EnsureOdd(sobel_ksize, min_value=1, max_value=99)
    gx = cv2.Sobel(roi_u8, cv2.CV_64F, 1, 0, ksize=sobel_ksize)
    gy = cv2.Sobel(roi_u8, cv2.CV_64F, 0, 1, ksize=sobel_ksize)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=False)

    # Normalize magnitude for stable arrow sizing.
    mag_norm = mag / (np.max(mag) + 1e-12)
    u = mag_norm * np.cos(ang)
    v = mag_norm * np.sin(ang)
    return roi_u8, NormalizeToUint8(mag), ang, u, v


def DrawQuiverOnROI(roi_u8: np.ndarray, u: np.ndarray, v: np.ndarray) -> plt.Figure:
    """Create a Matplotlib quiver figure for gradients on ROI."""
    h, w = roi_u8.shape[:2]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(roi_u8, cmap="gray")

    # Match image coordinate system: y increases downward.
    ax.set_ylim([h, 0])
    ax.set_xlim([0, w])

    # Density heuristic to keep arrows readable on large ROIs.
    step = int(max(1, min(h, w) // 18))
    xs = np.arange(0, w, step)
    ys = np.arange(0, h, step)
    X, Y = np.meshgrid(xs, ys)
    u_s = u[::step, ::step]
    v_s = v[::step, ::step]

    ax.quiver(
        X,
        Y,
        u_s,
        v_s,
        angles="xy",
        scale_units="xy",
        scale=1.8,
        width=0.002,
        color="deepskyblue",
        alpha=0.95,
    )
    ax.axis("off")
    fig.tight_layout()
    return fig


def RotateTranslateScale(gray_u8: np.ndarray, angle_deg: float, tx: float, ty: float, scale: float) -> np.ndarray:
    """Apply rotation+translation+scaling using OpenCV warpAffine."""
    h, w = gray_u8.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    angle_deg = float(angle_deg)
    tx = float(tx)
    ty = float(ty)
    scale = float(scale)
    scale = max(0.05, scale)

    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, scale)
    M[0, 2] += tx
    M[1, 2] += ty
    out = cv2.warpAffine(
        gray_u8,
        M,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT101,
    )
    return out


def SpectrumFromGray(gray_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (spectrum_vis, fft_shift_complex)."""
    x = gray_u8.astype(np.float32)
    fft = np.fft.fft2(x)
    fft_shift = np.fft.fftshift(fft)
    spectrum_vis = np.log1p(np.abs(fft_shift))
    # Normalize for stable colormap range.
    spectrum_vis = spectrum_vis / (np.max(spectrum_vis) + 1e-12)
    return spectrum_vis, fft_shift


def BuildCircularMask(shape_hw: Tuple[int, int], radius: int, keep_low: bool) -> np.ndarray:
    """Build a centered circular mask for frequency-domain filtering."""
    h, w = shape_hw
    radius = int(radius)
    radius = max(0, min(radius, min(h, w) // 2))

    cy, cx = h // 2, w // 2
    Y, X = np.ogrid[:h, :w]
    dist2 = (X - cx) ** 2 + (Y - cy) ** 2
    mask_circle = dist2 <= radius * radius
    if keep_low:
        return mask_circle.astype(np.float32)
    return (~mask_circle).astype(np.float32)


def ApplyFrequencyMask(gray_u8: np.ndarray, mask_radius: int, keep_low: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply circular mask in frequency domain and reconstruct.
    Returns (spectrum_vis, spectrum_filtered_vis, recon_u8).
    """
    spectrum_vis, fft_shift = SpectrumFromGray(gray_u8)
    h, w = gray_u8.shape[:2]
    mask = BuildCircularMask((h, w), mask_radius, keep_low=keep_low)
    fft_filtered = fft_shift * mask

    # Visualize filtered spectrum.
    spectrum_filtered_vis = np.log1p(np.abs(fft_filtered))
    spectrum_filtered_vis = spectrum_filtered_vis / (np.max(spectrum_filtered_vis) + 1e-12)

    recon = np.fft.ifft2(np.fft.ifftshift(fft_filtered))
    recon_u8 = NormalizeToUint8(np.real(recon))
    return spectrum_vis, spectrum_filtered_vis, recon_u8


def DrawRoiOverlay(bgr_u8: np.ndarray, roi: RoiBox) -> np.ndarray:
    """Draw ROI rectangle on a BGR image for display."""
    img = bgr_u8.copy()
    roi = ClampRoi(roi, img_w=img.shape[1], img_h=img.shape[0])
    cv2.rectangle(img, (roi.x, roi.y), (roi.x + roi.w, roi.y + roi.h), (0, 255, 0), 2)
    return img


def Main() -> None:
    st.set_page_config(page_title="空间域 vs 频率域 极客演示", layout="wide")

    st.title("空间域 vs 频率域 · 交互式图像处理演示")
    st.caption("用极简 UI，把空间特征与频域特性用同一张图串起来观察。")

    with st.sidebar:
        st.header("全局控制")
        uploaded = st.file_uploader("上传图片", type=["png", "jpg", "jpeg", "webp"])

        if uploaded is not None:
            st.caption(f"文件：{uploaded.name}")

        tab_focus = st.selectbox(
            "当前探索模块",
            ["空间图像滤波器", "图像梯度与局部特征", "频率域滤波与变换", "健壮性与架构"],
            index=0,
        )

        st.divider()
        st.caption("提示：滑块拖动会触发计算；频率域模块会更耗时。")

    if uploaded is None:
        st.info("请先在左侧上传一张图片。")
        st.stop()

    gray_u8, bgr_u8 = LoadAndPreprocessImage(uploaded.getvalue())
    img_h, img_w = gray_u8.shape[:2]

    # Main tabs (4 core modules)
    tab_spatial, tab_grad, tab_freq, tab_arch = st.tabs(
        ["空间图像滤波器", "图像梯度与局部特征", "频率域滤波与变换", "健壮性与架构"]
    )

    tabs_map = {
        "空间图像滤波器": tab_spatial,
        "图像梯度与局部特征": tab_grad,
        "频率域滤波与变换": tab_freq,
        "健壮性与架构": tab_arch,
    }
    # Light focus hint: if not focused, still render quickly with current values.
    # Streamlit doesn't support "activate tab" programmatically, so we just keep widgets in each tab.
    # The selection mostly helps the user locate where to look.

    with tab_spatial:
        st.subheader("空间图像滤波器模块")
        spatial_mode = st.selectbox(
            "选择滤波器",
            ["Box (均值)", "Gaussian (高斯)", "Median (中值)", "Sobel (边缘检测)"],
            index=0,
        )

        # Kernel size must be odd.
        ksize_ui = st.slider(
            "Kernel Size（必须为奇数）",
            min_value=1,
            max_value=31,
            step=2,
            value=7,
        )
        sigma_ui = st.slider("Sigma（用于高斯；也用于 Sobel 前的平滑）", min_value=0.0, max_value=5.0, value=1.0, step=0.1)

        show_btn = st.button("应用滤波", type="primary", use_container_width=False)
        if show_btn:
            with st.spinner("正在进行空间域滤波…"):
                filtered = ApplySpatialFilter(gray_u8, spatial_mode, ksize_ui, sigma_ui)
        else:
            # Provide immediate feedback even before pressing.
            filtered = ApplySpatialFilter(gray_u8, spatial_mode, ksize_ui, sigma_ui)

        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown("**原图**")
            st.image(gray_u8, channels="GRAY", use_column_width=True)
        with c2:
            st.markdown("**滤波结果**")
            st.image(filtered, channels="GRAY", use_column_width=True)

    with tab_grad:
        st.subheader("图像梯度与局部特征模块")

        # ROI sliders depend on image size.
        st.markdown("用滑块在原图上定义 ROI（感兴趣区域），然后计算 ROI 的 Sobel 梯度。")
        colA, colB = st.columns([1, 2])
        with colA:
            st.caption(f"当前图像尺寸：{img_w} × {img_h}")

            roi_x = st.slider("X 坐标", min_value=0, max_value=max(0, img_w - 1), value=max(0, img_w // 4), step=1, key="roi_x")
            roi_y = st.slider("Y 坐标", min_value=0, max_value=max(0, img_h - 1), value=max(0, img_h // 4), step=1, key="roi_y")
            roi_min_w = max(1, min(10, img_w))
            roi_min_h = max(1, min(10, img_h))
            roi_w = st.slider("宽度", min_value=roi_min_w, max_value=img_w, value=min(200, img_w), step=1, key="roi_w")
            roi_h = st.slider("高度", min_value=roi_min_h, max_value=img_h, value=min(200, img_h), step=1, key="roi_h")

            sobel_ksize = st.slider("Sobel Kernel Size（奇数）", min_value=1, max_value=31, step=2, value=3, key="sobel_ksize")

        with colB:
            st.markdown("**ROI 预览**")
            roi = ClampRoi(RoiBox(roi_x, roi_y, roi_w, roi_h), img_w=img_w, img_h=img_h)
            overlay = DrawRoiOverlay(bgr_u8, roi)
            st.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), use_column_width=True)

            # Enlarged ROI
            x, y, w, h = roi.x, roi.y, roi.w, roi.h
            roi_u8 = gray_u8[y : y + h, x : x + w]
            scale = st.slider("ROI 放大倍数", min_value=1, max_value=8, value=4, step=1, key="roi_zoom")
            roi_big = cv2.resize(roi_u8, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
            st.markdown("**放大显示 ROI**")
            st.image(roi_big, channels="GRAY", use_column_width=True)

        with st.spinner("正在计算 ROI 的梯度（Sobel + cartToPolar）…"):
            roi_u8, mag_u8, ang, u, v = ComputeGradientsROI(gray_u8, roi, sobel_ksize)

        g1, g2 = st.columns(2, gap="large")
        with g1:
            st.markdown("**Magnitude（梯度幅值）**")
            st.image(mag_u8, channels="GRAY", use_column_width=True)
        with g2:
            st.markdown("**Direction（梯度方向矢量图）**")
            fig = DrawQuiverOnROI(roi_u8, u, v)
            st.pyplot(fig, use_container_width=True)

    with tab_freq:
        st.subheader("频率域滤波与变换模块")
        st.markdown("先对图像做旋转/平移/缩放，再观察其二维 FFT 的频谱表现；随后在频谱中心或四周做圆形 Mask 并重建。")

        # Geometry controls
        geo_c1, geo_c2 = st.columns(2)
        with geo_c1:
            angle_deg = st.slider("Rotate（旋转角度，度）", min_value=-180, max_value=180, value=0, step=1)
            tx = st.slider("Translate X（像素）", min_value=-200, max_value=200, value=0, step=1)
            ty = st.slider("Translate Y（像素）", min_value=-200, max_value=200, value=0, step=1)
        with geo_c2:
            scale = st.slider("Scale（缩放）", min_value=0.5, max_value=2.0, value=1.0, step=0.01)

        # Frequency mask controls
        mask_mode = st.radio("频域 Mask 选项", ["保留低频（中心圆）", "保留高频（四周圆外）"], index=0)
        keep_low = mask_mode.startswith("保留低频")
        max_radius = max(1, min(img_h, img_w) // 2)
        mask_default = int(min(40, max(1, min(img_h, img_w) // 4)))
        mask_radius = st.slider("Mask 半径（像素）", min_value=1, max_value=max_radius, value=min(mask_default, max_radius))

        do_compute = st.button("执行频率域计算（建议）", type="primary", use_container_width=False)

        # Geometry transform
        if do_compute:
            with st.spinner("正在做几何变换并计算 FFT…"):
                transformed = RotateTranslateScale(gray_u8, angle_deg, tx, ty, scale)
                spectrum_vis, fft_shift = SpectrumFromGray(transformed)
        else:
            transformed = RotateTranslateScale(gray_u8, angle_deg, tx, ty, scale)
            with st.spinner("正在做几何变换并计算 FFT…"):
                spectrum_vis, fft_shift = SpectrumFromGray(transformed)

        colA, colB = st.columns(2, gap="large")
        with colA:
            st.markdown("**变换后的图像**")
            st.image(transformed, channels="GRAY", use_column_width=True)
        with colB:
            st.markdown("**频谱（log |FFT|，shift 后）**")
            fig = plt.figure(figsize=(6, 6))
            plt.imshow(spectrum_vis, cmap="gray")
            plt.axis("off")
            st.pyplot(fig, use_container_width=True)

        st.divider()
        st.markdown("### 频域滤波与重建")
        with st.spinner("正在在频域应用圆形 Mask 并执行反变换…"):
            spectrum_vis0, spectrum_filtered_vis, recon_u8 = ApplyFrequencyMask(
                transformed, mask_radius=mask_radius, keep_low=keep_low
            )

        # Show spectrum before/after + reconstruction
        r1, r2, r3 = st.columns(3, gap="large")
        with r1:
            st.markdown("**原频谱**")
            fig1 = plt.figure(figsize=(4, 4))
            plt.imshow(spectrum_vis0, cmap="gray")
            plt.axis("off")
            st.pyplot(fig1, use_container_width=True)
        with r2:
            st.markdown("**掩膜后频谱**")
            fig2 = plt.figure(figsize=(4, 4))
            plt.imshow(spectrum_filtered_vis, cmap="gray")
            plt.axis("off")
            st.pyplot(fig2, use_container_width=True)
        with r3:
            st.markdown("**重建图像（IFFT）**")
            st.image(recon_u8, channels="GRAY", use_column_width=True)

    with tab_arch:
        st.subheader("健壮性与架构")
        st.markdown(
            """
这个 Demo 的核心点：
1. 把“读图/预处理”封装成 `LoadAndPreprocessImage()`，并用 `@st.cache_data` 缓存，避免拖动滑块反复读取。
2. 空间域滤波、梯度计算、FFT/Mask/重建分别由独立函数封装，便于理解与扩展。
3. 关键输入做了健壮性处理：
   - ROI 自动 clamp 到图像边界；
   - 所有需要奇数 kernel 的地方用 `EnsureOdd()` 兜底。
"""
        )

        st.info(
            "如果你希望“频率域几何变换+FFT”也加入缓存或增加更多滤波器（如带通/方向性滤波），告诉我你的偏好即可。"
        )


if __name__ == "__main__":
    Main()

