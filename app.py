
import streamlit as st
import numpy as np
import tensorflow as tf

from PIL import Image, ImageOps
from pathlib import Path
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# ==========================================
# تنظیمات اصلی برنامه
# ==========================================

st.set_page_config(
    page_title="Breast Cancer AI",
    page_icon="🩺",
    layout="wide"
)

MODEL_PATH = Path(
    "results_mobilenet_transfer/best_mobilenet_transfer.keras"
)

IMAGE_SIZE = (224, 224)

# آستانه انتخاب‌شده قبلی بر اساس داده اعتبارسنجی
THRESHOLD = 0.453


# ==========================================
# بارگذاری مدل
# ==========================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    return tf.keras.models.load_model(MODEL_PATH)


# ==========================================
# پیش‌پردازش تصویر ورودی
# ==========================================

def preprocess_uploaded_image(image):

    # تبدیل تصویر به خاکستری
    image = ImageOps.grayscale(image)

    # تبدیل پیکسل‌ها به آرایه
    image_array = np.asarray(image).astype(np.float32)

    # نرمال‌سازی صدکی مشابه داده‌های آموزشی
    low = np.percentile(image_array, 2)
    high = np.percentile(image_array, 98)

    if high > low:
        image_array = np.clip(
            (image_array - low) / (high - low),
            0,
            1
        ) * 255
    else:
        image_array = np.zeros_like(image_array)

    image_array = image_array.astype(np.uint8)

    # تبدیل دوباره به تصویر
    image = Image.fromarray(image_array)

    # تغییر اندازه بدون تغییر نسبت تصویر
    image = ImageOps.pad(
        image,
        IMAGE_SIZE,
        method=Image.Resampling.LANCZOS,
        color=0,
        centering=(0.5, 0.5)
    )

    # تبدیل به سه کانال RGB
    image = image.convert("RGB")

    # تبدیل به آرایه مناسب MobileNetV2
    image_array = np.asarray(image).astype(np.float32)

    # پیش‌پردازش مخصوص MobileNetV2
    image_array = preprocess_input(image_array)

    # اضافه کردن بعد batch
    image_array = np.expand_dims(image_array, axis=0)

    return image, image_array


# ==========================================
# ظاهر صفحه
# ==========================================

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #071522, #102b3b);
    color: white;
}

.main-title {
    text-align: center;
    font-size: 38px;
    font-weight: 800;
    color: #55e6c1;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    color: #b4c8d5;
    font-size: 16px;
    margin-bottom: 35px;
}

.panel {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(85,230,193,0.25);
    border-radius: 18px;
    padding: 24px;
    margin-bottom: 20px;
}

.result-title {
    font-size: 25px;
    font-weight: bold;
    text-align: center;
}

.stButton button {
    background: #19c99a;
    color: #061923;
    border: none;
    border-radius: 12px;
    font-weight: bold;
    height: 48px;
    width: 100%;
}

.stButton button:hover {
    background: #55e6c1;
    color: #061923;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# سربرگ
# ==========================================

st.markdown(
    '<div class="main-title">BREAST CANCER AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">سامانه آزمایشی تحلیل تصاویر ماموگرافی با یادگیری عمیق</div>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# بارگذاری تصویر توسط کاربر
# ==========================================

left, right = st.columns([1, 1], gap="large")

with left:

    st.markdown(
        '<div class="panel">',
        unsafe_allow_html=True
    )

    st.subheader("📤 انتخاب تصویر ماموگرافی")

    uploaded_file = st.file_uploader(
        "تصویر موردنظر را انتخاب کنید",
        type=["png", "jpg", "jpeg"]
    )

    st.caption(
        "فرمت‌های مجاز: PNG، JPG و JPEG"
    )

    st.markdown("</div>", unsafe_allow_html=True)


# ==========================================
# نمایش تصویر
# ==========================================

with right:

    st.markdown(
        '<div class="panel">',
        unsafe_allow_html=True
    )

    st.subheader("🖼️ پیش‌نمایش تصویر")

    if uploaded_file is not None:

        original_image = Image.open(uploaded_file)

        st.image(
            original_image,
            caption="تصویر انتخاب‌شده",
            use_container_width=True
        )

    else:

        st.info(
            "پس از انتخاب تصویر، پیش‌نمایش آن اینجا نمایش داده می‌شود."
        )

    st.markdown("</div>", unsafe_allow_html=True)


# ==========================================
# اجرای مدل و نمایش نتیجه
# ==========================================

st.divider()

if uploaded_file is not None:

    if st.button("شروع تحلیل تصویر"):

        try:

            with st.spinner("مدل در حال تحلیل تصویر است..."):

                # بارگذاری مدل
                model = load_model()

                # آماده‌سازی تصویر
                original_image = Image.open(uploaded_file)

                processed_image, input_array = (
                    preprocess_uploaded_image(original_image)
                )

                # پیش‌بینی مدل
                prediction = model.predict(
                    input_array,
                    verbose=0
                )

                # استخراج احتمال خروجی
                probability = float(
                    np.asarray(prediction).reshape(-1)[0]
                )

                # تبدیل احتمال به درصد
                malignant_probability = probability * 100

                # تعیین کلاس با آستانه اعتبارسنجی
                if probability >= THRESHOLD:

                    predicted_class = "بدخیم"
                    result_color = "#ff6b6b"

                else:

                    predicted_class = "خوش‌خیم"
                    result_color = "#55e6c1"

            st.divider()

            st.subheader("📊 نتیجه تحلیل مدل")

            result_col1, result_col2 = st.columns(2)

            with result_col1:

                st.markdown(
                    f"""
                    <div class="panel">
                        <div class="result-title">
                            نتیجه پیش‌بینی
                        </div>
                        <h1 style="text-align:center;color:{result_color}">
                            {predicted_class}
                        </h1>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            with result_col2:

                st.markdown(
                    f"""
                    <div class="panel">
                        <div class="result-title">
                            احتمال خروجی کلاس بدخیم
                        </div>
                        <h1 style="text-align:center;color:#55e6c1">
                            {malignant_probability:.2f}%
                        </h1>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            st.progress(
                max(0.0, min(1.0, probability))
            )

            st.caption(
                f"آستانه تصمیم مدل: {THRESHOLD:.3f}"
            )

            with st.expander("مشاهده تصویر پس از پیش‌پردازش"):

                st.image(
                    processed_image,
                    caption="تصویر آماده‌شده برای مدل (224 × 224)",
                    use_container_width=True
                )

            st.warning(
                "این خروجی صرفاً پیش‌بینی یک مدل پژوهشی است. "
                "نتیجه آن تشخیص پزشکی نیست و نباید برای تصمیم‌گیری "
                "درمان یا رد و تأیید سرطان استفاده شود."
            )

        except Exception as error:

            st.error(
                f"خطا هنگام اجرای مدل: {error}"
            )

else:

    st.info(
        "برای شروع، ابتدا یک تصویر ماموگرافی انتخاب کنید."
    )


# ==========================================
# پابرگ
# ==========================================

st.divider()

st.markdown(
    """
    <div style="text-align:center;color:#8da8b8">
        Breast Cancer Detection | Research Prototype
    </div>
    """,
    unsafe_allow_html=True
)
