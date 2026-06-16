# --- תא בודד להרצת הפרויקט המלא ---

# 1. התקנות וניקוי סביבה



import os

import pathlib


# הגדרת נתיב המודל (עדכן אם הנתיב שונה)
MODEL_PATH = "https://huggingface.co/itamar123454/galaxy225/resolve/main/fastai_classification_model_galaxies_dan_v4.7.pkl"

# 3. יצירת קוד האפליקציה (app.py)
app_code = r"""
import streamlit as st
from fastai.vision.all import *
import pathlib
import PIL.Image

# תיקון תאימות נתיבים
pathlib.WindowsPath = pathlib.PosixPath

st.set_page_config(page_title="Galaxy Classifier", page_icon="🌌")
st.title("🌌 Galaxy Morphological Classifier")
st.write("פרויקט סיווג גלקסיות: אליפטיות, מחוברות וספירליות.")

@st.cache_resource
def load_model():
    #return load_learner("https://huggingface.co/itamar123454/galaxy225/resolve/main/fastai_classification_model_galaxies_dan_v4.7.pkl")
    from huggingface_hub import hf_hub_download
    model_path = hf_hub_download(
      repo_id="itamar123454/galaxy225",
      filename="fastai_classification_model_galaxies_dan_v4.7.pkl",
      repo_type="model",
    )
    return load_learner(model_path)

try:
    learn = load_model()
except Exception as e:
    st.error(f"שגיאה בטעינת המודל: {e}")
    st.stop()

# לשוניות למצלמה או העלאת קובץ
tab1, tab2 = st.tabs(["📁 העלאת קובץ", "📷 מצלמה"])

img_to_process = None

with tab1:
    uploaded_file = st.file_uploader("בחר תמונה...", type=['png', 'jpg', 'jpeg'])
    if uploaded_file:
        img_to_process = uploaded_file

with tab2:
    camera_file = st.camera_input("צלם תמונה...")
    if camera_file:
        img_to_process = camera_file

if img_to_process is not None:
    img = PILImage.create(img_to_process)
    st.image(img_to_process, caption="הגלקסיה שנבדקה", use_column_width=True)

    with st.spinner('מנתח...'):
        pred, pred_idx, probs = learn.predict(img)

    st.markdown("---")
    st.subheader(f"תוצאה: :green[{pred}]")
    st.write(f"רמת ביטחון: {probs[pred_idx]*100:.2f}%")
"""

with open("app.py", "w") as f:
    f.write(app_code)

# 4. הרצה עם Tunnel חדש
ngrok.kill()
ngrok.set_auth_token("3F258RcWZRNyASxdzCugDrDO7bo_5E9ZWA21ptMkrrfqFAhSc")
public_url = ngrok.connect(8501)

print(f"\n**************************************************")
print(f"האפליקציה באוויר! פתח את הקישור הזה בחלון גלישה בסתר:")
print(f"{public_url.public_url}")
print(f"**************************************************")
