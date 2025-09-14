import streamlit as st, requests, io, base64, time, numpy as np
from PIL import Image

st.set_page_config(page_title="Chest X-ray AI", layout="wide")

def b64_to_image(b64):
    return Image.open(io.BytesIO(base64.b64decode(b64)))

API_URL="http://127.0.0.1:8000"

st.markdown("<h1 style='text-align:center;'>Chest X-ray AI: Pneumonia Classifier</h1>", unsafe_allow_html=True)
st.caption("Normal vs Bacterial vs Viral • Grad-CAM focus • Educational demo")

with st.sidebar:
    st.header("How it works")
    st.markdown("• Upload an X-ray")
    st.markdown("• Preprocess to 160×160")
    st.markdown("• Compact CNN infers probabilities")
    st.markdown("• Grad-CAM visualizes focus")
    st.markdown("• Compare with a NORMAL reference")
    st.markdown("Demo only. Not medical advice.")

status_box=st.empty()
try:
    h=requests.get(f"{API_URL}/health", timeout=5)
    if h.headers.get("Content-Type","").startswith("application/json"):
        j=h.json()
    else:
        j=None
    if h.status_code==200:
        status_box.success("API connected")
    else:
        status_box.error(f"API status {h.status_code}: {j.get('error') if j else h.text}")
except Exception as e:
    status_box.error(f"Cannot reach API: {e}")

uploaded = st.file_uploader("Upload Chest X-ray", type=["jpg","jpeg","png"])
if uploaded is not None:
    st.image(Image.open(uploaded), caption="Uploaded", use_container_width=True)

c1, c2, c3 = st.columns([1,1,1])
with c1:
    a = st.empty()
with c2:
    b = st.empty()
with c3:
    c = st.empty()

if st.button("Analyze", disabled=uploaded is None, use_container_width=True):
    prog=st.progress(0, text="Initializing")
    time.sleep(0.2)
    files={"file": (uploaded.name, uploaded.getvalue(), "application/octet-stream")}
    t0=time.time()
    prog.progress(15, text="Uploading")
    time.sleep(0.2)
    try:
        r=requests.post(f"{API_URL}/predict", files=files, timeout=120)
    except Exception as e:
        st.error(str(e))
        st.stop()
    prog.progress(45, text="Preprocessing")
    time.sleep(0.2)
    if not r.headers.get("Content-Type","").startswith("application/json"):
        st.error(r.text if r.text else "Server returned non-JSON")
        st.stop()
    data=r.json()
    if r.status_code!=200:
        st.error(data.get("error","Server error"))
        st.stop()
    prog.progress(75, text="Running model")
    time.sleep(0.2)
    prog.progress(90, text="Generating Grad-CAM")
    time.sleep(0.2)
    prog.progress(100, text="Done")
    probs=data["probs"]
    pred=data["pred_label"]
    overlay_b64=data["overlay_b64"]
    uploaded_b64=data["uploaded_b64"]
    ref_b64=data["reference_normal_b64"]
    st.subheader(f"Prediction: {pred}")
    st.bar_chart({k:[v] for k,v in sorted(probs.items(), key=lambda x: x[1], reverse=True)})
    col1, col2, col3 = st.columns([1,1,1])
    col1.markdown("**Uploaded**")
    col1.image(Image.open(io.BytesIO(base64.b64decode(uploaded_b64))).resize((320,320)), use_container_width=True)
    col2.markdown("**Model Focus (Grad-CAM)**")
    col2.image(Image.open(io.BytesIO(base64.b64decode(overlay_b64))).resize((320,320)), use_container_width=True)
    if ref_b64 is not None:
        col3.markdown("**Reference NORMAL**")
        col3.image(Image.open(io.BytesIO(base64.b64decode(ref_b64))).resize((320,320)), use_container_width=True)
    with st.expander("What’s happening under the hood"):
        st.markdown("Input is normalized and resized to 160×160. A compact CNN with depthwise-separable convolutions outputs class probabilities for NORMAL, BACTERIAL, and VIRAL pneumonia. Grad-CAM highlights influential regions to support interpretability. In clinic, such tools complement radiologist judgment; they are not stand-alone diagnostics.")
    t1=time.time()
    st.info(f"Inference round-trip: {(t1-t0):.2f}s")
