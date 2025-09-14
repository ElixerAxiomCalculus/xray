import os, io, base64, random, numpy as np, tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from flask import Flask, request, jsonify
from flask_cors import CORS
from tensorflow import keras

IMG_SIZE=160
CLASS_NAMES=["NORMAL","BACTERIAL","VIRAL"]
DATA_DIR="data"

app=Flask(__name__)
CORS(app)
model=None
model_error=None
model_src=None

def try_load_model():
    global model, model_error, model_src
    if model is not None or model_error is not None:
        return
    explicit=os.environ.get("MODEL_PATH","").strip()
    candidates=[explicit] if explicit else ["best.keras","final_model.keras"]
    for p in candidates:
        if p and os.path.exists(p):
            try:
                model=keras.models.load_model(p, compile=False)
                model_src=p
                model_error=None
                return
            except Exception as e:
                model=None; model_src=None; model_error=str(e); return
    model_error="No model file found"

def tf_decode_preprocess(file_bytes):
    x=tf.io.decode_image(file_bytes, channels=1, expand_animations=False)
    x=tf.image.grayscale_to_rgb(x)
    x=tf.image.resize(x,[IMG_SIZE,IMG_SIZE])
    x=tf.image.convert_image_dtype(x, tf.float32)
    x=tf.expand_dims(x,0)
    return x

def _iter_layers(m):
    for l in getattr(m,"layers",[]):
        yield l
        if isinstance(l, tf.keras.Model):
            for s in _iter_layers(l):
                yield s

def _find_last_conv(model_):
    last=None
    for l in _iter_layers(model_):
        try:
            if len(l.output.shape)==4:
                last=l
        except:
            pass
    return last

def grad_cam(model_, img_tensor):
    lc=_find_last_conv(model_)
    grad_model=tf.keras.Model(model_.input,[model_.get_layer(lc.name).output, model_.output])
    with tf.GradientTape() as tape:
        conv, preds=grad_model(img_tensor)
        idx=tf.argmax(preds[0])
        loss=preds[:, idx]
    grads=tape.gradient(loss, conv)[0]
    weights=tf.reduce_mean(grads, axis=(0,1,2))
    cam=tf.reduce_sum(weights*conv[0], axis=-1)
    cam=tf.maximum(cam,0)
    cam=cam/(tf.reduce_max(cam)+1e-9)
    cam=tf.image.resize(tf.expand_dims(cam,-1), [IMG_SIZE,IMG_SIZE]).numpy()[:,:,0]
    return cam, preds.numpy()[0]

def overlay_cam(rgb_0_1, cam):
    fig=plt.figure(figsize=(3,3), dpi=160)
    plt.imshow(np.clip(rgb_0_1,0,1))
    plt.imshow(cam, cmap="jet", alpha=0.4)
    plt.axis("off")
    buf=io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")

def encode_png_uint8(rgb_0_1):
    arr=(np.clip(rgb_0_1,0,1)*255).astype(np.uint8)
    import PIL.Image as Image
    buf=io.BytesIO(); Image.fromarray(arr).save(buf, format="PNG"); buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")

def pick_reference_normal():
    cand=[]
    for root,_,files in os.walk(os.path.join(DATA_DIR,"test","NORMAL")):
        for f in files:
            if f.lower().endswith((".jpg",".jpeg",".png",".bmp")):
                cand.append(os.path.join(root,f))
    if not cand:
        for root,_,files in os.walk(os.path.join(DATA_DIR,"train","NORMAL")):
            for f in files:
                if f.lower().endswith((".jpg",".jpeg",".png",".bmp")):
                    cand.append(os.path.join(root,f))
    if not cand:
        return None
    p=random.choice(cand)
    raw=tf.io.read_file(p)
    x=tf.io.decode_image(raw, channels=1, expand_animations=False)
    x=tf.image.grayscale_to_rgb(x)
    x=tf.image.resize(x,[IMG_SIZE,IMG_SIZE])
    x=tf.image.convert_image_dtype(x, tf.float32).numpy()
    return x

@app.route("/health", methods=["GET"])
def health():
    try_load_model()
    if model_error:
        return jsonify({"status":"error","error":model_error}), 503
    return jsonify({"status":"ok","classes":CLASS_NAMES,"img_size":IMG_SIZE,"model_src":model_src}), 200

@app.route("/selftest", methods=["GET"])
def selftest():
    try_load_model()
    if model_error:
        return jsonify({"error":model_error}), 503
    out=[]
    for cls in CLASS_NAMES:
        folder=os.path.join(DATA_DIR,"test",cls)
        if not os.path.isdir(folder):
            continue
        files=[os.path.join(folder,f) for f in os.listdir(folder) if f.lower().endswith((".jpg",".jpeg",".png",".bmp"))]
        files=files[:3]
        for p in files:
            raw=tf.io.read_file(p).numpy()
            t=tf_decode_preprocess(raw)
            _, probs=grad_cam(model, t)
            out.append({"path":p,"true":cls,"pred":CLASS_NAMES[int(np.argmax(probs))],"probs":{CLASS_NAMES[i]:float(probs[i]) for i in range(len(CLASS_NAMES))}})
    return jsonify({"model_src":model_src,"samples":out}), 200

@app.route("/predict", methods=["POST"])
def predict():
    try:
        try_load_model()
        if model_error:
            return jsonify({"error":model_error}), 503
        if "file" not in request.files:
            return jsonify({"error":"no file"}), 400
        f=request.files["file"].read()
        t=tf_decode_preprocess(f)
        cam, probs=grad_cam(model, t)
        rgb=t.numpy()[0]
        overlay=overlay_cam(rgb, cam)
        ref=pick_reference_normal()
        ref_b64=encode_png_uint8(ref) if ref is not None else None
        uploaded_b64=encode_png_uint8(rgb)
        out={
            "pred_label": CLASS_NAMES[int(np.argmax(probs))],
            "probs": {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))},
            "overlay_b64": overlay,
            "uploaded_b64": uploaded_b64,
            "reference_normal_b64": ref_b64
        }
        return jsonify(out), 200
    except Exception as e:
        return jsonify({"error":str(e)}), 500

if __name__=="__main__":
    app.run(host="127.0.0.1", port=8000, debug=False)
