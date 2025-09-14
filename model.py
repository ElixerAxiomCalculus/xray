import os, random, numpy as np, tensorflow as tf, matplotlib.pyplot as plt
from PIL import Image
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

seed=42
random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)

DATA_DIR="data"
IMG_SIZE=160
BATCH=16
EPOCHS=8
CLASS_NAMES=["NORMAL","BACTERIAL","VIRAL"]
CLASS_TO_ID={c:i for i,c in enumerate(CLASS_NAMES)}
ID_TO_CLASS={i:c for c,i in CLASS_TO_ID.items()}
TRAIN_FRACTION=1.0
MAX_STEPS_PER_EPOCH=None

def infer_label_from_path(p):
    n=os.path.basename(p).lower()
    if "normal" in p.lower(): return "NORMAL"
    if "pneumonia" in p.lower():
        if "bacteria" in n: return "BACTERIAL"
        if "virus" in n or "viral" in n: return "VIRAL"
    return None

def list_split(split):
    root=os.path.join(DATA_DIR,split)
    items=[]
    for r,_,files in os.walk(root):
        for f in files:
            lf=f.lower()
            if lf.endswith((".jpg",".jpeg",".png",".bmp")):
                p=os.path.join(r,f)
                lb=infer_label_from_path(p)
                if lb is not None:
                    items.append((p, CLASS_TO_ID[lb]))
    return items

def maybe_stratify_val(train_items, val_items, k=3, take_per_class=48):
    vc=[0]*k
    for _,y in val_items: vc[y]+=1
    if min(vc)>0: return train_items, val_items
    buckets={i:[] for i in range(k)}
    for p,y in train_items: buckets[y].append((p,y))
    new_val=[]; new_train=[]
    for c in range(k):
        random.shuffle(buckets[c])
        t=min(take_per_class, max(1, len(buckets[c])//14))
        new_val+=buckets[c][:t]
        new_train+=buckets[c][t:]
    return new_train, new_val

def decode_img(path):
    x=tf.io.read_file(path)
    x=tf.io.decode_image(x, channels=1, expand_animations=False)
    x=tf.image.grayscale_to_rgb(x)
    return x

def random_zoom_crop(img, min_zoom=0.95):
    h=tf.shape(img)[0]; w=tf.shape(img)[1]
    z=tf.random.uniform([], min_zoom, 1.0)
    nh=tf.cast(tf.cast(h,tf.float32)*z, tf.int32)
    nw=tf.cast(tf.cast(w,tf.float32)*z, tf.int32)
    img=tf.image.random_crop(img, size=[nh,nw,3])
    img=tf.image.resize(img,[IMG_SIZE,IMG_SIZE])
    return img

def preprocess(x, y, train=True):
    x=tf.image.resize(x,[IMG_SIZE,IMG_SIZE])
    x=tf.image.convert_image_dtype(x, tf.float32)
    if train:
        x=tf.image.random_flip_left_right(x, seed=seed)
        x=tf.image.random_contrast(x,0.9,1.1)
        x=random_zoom_crop(x,0.95)
    y=tf.one_hot(y, len(CLASS_NAMES))
    return x,y

def ds_from_items(items, train):
    if train and TRAIN_FRACTION<1.0:
        n=int(len(items)*TRAIN_FRACTION)
        items=random.sample(items, max(1,n))
    paths=[p for p,_ in items]
    labels=[y for _,y in items]
    ds=tf.data.Dataset.from_tensor_slices((paths, labels))
    if train: ds=ds.shuffle(min(4096, len(paths)), seed=seed)
    ds=ds.map(lambda p,y:(decode_img(p),y), num_parallel_calls=tf.data.AUTOTUNE)
    ds=ds.map(lambda x,y:preprocess(x,y,train=train), num_parallel_calls=tf.data.AUTOTUNE)
    if not train: ds=ds.cache()
    ds=ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)
    return ds

def dws_block(x, f, s=1):
    x=layers.SeparableConv2D(f,3,strides=s,padding="same",use_bias=False)(x)
    x=layers.BatchNormalization()(x)
    x=layers.Activation("relu")(x)
    x=layers.SeparableConv2D(f,3,strides=1,padding="same",use_bias=False)(x)
    x=layers.BatchNormalization()(x)
    x=layers.Activation("relu")(x)
    return x

def build_model(img_size, num_classes):
    inp=keras.Input((img_size,img_size,3))
    x=layers.Conv2D(16,3,strides=1,padding="same",use_bias=False)(inp)
    x=layers.BatchNormalization()(x)
    x=layers.Activation("relu")(x)
    x=dws_block(x,32,1)
    x=layers.MaxPooling2D(2)(x)
    x=dws_block(x,64,1)
    x=layers.MaxPooling2D(2)(x)
    x=dws_block(x,96,1)
    x=layers.MaxPooling2D(2)(x)
    x=dws_block(x,128,1)
    x=layers.GlobalAveragePooling2D()(x)
    x=layers.Dense(128,activation="relu")(x)
    x=layers.Dropout(0.25)(x)
    out=layers.Dense(num_classes,activation="softmax")(x)
    return keras.Model(inp,out)

def compute_class_weights(items, k=3):
    cnt=[0]*k
    for _,y in items: cnt[y]+=1
    tot=sum(cnt)
    w=[tot/(k*max(1,c)) for c in cnt]
    return {i:w[i] for i in range(k)}, dict(zip(CLASS_NAMES,cnt))

def batch_predict(model, ds):
    y_true=[]; y_prob=[]
    for x,y in ds:
        p=model.predict(x, verbose=0)
        y_prob.append(p); y_true.append(y.numpy())
    y_prob=np.concatenate(y_prob,0)
    y_true=np.concatenate(y_true,0)
    y_pred=np.argmax(y_prob,1)
    y_true_idx=np.argmax(y_true,1)
    return y_true_idx, y_pred, y_prob, y_true

def _iter_layers(m):
    for l in getattr(m,"layers", []):
        yield l
        if isinstance(l, tf.keras.Model):
            for s in _iter_layers(l):
                yield s

def _find_last_conv(model):
    last=None
    for l in _iter_layers(model):
        try:
            if len(l.output.shape)==4:
                last=l
        except:
            pass
    return last

def grad_cam_single(model, img_tensor, target_class=None, last_conv=None):
    if last_conv is None:
        lc=_find_last_conv(model)
        if lc is None: raise RuntimeError("no conv layer found")
        last_conv=lc.name
    grad_model=tf.keras.Model(model.input,[model.get_layer(last_conv).output, model.output])
    with tf.GradientTape() as tape:
        conv, preds=grad_model(tf.expand_dims(img_tensor,0))
        if target_class is None:
            target_class=tf.argmax(preds[0])
        loss=preds[:, target_class]
    grads=tape.gradient(loss, conv)[0]
    weights=tf.reduce_mean(grads, axis=(0,1,2))
    cam=tf.reduce_sum(weights*conv[0], axis=-1)
    cam=tf.maximum(cam,0)
    cam=cam/(tf.reduce_max(cam)+1e-9)
    cam=tf.image.resize(tf.expand_dims(cam,-1), [IMG_SIZE,IMG_SIZE]).numpy()[:,:,0]
    return cam

def save_cam_grid(model, sample_paths, out_path="cam_grid.png"):
    cols=len(sample_paths); rows=2
    plt.figure(figsize=(3*cols,6))
    for i,p in enumerate(sample_paths):
        raw=decode_img(p).numpy()
        img=tf.image.resize(raw,[IMG_SIZE,IMG_SIZE])/255.0
        prob=model.predict(tf.expand_dims(img,0), verbose=0)[0]
        idx=int(np.argmax(prob))
        cam=grad_cam_single(model, img, idx)
        ax1=plt.subplot(rows, cols, i+1)
        ax1.imshow(img.numpy()); ax1.axis("off"); ax1.set_title(f"{ID_TO_CLASS[idx]} {prob[idx]:.2f}")
        ax2=plt.subplot(rows, cols, i+1+cols)
        ax2.imshow(img.numpy(), alpha=0.6)
        ax2.imshow(cam, cmap="jet", alpha=0.4)
        ax2.axis("off")
    plt.tight_layout(); plt.savefig(out_path, dpi=200); plt.close()

def main():
    train_items=list_split("train")
    val_items=list_split("val")
    test_items=list_split("test")
    train_items,val_items=maybe_stratify_val(train_items,val_items,k=3,take_per_class=48)
    class_weights,train_counts=compute_class_weights(train_items,3)
    val_counts=compute_class_weights(val_items,3)[1]
    test_counts=compute_class_weights(test_items,3)[1]
    print({"train":train_counts,"val":val_counts,"test":test_counts})
    train_ds=ds_from_items(train_items, True)
    val_ds=ds_from_items(val_items, False)
    test_ds=ds_from_items(test_items, False)
    model=build_model(IMG_SIZE, len(CLASS_NAMES))
    opt=keras.optimizers.Adam(learning_rate=3e-4)
    model.compile(optimizer=opt, loss="categorical_crossentropy", metrics=[keras.metrics.CategoricalAccuracy(name="accuracy")])
    ckpt=keras.callbacks.ModelCheckpoint("best.keras", monitor="val_accuracy", save_best_only=True, mode="max")
    rlrop=keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.4, patience=1, min_lr=1e-6)
    es=keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True)
    steps=None
    if MAX_STEPS_PER_EPOCH is not None:
        steps=MAX_STEPS_PER_EPOCH
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, class_weight=class_weights, callbacks=[ckpt, rlrop, es], verbose=1, steps_per_epoch=steps)
    y_true_idx, y_pred, y_prob, y_true_1h = batch_predict(model, test_ds)
    print(classification_report(y_true_idx, y_pred, target_names=CLASS_NAMES, digits=4))
    print(confusion_matrix(y_true_idx,y_pred))
    try:
        print("macro_auroc:", roc_auc_score(y_true_1h, y_prob, multi_class="ovr", average="macro"))
    except Exception as e:
        print("auroc_error:", e)
    pneu_idx=[CLASS_TO_ID["BACTERIAL"], CLASS_TO_ID["VIRAL"]]
    y_true_bin=(y_true_idx!=CLASS_TO_ID["NORMAL"]).astype(int)
    y_prob_pneu=y_prob[:,pneu_idx[0]]+y_prob[:,pneu_idx[1]]
    y_pred_bin=(y_prob_pneu>=0.5).astype(int)
    print(classification_report(y_true_bin, y_pred_bin, target_names=["NORMAL","PNEUMONIA"], digits=4))
    print(confusion_matrix(y_true_bin,y_pred_bin))
    sample=[p for p,_ in test_items[:6]]
    if len(sample)>0:
        save_cam_grid(model, sample, out_path="cam_grid.png")
    model.save("final_model.keras")

if __name__=="__main__":
    main()
