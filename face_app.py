import cv2
import numpy as np
import streamlit as st
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps

MATCH_THRESHOLD = 0.363  # SFace cosine similarity threshold from OpenCV


@st.cache_resource
def load_yunet():
    path = hf_hub_download("opencv/face_detection_yunet",
                           "face_detection_yunet_2023mar.onnx")
    return cv2.FaceDetectorYN.create(path, "", (320, 320), 0.6)


@st.cache_resource
def load_sface():
    path = hf_hub_download("opencv/face_recognition_sface",
                           "face_recognition_sface_2021dec.onnx")
    return cv2.FaceRecognizerSF.create(path, "")


@st.cache_resource
def load_mediapipe():
    import mediapipe as mp
    path = hf_hub_download(
        "litert-community/MediaPipe-FaceDetector-BlazeFace-Short-Range",
        "blaze_face_short_range.tflite")
    options = mp.tasks.vision.FaceDetectorOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=path))
    return mp.tasks.vision.FaceDetector.create_from_options(options)


@st.cache_resource
def load_yolo():
    from ultralytics import YOLO
    return YOLO(hf_hub_download("arnabdhar/YOLOv8-Face-Detection", "model.pt"))


def read_image(file):
    image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    image.thumbnail((1280, 1280))
    return np.array(image)


def yunet_faces(image):
    detector = load_yunet()
    detector.setInputSize((image.shape[1], image.shape[0]))
    _, faces = detector.detect(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    return [] if faces is None else list(faces)


def detect_boxes(image, method):
    """Return face boxes as (x1, y1, x2, y2) using the chosen detector."""
    if method == "MediaPipe":
        import mediapipe as mp
        result = load_mediapipe().detect(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=image.copy()))
        raw = [(b.origin_x, b.origin_y, b.origin_x + b.width, b.origin_y + b.height)
               for b in (d.bounding_box for d in result.detections)]
    elif method == "YOLO":
        result = load_yolo().predict(image[..., ::-1].copy(), conf=0.4,
                                     verbose=False)[0]
        raw = [b.xyxy[0].tolist() for b in result.boxes]
    else:
        raw = [(f[0], f[1], f[0] + f[2], f[1] + f[3]) for f in yunet_faces(image)]

    height, width = image.shape[:2]
    boxes = [(max(int(a), 0), max(int(b), 0), min(int(c), width), min(int(d), height))
             for a, b, c, d in raw]
    return [b for b in boxes if b[2] > b[0] and b[3] > b[1]]


def face_feature(image, box):
    """Find landmarks around the box, align the face and compute its embedding."""
    x1, y1, x2, y2 = box
    pad_x, pad_y = (x2 - x1) // 3, (y2 - y1) // 3
    crop = image[max(y1 - pad_y, 0):y2 + pad_y, max(x1 - pad_x, 0):x2 + pad_x]
    # SFace needs eye, nose and mouth points, which YuNet provides
    scale = 320 / max(crop.shape[:2])
    crop = cv2.resize(crop, None, fx=scale, fy=scale)
    faces = yunet_faces(crop)
    if not faces:
        return None
    face = max(faces, key=lambda f: f[2] * f[3])
    sface = load_sface()
    aligned = sface.alignCrop(cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), face)
    return sface.feature(aligned).copy()


st.set_page_config(page_title="Face Recognition", page_icon="🙂")
st.title("🙂 Face Recognition")
method = st.sidebar.radio("Face detector", ["MediaPipe", "YOLO", "YuNet"])
source = st.sidebar.radio("Input", ["Upload image", "Camera"])
if method == "MediaPipe":
    st.sidebar.caption("This MediaPipe model is meant for close-up faces.")

st.subheader("1. Add known people")
refs = st.file_uploader("One clear photo per person. The file name is the name.",
                        type=["jpg", "jpeg", "png"], accept_multiple_files=True)
known = []
for ref in refs or []:
    photo = read_image(ref)
    boxes = detect_boxes(photo, method)
    feature = face_feature(photo, boxes[0]) if len(boxes) == 1 else None
    if feature is None:
        st.warning(f"{ref.name}: use a clear photo with exactly one face.")
        continue
    known.append((ref.name.rsplit(".", 1)[0], feature))

st.subheader("2. Image to recognize")
if source == "Upload image":
    file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
else:
    file = st.camera_input("Take a photo")

if file:
    image = read_image(file)
    output, rows = image.copy(), []
    for number, box in enumerate(detect_boxes(image, method), 1):
        feature = face_feature(image, box)
        name, score = "Unknown", None
        if feature is None:
            name = "Face not clear"
        elif known:
            score, best = max(
                (load_sface().match(feature, f, cv2.FaceRecognizerSF_FR_COSINE), n)
                for n, f in known)
            score = round(float(score), 2)
            if score >= MATCH_THRESHOLD:
                name = best
        color = (0, 200, 0) if score is not None and score >= MATCH_THRESHOLD else (128, 128, 128)
        cv2.rectangle(output, box[:2], box[2:], color, 3)
        # cv2.putText cannot draw Arabic, so names go in the table
        cv2.putText(output, f"#{number}", (box[0], max(box[1] - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        rows.append({"Face": number, "Name": name, "Similarity": score})

    st.image(output)
    if rows:
        st.table(rows)
    else:
        st.warning("No faces found. Try another image or detector.")
