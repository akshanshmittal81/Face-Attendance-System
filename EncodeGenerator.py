"""
EncodeGenerator.py  —  Face Attendance System
Generates face encodings using MediaPipe (new API) + OpenCV DNN (OpenFace)
"""

import os, sys, pickle, json, time, warnings, urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ── Firebase ────────────────────────────────────────────────────────────────
try:
    import firebase_admin
    from firebase_admin import credentials, db
    _cred = credentials.Certificate("serviceAccountKey.json")
    firebase_admin.initialize_app(_cred, {
        "databaseURL": json.load(open("serviceAccountKey.json"))
                         .get("databaseURL", "")
    })
    print("✅  Firebase connected.")
    FIREBASE_OK = True
except Exception as e:
    print(f"⚠️  Firebase not connected: {e}")
    FIREBASE_OK = False

# ── Model setup ─────────────────────────────────────────────────────────────
MODEL_DIR  = Path("models")
MODEL_DIR.mkdir(exist_ok=True)
MODEL_PATH = MODEL_DIR / "openface.nn4.small2.v1.t7"

MODEL_URLS = [
    "https://github.com/pyannote/pyannote-data/raw/master/openface.nn4.small2.v1.t7",
    "https://storage.cmusatyalab.org/openface-models/nn4.small2.v1.t7",
]

def download_model():
    for url in MODEL_URLS:
        try:
            print(f"📥  Downloading face model from:\n    {url}")
            urllib.request.urlretrieve(url, MODEL_PATH)
            if MODEL_PATH.stat().st_size > 1_000_000:
                print("✅  Model downloaded.")
                return True
            MODEL_PATH.unlink(missing_ok=True)
        except Exception as e:
            print(f"    ❌  Failed: {e}")
    return False

if not MODEL_PATH.exists() or MODEL_PATH.stat().st_size < 1_000_000:
    if not download_model():
        print("❌  Could not download model. Place openface.nn4.small2.v1.t7 in models/")
        sys.exit(1)

print("📌  Loading face embedding model...")
net = cv2.dnn.readNetFromTorch(str(MODEL_PATH))
print("✅  Embedding model loaded.")

# ── MediaPipe face detection (new task-based API) ───────────────────────────
try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    # Download BlazeFace model if needed
    BLAZEFACE_PATH = MODEL_DIR / "blaze_face_short_range.tflite"
    if not BLAZEFACE_PATH.exists():
        print("📥  Downloading BlazeFace model...")
        urllib.request.urlretrieve(
            "https://storage.googleapis.com/mediapipe-models/face_detector/"
            "blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
            BLAZEFACE_PATH
        )
        print("✅  BlazeFace model downloaded.")

    _base_options = mp_python.BaseOptions(model_asset_path=str(BLAZEFACE_PATH))
    _options      = mp_vision.FaceDetectorOptions(base_options=_base_options,
                                                   min_detection_confidence=0.5)
    _detector     = mp_vision.FaceDetector.create_from_options(_options)
    USE_NEW_API   = True
    print("✅  MediaPipe new API loaded.")

except Exception as e:
    print(f"⚠️  New MediaPipe API failed ({e}), trying legacy...")
    USE_NEW_API = False
    try:
        import mediapipe as mp
        _mp_fd   = mp.solutions.face_detection
        _fd_obj  = _mp_fd.FaceDetection(model_selection=0, min_detection_confidence=0.5)
        USE_LEGACY = True
        print("✅  MediaPipe legacy API loaded.")
    except Exception as e2:
        print(f"❌  MediaPipe completely failed: {e2}")
        sys.exit(1)

# ── Face detection helpers ───────────────────────────────────────────────────
def detect_faces_new(bgr_img):
    """Returns list of (x, y, w, h) using new MediaPipe Tasks API."""
    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = _detector.detect(mp_img)
    h, w   = bgr_img.shape[:2]
    boxes  = []
    for det in result.detections:
        bb = det.bounding_box
        boxes.append((bb.origin_x, bb.origin_y, bb.width, bb.height))
    return boxes

def detect_faces_legacy(bgr_img):
    """Returns list of (x, y, w, h) using old mediapipe.solutions API."""
    rgb    = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    result = _fd_obj.process(rgb)
    h, w   = bgr_img.shape[:2]
    boxes  = []
    if result.detections:
        for det in result.detections:
            bb  = det.location_data.relative_bounding_box
            x   = max(0, int(bb.xmin * w))
            y   = max(0, int(bb.ymin * h))
            bw  = int(bb.width  * w)
            bh  = int(bb.height * h)
            boxes.append((x, y, bw, bh))
    return boxes

detect_faces = detect_faces_new if USE_NEW_API else detect_faces_legacy

# ── Embedding helper ─────────────────────────────────────────────────────────
def get_embedding(bgr_img, box):
    x, y, w, h = box
    # Add 20% padding
    pad_x = int(w * 0.2); pad_y = int(h * 0.2)
    x1 = max(0, x - pad_x); y1 = max(0, y - pad_y)
    x2 = min(bgr_img.shape[1], x + w + pad_x)
    y2 = min(bgr_img.shape[0], y + h + pad_y)
    face = bgr_img[y1:y2, x1:x2]
    if face.size == 0:
        return None
    blob = cv2.dnn.blobFromImage(face, 1.0/255, (96, 96),
                                  (0, 0, 0), swapRB=True, crop=False)
    net.setInput(blob)
    emb = net.forward()
    return emb.flatten()

# ── Per-image worker ─────────────────────────────────────────────────────────
IMAGES_DIR = Path("Images")
IMAGES_DIR.mkdir(exist_ok=True)

SUPPORTED = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def process_one(img_path: Path):
    sid = img_path.stem
    try:
        pil = Image.open(img_path).convert("RGB")
        bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    except Exception as e:
        return sid, None, f"load error: {e}"

    try:
        boxes = detect_faces(bgr)
    except Exception as e:
        return sid, None, f"detect error: {e}"

    if not boxes:
        return sid, None, "no face detected"

    # Pick largest face
    box     = max(boxes, key=lambda b: b[2] * b[3])
    emb     = get_embedding(bgr, box)
    if emb is None:
        return sid, None, "embedding crop failed"

    return sid, emb, None

# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    files = [p for p in IMAGES_DIR.iterdir() if p.suffix.lower() in SUPPORTED]
    if not files:
        print("❌  No images found in Images/ folder.")
        sys.exit(1)

    print(f"📂  Found {len(files)} image file(s) in 'Images/'")

    # Duplicate student ID check
    stems = [p.stem for p in files]
    dupes = {s for s in stems if stems.count(s) > 1}
    if dupes:
        print(f"⚠️  Duplicate student IDs detected: {dupes}")

    encodings = {}
    skipped   = {}
    t0        = time.time()

    print("📌  Encoding faces …")
    with ThreadPoolExecutor(max_workers=4) as ex:
        futures = {ex.submit(process_one, f): f for f in files}
        for fut in tqdm(as_completed(futures), total=len(files), unit="img"):
            sid, emb, err = fut.result()
            if emb is not None:
                encodings[sid] = emb
            else:
                skipped[sid] = err

    elapsed = time.time() - t0
    print("\n" + "─" * 50)
    print(f"  ✅  Successfully encoded : {len(encodings)}")
    print(f"  ❌  Skipped / errors     : {len(skipped)}")
    for sid, reason in skipped.items():
        print(f"       • {sid:<35} [{reason}]")
    print("─" * 50)

    if not encodings:
        print("\n❌  No valid encodings produced. Check your Images folder.")
        return

    # Save encodings
    with open("encodeFile.p", "wb") as f:
        pickle.dump(encodings, f)
    print(f"\n✅  encodeFile.p saved  ({len(encodings)} students)")

    # Save report
    report = {
        "total_images"  : len(files),
        "encoded"       : len(encodings),
        "skipped"       : len(skipped),
        "skipped_detail": skipped,
        "elapsed_sec"   : round(elapsed, 2),
        "students"      : list(encodings.keys()),
    }
    with open("encode_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print("📊  encode_report.json saved")

    # Push student list to Firebase
    if FIREBASE_OK and encodings:
        try:
            ref = db.reference("Students")
            for sid in encodings:
                if not ref.child(sid).get():
                    ref.child(sid).set({
                        "name"           : sid,
                        "total_attendance": 0,
                        "standing"       : "Active",
                        "year"           : "N/A",
                    })
            print("🔥  Firebase updated with new students.")
        except Exception as e:
            print(f"⚠️  Firebase update failed: {e}")

if __name__ == "__main__":
    main()