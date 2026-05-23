"""
Face_Recognition.py  —  Face Attendance System
Real-time attendance marking using MediaPipe + OpenCV DNN (OpenFace)
"""

import os, sys, pickle, json, csv, time, warnings, datetime, urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

warnings.filterwarnings("ignore")

# ── Firebase ────────────────────────────────────────────────────────────────
try:
    import firebase_admin
    from firebase_admin import credentials, db
    if not firebase_admin._apps:
        _cred = credentials.Certificate("serviceAccountKey.json")
        firebase_admin.initialize_app(_cred, {
            "databaseURL": json.load(open("serviceAccountKey.json"))
                             .get("databaseURL", "")
        })
    FIREBASE_OK = True
except Exception as e:
    print(f"⚠️  Firebase not connected: {e}")
    FIREBASE_OK = False

# ── Load encodings ───────────────────────────────────────────────────────────
ENCODE_FILE = Path("encodeFile.p")
if not ENCODE_FILE.exists():
    print("❌  encodeFile.p not found. Run EncodeGenerator.py first.")
    sys.exit(1)

with open(ENCODE_FILE, "rb") as f:
    encodings_db = pickle.load(f)

student_ids  = list(encodings_db.keys())
known_embs   = np.array(list(encodings_db.values()))
print(f"✅  Loaded {len(student_ids)} student(s) from encodeFile.p")

# ── Model setup ─────────────────────────────────────────────────────────────
MODEL_DIR  = Path("models")
MODEL_PATH = MODEL_DIR / "openface.nn4.small2.v1.t7"

if not MODEL_PATH.exists():
    print("❌  Model not found. Run EncodeGenerator.py first to download it.")
    sys.exit(1)

net = cv2.dnn.readNetFromTorch(str(MODEL_PATH))
print("✅  Embedding model loaded.")

# ── MediaPipe face detection ─────────────────────────────────────────────────
USE_NEW_API = False
try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    BLAZEFACE_PATH = MODEL_DIR / "blaze_face_short_range.tflite"
    if not BLAZEFACE_PATH.exists():
        print("📥  Downloading BlazeFace model...")
        urllib.request.urlretrieve(
            "https://storage.googleapis.com/mediapipe-models/face_detector/"
            "blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
            BLAZEFACE_PATH
        )

    _base_options = mp_python.BaseOptions(model_asset_path=str(BLAZEFACE_PATH))
    _options      = mp_vision.FaceDetectorOptions(base_options=_base_options,
                                                   min_detection_confidence=0.5)
    _detector     = mp_vision.FaceDetector.create_from_options(_options)
    USE_NEW_API   = True
    print("✅  MediaPipe new API loaded.")
except Exception as e:
    print(f"⚠️  New API failed ({e}), trying legacy...")
    try:
        _mp_fd   = mp.solutions.face_detection
        _fd_obj  = _mp_fd.FaceDetection(model_selection=0, min_detection_confidence=0.5)
        print("✅  MediaPipe legacy API loaded.")
    except Exception as e2:
        print(f"❌  MediaPipe failed: {e2}")
        sys.exit(1)

def detect_faces(bgr_img):
    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    if USE_NEW_API:
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = _detector.detect(mp_img)
        return [(d.bounding_box.origin_x, d.bounding_box.origin_y,
                 d.bounding_box.width,    d.bounding_box.height)
                for d in result.detections]
    else:
        result = _fd_obj.process(rgb)
        h, w   = bgr_img.shape[:2]
        boxes  = []
        if result.detections:
            for det in result.detections:
                bb = det.location_data.relative_bounding_box
                boxes.append((max(0, int(bb.xmin*w)), max(0, int(bb.ymin*h)),
                               int(bb.width*w),        int(bb.height*h)))
        return boxes

def get_embedding(bgr_img, box):
    x, y, w, h = box
    pad_x = int(w * 0.2); pad_y = int(h * 0.2)
    x1 = max(0, x - pad_x); y1 = max(0, y - pad_y)
    x2 = min(bgr_img.shape[1], x + w + pad_x)
    y2 = min(bgr_img.shape[0], y + h + pad_y)
    face = bgr_img[y1:y2, x1:x2]
    if face.size == 0:
        return None
    blob = cv2.dnn.blobFromImage(face, 1.0/255, (96,96), (0,0,0), swapRB=True, crop=False)
    net.setInput(blob)
    return net.forward().flatten()

def cosine_similarity(a, b):
    na = np.linalg.norm(a); nb = np.linalg.norm(b)
    if na == 0 or nb == 0: return 0.0
    return float(np.dot(a, b) / (na * nb))

def find_match(emb, threshold=0.6):
    if len(known_embs) == 0:
        return None, 0.0
    sims = [cosine_similarity(emb, ke) for ke in known_embs]
    idx  = int(np.argmax(sims))
    conf = sims[idx]
    if conf >= threshold:
        return student_ids[idx], conf
    return None, conf

# ── Attendance CSV ───────────────────────────────────────────────────────────
CSV_FILE = Path("attendance.csv")
if not CSV_FILE.exists():
    with open(CSV_FILE, "w", newline="") as f:
        csv.writer(f).writerow(["student_id","name","date","time","method","confidence"])

def already_marked_today(sid):
    today = datetime.date.today().isoformat()
    try:
        with open(CSV_FILE, "r") as f:
            for row in csv.DictReader(f):
                if row.get("student_id") == sid and row.get("date") == today:
                    return True
    except Exception:
        pass
    return False

def mark_attendance(sid, conf):
    now   = datetime.datetime.now()
    today = now.date().isoformat()
    tstr  = now.strftime("%H:%M:%S")

    # CSV
    with open(CSV_FILE, "a", newline="") as f:
        csv.writer(f).writerow([sid, sid, today, tstr, "face", f"{conf:.2f}"])

    # Firebase
    if FIREBASE_OK:
        try:
            ref  = db.reference(f"Students/{sid}")
            data = ref.get() or {}
            ref.update({
                "last_attendance_time": f"{today} {tstr}",
                "total_attendance"    : data.get("total_attendance", 0) + 1,
            })
        except Exception as e:
            print(f"⚠️  Firebase update failed: {e}")

    return today, tstr

# ── Sound alert ──────────────────────────────────────────────────────────────
def beep():
    try:
        import winsound
        winsound.Beep(1000, 200)
    except Exception:
        try:
            import sounddevice as sd
            t = np.linspace(0, 0.2, int(44100*0.2))
            sd.play(0.3 * np.sin(2*np.pi*1000*t), 44100)
        except Exception:
            pass

# ── Main loop ────────────────────────────────────────────────────────────────
THRESHOLD    = 0.60   # Cosine similarity threshold
marked_today = set()
fps_counter  = 0
fps_val      = 0.0
fps_time     = time.time()
PROCESS_EVERY = 2     # Process every N frames for speed

def main():
    global fps_val, fps_counter, fps_time, marked_today

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        print("❌  Cannot open webcam.")
        sys.exit(1)

    print("\n🎥  Webcam started.")
    print("    Press  s  → today's summary")
    print("    Press  q  → quit\n")

    frame_count = 0
    boxes_cache = []
    labels_cache = []

    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️  Frame capture failed.")
            break

        frame_count += 1

        # FPS
        fps_counter += 1
        if time.time() - fps_time >= 1.0:
            fps_val     = fps_counter / (time.time() - fps_time)
            fps_counter = 0
            fps_time    = time.time()

        # Process every N frames
        if frame_count % PROCESS_EVERY == 0:
            try:
                boxes        = detect_faces(frame)
                boxes_cache  = boxes
                labels_cache = []

                for box in boxes:
                    emb = get_embedding(frame, box)
                    if emb is None:
                        labels_cache.append(("Unknown", 0.0, False))
                        continue

                    sid, conf = find_match(emb, THRESHOLD)
                    new_mark  = False

                    if sid and sid not in marked_today and not already_marked_today(sid):
                        date, tstr = mark_attendance(sid, conf)
                        marked_today.add(sid)
                        new_mark = True
                        beep()
                        print(f"  ✅  Marked: {sid}  ({conf*100:.1f}%)  at {tstr}")

                    labels_cache.append((sid or "Unknown", conf, new_mark))
            except Exception as e:
                print(f"⚠️  Detection error: {e}")

        # Draw boxes
        for i, box in enumerate(boxes_cache):
            x, y, w, h = box
            label, conf, new_mark = labels_cache[i] if i < len(labels_cache) else ("?", 0, False)

            color  = (0, 255, 0) if label != "Unknown" else (0, 0, 255)
            if new_mark: color = (0, 255, 255)

            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            conf_text = f"{label}  {conf*100:.0f}%"
            cv2.putText(frame, conf_text, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # HUD
        now_str = datetime.datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
        cv2.putText(frame, f"FPS: {fps_val:.1f}",              (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 2)
        cv2.putText(frame, f"Marked today: {len(marked_today)}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 2)
        cv2.putText(frame, now_str,                              (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180,180,180), 1)
        cv2.putText(frame, "s=summary  q=quit",                 (10, frame.shape[0]-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150,150,150), 1)

        cv2.imshow("Face Attendance System", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            print("\n── Today's Summary ──────────────────")
            today = datetime.date.today().isoformat()
            try:
                with open(CSV_FILE, "r") as f:
                    rows = [r for r in csv.DictReader(f) if r.get("date") == today]
                print(f"  Total present : {len(rows)}")
                for r in rows:
                    print(f"    {r['student_id']:<20} {r['time']}  ({float(r.get('confidence',0))*100:.0f}%)")
            except Exception as e:
                print(f"  Error reading CSV: {e}")
            print("─────────────────────────────────────\n")

    cap.release()
    cv2.destroyAllWindows()
    print("✅  System closed.")

if __name__ == "__main__":
    main()