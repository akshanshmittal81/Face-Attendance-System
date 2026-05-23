# 🎓 Face Attendance System — Pro Edition

Real-time face-recognition attendance tracker using a webcam, `face_recognition`, MediaPipe, and optional Firebase Firestore.

---

## ✨ Features

| Feature | Description |
|---|---|
| **Dual detection** | MediaPipe (fast) with HOG fallback |
| **Confidence score** | Live match % shown on bounding box |
| **Audio beep** | Sound alert on every new attendance mark |
| **Daily duplicate guard** | Local + Firestore check — no double-entries |
| **Structured CSV** | Separate `date`, `time`, `confidence` columns |
| **Live HUD** | FPS counter, date/time, total marked today |
| **Parallel encoding** | Multi-threaded face encoding (faster setup) |
| **Encode report** | JSON summary after each encoding run |
| **Press `s`** | In-terminal attendance summary without quitting |

---

## 📁 Project Structure

```
Face_Attendance/
├── Images/                  ← Put student photos here (filename = student ID)
│   ├── 2021CS001.jpg
│   ├── 2021CS002.png
│   └── ...
├── EncodeGenerator.py       ← Run once to build face encodings
├── Face_Recognition.py      ← Run daily for live attendance
├── encodeFile.p             ← Auto-generated pickle of encodings
├── attendance.csv           ← Auto-generated attendance log
├── encode_report.json       ← Auto-generated encoding summary
├── serviceAccountKey.json   ← Firebase credentials (keep SECRET, never commit)
└── requirements.txt
```

---

## ⚙️ Setup

### 1. Install dependencies

```bash
pip install opencv-python face_recognition mediapipe tqdm firebase-admin
```

> **Windows users** — install dlib via the provided `.whl` before `face_recognition`:
> ```bash
> pip install dlib-19.24.1-cp310-cp310-win_amd64.whl
> pip install face_recognition
> ```

### 2. Add student photos

- Place one clear, front-facing photo per student in the `Images/` folder.
- Name each file as the **student ID** (e.g. `2021CS001.jpg`).
- Supported formats: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`, `.tiff`

### 3. Generate encodings

```bash
python EncodeGenerator.py
```

This creates `encodeFile.p` and `encode_report.json`.

### 4. Run attendance

```bash
python Face_Recognition.py
```

| Key | Action |
|-----|--------|
| `q` | Quit |
| `s` | Print today's summary in terminal |

---

## 🔥 Firebase (Optional)

1. Go to **Firebase Console → Project Settings → Service Accounts**
2. Click **Generate new private key** → save as `serviceAccountKey.json`
3. **⚠️ Never commit this file to Git** — add it to `.gitignore`

When configured, attendance records are synced to Firestore in real time.

---

## ⚙️ Configuration

All tunable parameters are at the top of each script:

**`Face_Recognition.py`**

```python
FACE_DISTANCE_THRESHOLD = 0.45   # Lower = stricter matching
COOLDOWN_SEC            = 10     # Seconds between re-processing same face
FRAME_SCALE             = 0.5    # Detection downscale (0.25–1.0)
BEEP_ON_MARK            = True   # Audio alert on mark
SHOW_CONFIDENCE         = True   # Show match % on screen
```

**`EncodeGenerator.py`**

```python
FACE_DETECTION_MODEL = "hog"    # "hog" (CPU) or "cnn" (GPU)
USE_PARALLEL         = True     # Parallel encoding threads
MAX_WORKERS          = 4        # Thread count
```

---

## 📊 Attendance CSV Format

```
student_id, date,       time,     method,  confidence
2021CS001,  2024-09-01, 09:03:12, webcam,  94%
2021CS002,  2024-09-01, 09:04:55, webcam,  91%
```

---

## 🔒 Security Notes

- Never commit `serviceAccountKey.json` to any repository.
- Add it to `.gitignore` immediately.
- Rotate the key from Firebase Console if it has been exposed.

---

## 🛠️ Troubleshooting

| Problem | Fix |
|---------|-----|
| `encodeFile.p not found` | Run `EncodeGenerator.py` first |
| `No face detected` in encoding | Use a clear, well-lit, front-facing photo |
| Low FPS | Increase `FRAME_SKIP` or reduce `FRAME_SCALE` |
| Wrong matches | Lower `FACE_DISTANCE_THRESHOLD` (e.g. `0.40`) |
| Firebase errors | Check `serviceAccountKey.json` path and permissions |
