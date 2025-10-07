# recognize.py
# Usage: python recognize.py
# Press 'q' to quit

import cv2
import sqlite3
from datetime import datetime
import os

CASCADE_PATH = "haarcascade_frontalface_default.xml"
DB_PATH = "FaceBase.db"
TRAINER_PATH = "trainer.yml"

def ensure_db():
    # ensures tables exist (safe to call multiple times)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute('''
    CREATE TABLE IF NOT EXISTS Peoples (
        ID INTEGER PRIMARY KEY,
        Name TEXT NOT NULL,
        Age INTEGER,
        Gender TEXT,
        RegisteredOn TEXT
    )''')
    cur.execute('''
    CREATE TABLE IF NOT EXISTS Attendance (
        ID INTEGER PRIMARY KEY,
        LastSeen TEXT,
        Count INTEGER DEFAULT 0
    )''')
    conn.commit()
    conn.close()

def get_name_by_id(person_id):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT Name FROM Peoples WHERE ID=?", (person_id,))
    row = cur.fetchone()
    conn.close()
    return row[0] if row else "Unknown"

def update_attendance(person_id):
    now = datetime.utcnow().isoformat()
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT Count FROM Attendance WHERE ID=?", (person_id,))
    row = cur.fetchone()
    if row is None:
        cur.execute("INSERT INTO Attendance (ID, LastSeen, Count) VALUES (?, ?, 1)",
                    (person_id, now))
    else:
        new_count = row[0] + 1
        cur.execute("UPDATE Attendance SET LastSeen=?, Count=? WHERE ID=?",
                    (now, new_count, person_id))
    conn.commit()
    conn.close()

def main():
    ensure_db()

    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    if face_cascade.empty():
        raise ValueError("Failed to load cascade classifier. Check CASCADE_PATH.")

    if not os.path.exists(TRAINER_PATH):
        raise FileNotFoundError(f"Trainer file {TRAINER_PATH} not found. Run train.py first.")

    try:
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read(TRAINER_PATH)
    except AttributeError:
        raise RuntimeError("cv2.face module not available. Install opencv-contrib-python.")
    except cv2.error as e:
        raise RuntimeError("Error loading trainer file: " + str(e))

    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.2, 5)
        for (x, y, w, h) in faces:
            face_img = gray[y:y+h, x:x+w]
            id_predicted, confidence = recognizer.predict(face_img)
            # LBPH returns lower confidence for closer matches (distance-like)
            if confidence < 80:   # threshold (tweak as needed)
                name = get_name_by_id(id_predicted)
                label = f"{name} ({id_predicted})"
                update_attendance(id_predicted)
            else:
                label = "Unknown"
            cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)
            cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
            cv2.putText(frame, f"{confidence:.1f}", (x, y+h+20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
        cv2.imshow("Recognize - press q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()