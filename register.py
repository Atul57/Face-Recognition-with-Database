# register.py
# Usage: python register.py
# Press 'c' to capture an image for the current person, 'q' to quit

import cv2
import os
import sqlite3
from datetime import datetime

DATA_DIR = "face_data"           # directory to save face images
CASCADE_PATH = "haarcascade_frontalface_default.xml"
DB_PATH = "FaceBase.db"

os.makedirs(DATA_DIR, exist_ok=True)

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute('''
    CREATE TABLE IF NOT EXISTS Peoples (
        ID INTEGER PRIMARY KEY,
        Name TEXT NOT NULL,
        Age INTEGER,
        Gender TEXT,
        RegisteredOn TEXT
    )
    ''')
    # optional attendance table (for runtime uses)
    cur.execute('''
    CREATE TABLE IF NOT EXISTS Attendance (
        ID INTEGER,
        LastSeen TEXT,
        Count INTEGER DEFAULT 0,
        PRIMARY KEY(ID),
        FOREIGN KEY(ID) REFERENCES Peoples(ID)
    )
    ''')
    conn.commit()
    conn.close()

def insert_or_update_person(person_id, name, age, gender):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT ID FROM Peoples WHERE ID=?", (person_id,))
    row = cur.fetchone()
    now = datetime.utcnow().isoformat()
    if row is None:
        cur.execute("INSERT INTO Peoples (ID, Name, Age, Gender, RegisteredOn) VALUES (?, ?, ?, ?, ?)",
                    (person_id, name, age, gender, now))
        cur.execute("INSERT OR IGNORE INTO Attendance (ID, LastSeen, Count) VALUES (?, ?, ?)",
                    (person_id, None, 0))
        print(f"[DB] Inserted person {person_id} - {name}")
    else:
        cur.execute("UPDATE Peoples SET Name=?, Age=?, Gender=? WHERE ID=?",
                    (name, age, gender, person_id))
        print(f"[DB] Updated person {person_id} - {name}")
    conn.commit()
    conn.close()

def capture_faces(person_id):
    cap = cv2.VideoCapture(0)
    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    if face_cascade.empty():
        raise ValueError("Failed to load cascade classifier. Check CASCADE_PATH.")

    person_dir = os.path.join(DATA_DIR, str(person_id))
    os.makedirs(person_dir, exist_ok=True)

    count = len(os.listdir(person_dir))
    print("Press 'c' to capture face, 'q' to finish.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)
        cv2.imshow("Register - camera", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('c'):
            if len(faces) == 0:
                print("No face detected. Try again.")
                continue
            # save first detected face region (grayscale)
            (x, y, w, h) = faces[0]
            face_img = gray[y:y+h, x:x+w]
            filename = os.path.join(person_dir, f"{str(count).zfill(3)}.png")
            cv2.imwrite(filename, face_img)
            count += 1
            print("Saved", filename)
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

def main():
    init_db()
    print("Enter details for new/updated person:")
    person_id = int(input("ID (integer): ").strip())
    name = input("Name: ").strip()
    age = input("Age (integer or blank): ").strip()
    age = int(age) if age else None
    gender = input("Gender (M/F/Other): ").strip()

    insert_or_update_person(person_id, name, age, gender)
    print("Starting camera to capture face images.")
    capture_faces(person_id)
    print("Done. Now run train.py to build the recognizer.")

if __name__ == "__main__":
    main()