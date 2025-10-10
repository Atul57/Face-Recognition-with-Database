# 👁️ Face Recognition System with SQLite Database Integration

A simple yet powerful **Face Recognition System** built using **Python**, **OpenCV**, and **SQLite**.  
This project allows users to **register faces**, **train a model**, and **recognize people in real-time**, while storing all user data and attendance in a local SQLite database.

---

## 🧠 Features

- 🧍 **Register new users** with their details and face images  
- 🧾 **Automatic database creation** using SQLite  
- 📷 **Real-time face detection and recognition** via webcam  
- 🗓️ **Attendance tracking** (updates date and count for each recognition)  
- ⚙️ **Three-step modular workflow** – Register → Train → Recognize  
- 💾 **Offline support** – No internet or cloud required

---

## 🧩 Project Structure

📦 FaceRecognitionSystem
│
├── haarcascade_frontalface_default.xml # Face detection model
├── register.py # Register new user & capture faces
├── train.py # Train LBPH recognizer
├── recognize.py # Recognize faces in real-time
├── FaceBase.db # SQLite database (auto-created)
├── trainer.yml # Trained face model
├── face_data/ # Folder containing user face images
└── README.md # Project documentation
