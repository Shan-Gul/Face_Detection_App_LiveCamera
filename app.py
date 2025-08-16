import os
import cv2
import numpy as np
import face_recognition
from flask import Flask, render_template, request, Response

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "uploads"

# Ensure folder exists
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# Global variable to store known face
known_face_encoding = None
known_face_name = None

@app.route("/", methods=["GET", "POST"])
def upload_image():
    global known_face_encoding, known_face_name

    if request.method == "POST":
        file = request.files["file"]
        if file:
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(filepath)

            # Load uploaded image and encode face
            uploaded_img = face_recognition.load_image_file(filepath)
            encodings = face_recognition.face_encodings(uploaded_img)

            if len(encodings) > 0:
                known_face_encoding = encodings[0]
                known_face_name = os.path.splitext(file.filename)[0]
                return render_template("camera.html", name=known_face_name)
            else:
                return "❌ No face detected in uploaded image. Try another."

    return render_template("index.html")


def generate_frames():
    global known_face_encoding, known_face_name

    cap = cv2.VideoCapture(0)

    while True:
        success, frame = cap.read()
        if not success:
            break

        # Resize frame for speed
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        # Detect faces
        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            matches = face_recognition.compare_faces([known_face_encoding], face_encoding)
            name = "Unknown"

            if True in matches:
                name = known_face_name

            # Scale back up face location
            top *= 4
            right *= 4
            bottom *= 4
            left *= 4

            # Draw box
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        # Encode frame for web
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')
if __name__ == "__main__":
    app.run(debug=True)
