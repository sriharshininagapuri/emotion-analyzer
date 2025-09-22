import os
from flask import Flask, render_template, request, redirect, Response
from werkzeug.utils import secure_filename
import cv2
import numpy as np
from tensorflow.keras.models import load_model

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load trained CNN model
model = load_model("models/emotion_cnn_model.h5")
emotion_labels = ['Angry','Disgust','Fear','Happy','Neutral','Sad','Surprise']

def preprocess_image_gray(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (48,48))
    img = img.astype('float32')/255.0
    img = np.expand_dims(img, axis=0)
    img = np.expand_dims(img, axis=-1)
    return img

def predict_emotion(path):
    img = preprocess_image_gray(path)
    preds = model.predict(img)
    idx = int(np.argmax(preds))
    return emotion_labels[idx], float(np.max(preds))

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    uploaded_image = None
    if request.method == "POST":
        if "file" in request.files:
            file = request.files["file"]
            if file and file.filename:
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)
                label, conf = predict_emotion(filepath)
                prediction = f"{label} (confidence: {conf:.2f})"
                uploaded_image = filepath
    return render_template("index.html", uploaded_image=uploaded_image, prediction=prediction)

# Webcam streaming
camera = cv2.VideoCapture(0)
def gen_frames():
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades+"haarcascade_frontalface_default.xml")
    while True:
        success, frame = camera.read()
        if not success: break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        for (x,y,w,h) in faces:
            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, (48,48))
            face = face.astype('float32')/255.0
            face = np.expand_dims(face, axis=0)
            face = np.expand_dims(face, axis=-1)
            preds = model.predict(face)
            label = emotion_labels[int(np.argmax(preds))]
            cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)
            cv2.putText(frame,label,(x,y-10),cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,255,0),2)
        _, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(debug=True)
