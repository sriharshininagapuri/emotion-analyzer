import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
import numpy as np

# Example: Generate dummy data (replace with real image/emotion data)
# X: images, shape (num_samples, 48, 48, 1), Y: labels, shape (num_samples, num_classes)
num_samples = 100
num_classes = 7
X = np.random.rand(num_samples, 48, 48, 1)
Y = tf.keras.utils.to_categorical(np.random.randint(0, num_classes, num_samples), num_classes)

# Build a simple CNN model
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(48,48,1)),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(64, activation='relu'),
    Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train the model (for demonstration, only 2 epochs)
model.fit(X, Y, epochs=2, batch_size=16)

# Save the trained model
model.save('models/emotion_cnn_model.h5')