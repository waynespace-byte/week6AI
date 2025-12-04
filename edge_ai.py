import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import cifar10  # Used CIFAR-10 as proxy for recyclable items
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Load and preprocess data 
(x_train, y_train), (x_test, y_test) = cifar10.load_data()
# Mapping to recyclable categories
recyclable_classes = [0, 1, 2]  
mask_train = np.isin(y_train.flatten(), recyclable_classes)
mask_test = np.isin(y_test.flatten(), recyclable_classes)
x_train, y_train = x_train[mask_train], y_train[mask_train]
x_test, y_test = x_test[mask_test], y_test[mask_test]

# Normalize
x_train, x_test = x_train / 255.0, x_test / 255.0

# Step 2: Build lightweight CNN model
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(len(recyclable_classes), activation='softmax')  # 3 classes
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Step 3: Train model
history = model.fit(x_train, y_train, epochs=5, validation_data=(x_test, y_test))

# Step 4: Evaluate
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"Test Accuracy: {test_acc:.2f}")

# Step 5: Convert to TensorFlow Lite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

# Save TFLite model
with open('recyclable_classifier.tflite', 'wb') as f:
    f.write(tflite_model)

print("Model converted to TensorFlow Lite.")

# Step 6: Test TFLite model
interpreter = tf.lite.Interpreter(model_path='recyclable_classifier.tflite')
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Sample input
sample_image = x_test[0:1]  # Take one image
interpreter.set_tensor(input_details[0]['index'], sample_image.astype(np.float32))
interpreter.invoke()
output = interpreter.get_tensor(output_details[0]['index'])
predicted_class = np.argmax(output)
print(f"Predicted Class: {predicted_class} (0=Metal, 1=Plastic, 2=Paper)")

# Plot training history
plt.plot(history.history['accuracy'], label='accuracy')
plt.plot(history.history['val_accuracy'], label='val_accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.show()