import tensorflow as tf
import numpy as np

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

indices = np.arange(x_train.shape[0])
np.random.shuffle(indices)
x_train = x_train[indices]
y_train = y_train[indices]

print(f"Eğitim verisi boyutu: {x_train.shape}")

x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

model = tf.keras.Sequential([

    tf.keras.layers.Conv2D(input_shape=(28, 28, 1), filters = 16, kernel_size = 3 , activation="relu", kernel_regularizer=tf.keras.regularizers.L2(0.001)),
    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(units = 128, activation="relu", kernel_regularizer=tf.keras.regularizers.L2(0.001)),
    tf.keras.layers.Dense(units = 64, activation="relu", kernel_regularizer=tf.keras.regularizers.L2(0.001)),
    tf.keras.layers.Dense(units = 16, activation="relu", kernel_regularizer=tf.keras.regularizers.L2(0.001)),
    tf.keras.layers.Dense(units = 10, activation="linear"),
])

model.compile(
    optimizer='adam',
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

x_train = x_train / 255.0

model.summary()
model.fit(x_train, y_train, epochs=10)

x_test = x_test / 255.0 
model.evaluate(x_test, y_test)

predictions = model.predict(x_test)
print(f"Predictions: {predictions[0]}")
print(f"The number with the highest percentage: {np.argmax(predictions[0])}")   
print(f"Real number: {y_test[0]}")

import tkinter as tk
from PIL import Image, ImageDraw

def predict_drawing():
    img_resized = image1.resize((28, 28)).convert('L')
    img_array = np.array(img_resized) / 255.0
    
    img_array = img_array.reshape(1, 28, 28, 1)
    
    logits = model.predict(img_array)
    prediction = tf.nn.softmax(logits).numpy()
    digit = np.argmax(prediction)
    confidence = np.max(prediction) * 100
    res_label.config(text=f"Prediction: {digit} (%{confidence:.1f})")

def paint(event):
    x1, y1 = (event.x - 10), (event.y - 10)
    x2, y2 = (event.x + 10), (event.y + 10)
    canvas.create_oval(x1, y1, x2, y2, fill="white", outline="white")
    draw.ellipse([x1, y1, x2, y2], fill="white", outline="white")

root = tk.Tk()
root.title("Drawn and Predict")

canvas = tk.Canvas(root, width=280, height=280, bg="black")
canvas.pack()

image1 = Image.new("L", (280, 280), (0))
draw = ImageDraw.Draw(image1)

canvas.bind("<B1-Motion>", paint)

btn_predict = tk.Button(root, text="Predict", command=predict_drawing)
btn_predict.pack()

res_label = tk.Label(root, text="Draw a number", font=("Helvetica", 16))
res_label.pack()

def clear_canvas():
    canvas.delete("all")
    draw.rectangle([0, 0, 280, 280], fill="black")
    res_label.config(text="Draw a number")

btn_clear = tk.Button(root, text="Clear", command=clear_canvas)
btn_clear.pack()

root.mainloop()