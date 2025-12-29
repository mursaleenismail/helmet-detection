

import gradio as gr
from PIL import Image
from ultralytics import YOLO

model = YOLO("helmet_detection_model.pt")

def predict(image):
    results = model.predict(image)
    result_image = results[0].plot()
    return Image.fromarray(result_image)

APP=gr.Interface(fn=predict,inputs=gr.Image(type="pil"),outputs=gr.Image(type="pil"),title="HELMET-NO-HELMET-DETECTION")

APP.launch()


