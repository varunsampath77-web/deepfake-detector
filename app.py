import gradio as gr
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "backend"))
from inference import predict


def classify(image):
    result = predict(image)
    return f"{result['label']} ({result['confidence']}% confidence)"


demo = gr.Interface(
    fn=classify,
    inputs=gr.Image(type="pil"),
    outputs="text",
    title="AI-Generated Image Detector",
    description=(
        "Upload an image to check if it's real or AI-generated. "
        "Note: this is a probabilistic tool, not forensic proof."
    ),
)

demo.launch()
