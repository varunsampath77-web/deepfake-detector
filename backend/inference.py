import torch
from torchvision import transforms
from PIL import Image
import sys
import os

# Allow importing model.py from the ../model folder
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "model"))
from model import build_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = build_model()
model_path = os.path.join(os.path.dirname(__file__), "..", "model", "saved_model.pth")
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval().to(device)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                          std=[0.229, 0.224, 0.225])
])

# NOTE: Update this based on the "Class order" printed during training
# (train_data.classes from train.py). Typically alphabetical: FAKE=0, REAL=1
labels_map = {0: "FAKE", 1: "REAL"}


def predict(image: Image.Image):
    img_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)[0]
        pred_class = torch.argmax(probs).item()
    return {
        "label": labels_map[pred_class],
        "confidence": round(probs[pred_class].item() * 100, 2)
    }
