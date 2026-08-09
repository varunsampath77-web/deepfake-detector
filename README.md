# Deepfake / AI-Generated Image Detector

## Folder structure (what goes where)

```
deepfake-detector/
├── data/
│   ├── train/
│   │   ├── REAL/        <- put real training images here
│   │   └── FAKE/        <- put AI-generated training images here
│   └── test/
│       ├── REAL/
│       └── FAKE/
├── model/
│   ├── model.py          <- defines the neural network
│   ├── train.py           <- run this to train the model
│   └── saved_model.pth    <- created automatically after training
├── backend/
│   ├── inference.py       <- loads model, runs predictions
│   └── main.py             <- FastAPI server (for custom frontend later)
├── app.py                  <- Gradio app (fastest way to get a live public demo)
├── requirements.txt        <- all Python packages needed
└── README.md                <- this file
```

## Step-by-step: what to run, in order

### 1. Install dependencies
```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Download dataset
Download "CIFAKE: Real and AI-Generated Synthetic Images" from Kaggle.
Unzip it so the images land inside `data/train/REAL`, `data/train/FAKE`,
`data/test/REAL`, `data/test/FAKE` (matching the folders already created here).

### 3. Train the model
```bash
cd model
python train.py
```
This creates `model/saved_model.pth`. Note the "Class order" printed at the
top of training output — update `labels_map` in `backend/inference.py` if it
doesn't match `{0: "FAKE", 1: "REAL"}`.

### 4. Test the backend locally
```bash
cd backend
uvicorn main:app --reload
```
Open `http://localhost:8000/docs` and try uploading a test image.

### 5. Deploy a live public demo (fastest option)
Push this whole folder to a Hugging Face Space (SDK: Gradio).
`app.py` is the entry point Hugging Face will run automatically.

```bash
git clone https://huggingface.co/spaces/YOUR_USERNAME/deepfake-detector
cd deepfake-detector
# copy in: app.py, backend/, model/ (including saved_model.pth), requirements.txt
git add .
git commit -m "Initial deploy"
git push
```

You'll get a public URL like:
`https://huggingface.co/spaces/YOUR_USERNAME/deepfake-detector`

## Important notes
- `saved_model.pth` is NOT included yet — you generate it yourself by running `train.py`.
- If you don't have a GPU, train on Google Colab (free GPU), then download
  `saved_model.pth` and drop it into your local `model/` folder.
- This tool gives a probabilistic confidence score, not forensic proof — say so
  clearly in your UI to avoid misleading users.
