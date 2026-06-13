# Civic Classifier (5-class: drainage, electricity, potholes, sanitation, water)

This project trains a vision classifier to predict which city department an image relates to. It supports:

- Training with class imbalance handling (class-weighted loss and optional weighted sampler)
- Single-image inference from the CLI
- FastAPI backend (`/predict`) for serving predictions
- React (Vite) frontend to upload an image and display the predicted department with a styled UI


## Repository structure

- `merged_dataset/`
  - `images/` — class folders: `drainage/`, `electricity/`, `potholes/`, `sanitation/`, `water/`
  - `dataset_index.csv`, `splits.csv`, `stats.json` — generated splits and stats
- `rebuild_splits.py` — regenerates `dataset_index.csv`, `splits.csv`, and `stats.json` using folder names as labels (keeps `sanitation`)
- `train.py` — trains a model from `splits.csv` with class weighting and optional weighted sampler
- `infer.py` — classifies a single image using a trained checkpoint
- `server.py` — FastAPI app exposing `/predict` endpoint
- `outputs_5cls_sanitation/` — saved checkpoints and label mapping (`best.ckpt`, `last.ckpt`, `label_mapping.json`)
- `web/` — React (Vite) frontend
- `requirements.txt` — Python dependencies


## 1) Dataset preparation (sanitation label kept)

If you change or add images, regenerate your splits and stats so everything stays in sync.

```powershell
# From: D:\civic_classifier
python .\rebuild_splits.py ^
  --images-root D:\civic_classifier\merged_dataset\images ^
  --output-dir D:\civic_classifier\merged_dataset ^
  --train 0.7 --val 0.15 --test 0.15 --seed 42
```

This writes:
- `merged_dataset/dataset_index.csv`
- `merged_dataset/splits.csv`
- `merged_dataset/stats.json`

`stats.json` will include class counts and split totals. The label `sanitation` is used exactly as the folder name.


## 2) Train the model (with imbalance handling)

Install Python dependencies:

```powershell
# From: D:\civic_classifier
pip install -r .\requirements.txt
```

Run training (ResNet-18, class-weighted loss ON, weighted sampler ON):

```powershell
python .\train.py ^
  --images-root D:\civic_classifier\merged_dataset\images ^
  --splits D:\civic_classifier\merged_dataset\splits.csv ^
  --out D:\civic_classifier\outputs_5cls_sanitation ^
  --epochs 12 --batch-size 32 --num-workers 2 ^
  --use-weighted-sampler
```

Outputs saved to `outputs_5cls_sanitation/`:
- `best.ckpt` — best validation accuracy checkpoint
- `last.ckpt` — last epoch checkpoint
- `label_mapping.json` — label/index mapping for inference

Notes:
- If on CPU, training will be slower (CUDA is auto-detected).
- You can change `--epochs` and `--batch-size` depending on hardware.


## 3) Classify a single image (CLI)

```powershell
python .\infer.py ^
  --ckpt D:\civic_classifier\outputs_5cls_sanitation\best.ckpt ^
  --mapping D:\civic_classifier\outputs_5cls_sanitation\label_mapping.json ^
  --image "C:\\path\\to\\your\\image.jpg" ^
  --topk 3
```

The script prints the top-k predictions and, on the next line, a friendly department summary:

```
Prediction(s):
  water: 1.0000
Department: water department
```


## 4) Start the FastAPI backend (serving /predict)

`server.py` loads the trained checkpoint and exposes `/predict` for file uploads.

```powershell
# From: D:\civic_classifier
uvicorn server:app --host 127.0.0.1 --port 8000 --reload
```

Health check in your browser:
- http://127.0.0.1:8000/health

CORS: For local dev, the server currently allows all origins.


## 5) Run the React frontend (Vite)

```powershell
# From: D:\civic_classifier\web
npm install
npm run dev
```

Open the URL Vite prints (e.g., `http://127.0.0.1:5173` or `http://localhost:5175`).

The frontend is preconfigured to POST to:
- `http://127.0.0.1:8000/predict` (see `web/src/App.jsx` → `API_URL`)

In the UI:
- Click “Select image” and choose a file.
- Click “Upload & Classify”.
- See the result badge: `Department: <Label> department` and the confidence.


## 6) Troubleshooting

- "Unable to fetch" in the frontend:
  - Ensure backend is running on the same port as `API_URL` (`web/src/App.jsx`).
  - Test backend directly: open `http://127.0.0.1:8000/health` in your browser.
  - Restart the backend after changing `server.py` (CORS settings).
  - If ports 5173/5174 are busy, Vite will auto-pick another; the CORS is open (`*`), so it will still work.

- Port already in use:
  - Use another port or free it:
    ```powershell
    netstat -ano | findstr :8000
    taskkill /PID <PID_FROM_NETSTAT> /F
    ```
  - Or change backend port, then update `API_URL` in the frontend.

- PowerShell line continuation:
  - Use backtick (`` ` ``) for multi-line or keep commands on a single line.

- Class imbalance:
  - Training uses class-weighted loss by default.
  - `--use-weighted-sampler` further balances per-batch sampling.


## End-to-end quickstart

1. Install Python deps:
   ```powershell
   pip install -r .\requirements.txt
   ```
2. (Optional) Regenerate splits:
   ```powershell
   python .\rebuild_splits.py --images-root D:\civic_classifier\merged_dataset\images --output-dir D:\civic_classifier\merged_dataset
   ```
3. Train:
   ```powershell
   python .\train.py --images-root D:\civic_classifier\merged_dataset\images --splits D:\civic_classifier\merged_dataset\splits.csv --out D:\civic_classifier\outputs_5cls_sanitation --epochs 12 --batch-size 32 --num-workers 2 --use-weighted-sampler
   ```
4. Start backend:
   ```powershell
   uvicorn server:app --host 127.0.0.1 --port 8000 --reload
   ```
   - Check: http://127.0.0.1:8000/health
5. Start frontend:
   ```powershell
   cd web
   npm install
   npm run dev
   ```
6. Open the app URL from Vite. Select an image → Upload & Classify → read the "Department" badge.


## Notes

- Labels used: `drainage`, `electricity`, `potholes`, `sanitation`, `water`.
- The `sanitation` folder and label are kept (not renamed to `garbage`).
- Edit `server.py` to change checkpoint/mapping paths if you move them.
- Edit `web/src/App.jsx` to change the backend URL if needed.
