# TruVision Backend

FastAPI service powering real-time sign language recognition, sentence correction, speech transcription, and TTS translation for TruVision.

## Quick Start

```bash
# Activate virtual environment
.\.venv\Scripts\activate

# Start development server
python run.py
```

## Phase 4: Train the Sign Classifier

Install the optional data and ML tools into this Python 3.10 environment:

```powershell
pip install -e ".[ml,data]"
```

Configure Kaggle's API credentials using Kaggle's supported local `kaggle.json` setup, then download the INCLUDE landmark files:

```powershell
python ml/data/download_dataset.py
```

The preprocessor reads labelled clips from a `manifest.csv` (`path,label`) or labelled class folders. Each clip table must contain either long-form `frame,type,landmark_index,x,y,z` columns or wide `x_left_hand_0` / `x_right_hand_20` columns. It wrist-centers and scale-normalizes both hands, then produces 30-frame, 126-value sequences:

```powershell
python ml/data/preprocessor.py --input ml/data/dataset/raw --labels "hello,thank you,need help,yes,no"
python ml/sign_model/train.py --epochs 60
```

Training prints held-out accuracy and writes `ml/sign_model/weights/sign_lstm_model.h5`, which `SignService` loads at backend startup. The accuracy target is 80%; if the held-out result misses it, add examples or inspect class balance before treating the model as ready. The webcam uses the same 126 hand-coordinate layout, so comparing the normalized arrays from both paths is a useful project exercise before a live prediction run.

## Phase 6: Supabase Preferences

Set `SUPABASE_URL` and the project's anon/public key as `SUPABASE_ANON_KEY`, then run `supabase/migrations/001_user_preferences.sql` in the project's SQL editor. The API verifies bearer tokens and sends preference queries with each user's JWT so the database RLS policies apply. A service-role key is not used for preference reads or writes. The extension login and automatic preference-sync UI still need to be connected before this can be exercised end to end.
