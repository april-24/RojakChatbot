# Host Rojak Wardrobe on Railway

This project is a Python web service. GitHub Pages cannot run its chatbot, checkout, database, or speech-to-text API.

## Prepare the GitHub repository

Commit this hosting-ready copy to the repository. The changes from the original project are in `web_app.py`, `shop.py`, `learning.py`, and `.python-version`.

Do not commit `.venv`, `data/shop.db`, `data/learning.db`, or downloaded Whisper model files. The existing `.gitignore` excludes the two databases. Keep the static CSV and JSON files in `data/` in the repository.

## Railway setup

1. In Railway, create a project from the GitHub repository `april-24/RojakChatbot` and select the branch containing these changes.
2. Set the **Start Command** to `python web_app.py`. Railway installs packages from `requirements.txt` and uses Python 3.11 from `.python-version`.
3. Add these service variables:

   | Variable | Value |
   | --- | --- |
   | `ROJAK_ADMIN_PASSWORD` | A unique, strong password that is not `admin12345` |
   | `ROJAK_DATA_DIR` | `/data` |
   | `HF_HOME` | `/data/huggingface` |

   Railway provides `PORT` automatically. Do not set it to `8765` yourself.

4. Attach a **persistent volume** to the web service, mounted at `/data`. This keeps the SQLite databases and downloaded Whisper model across restarts and deployments. Do not mount over `/app/data`: that would hide the CSV and JSON files shipped with the repository.
5. Keep this as **one service instance** because the app uses SQLite. In Railway networking settings, generate a public domain. The URL will use HTTPS.
6. Set a health check path of `/api/health` if Railway offers it. Open the public URL, test the storefront, chat, cart, simulated checkout, admin sign-in, and speech input.

The first voice transcription downloads `mesolitica/malaysian-whisper-base` and can be slow. Allow enough memory and disk space for PyTorch, spaCy, the model, and its cache. If the service is killed while transcribing, increase the memory allocation. The NER dashboard will show EntityRuler fallback until a trained `models/rojak_ner` model is included in the deployment.

The payment flow is simulated. Use test contact and address details when showing the public demo. Back up the `/data` volume if you need to preserve orders or approved corrections beyond the presentation.
