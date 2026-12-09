# RojakChatbot web application

Run from the project folder with Python 3.11:

```bash
source venv311/bin/activate
python3 -m pip install -r requirements.txt
python3 web_app.py
```

Open `http://127.0.0.1:8765`. The admin dashboard is at `/admin`; the password is `admin12345` (or set `ROJAK_ADMIN_PASSWORD`).

## Pages

- **Storefront** (`web/index.html`, `web/app.js`, `web/shop.css`): product cards with Add to cart / Buy now buttons and a pop-up for colour, size and quantity, cart, checkout, payment, order confirmation, My Orders, a Settings menu for English / Bahasa Melayu, and the chat panel. The chat answers questions and links to these pages for buying, paying and cancelling.
- **Chat storage** (`web/chat_store.js`): saves the conversation under `rojak-chat-v1` in this browser and resets other tabs when it is cleared.
- **Dashboard** (`web/admin.html`, `web/admin.js`, `web/admin.css`): system overview, classifier and retrieval evaluation, learning loop and approvals, sentiment, LDA, live customer-emotion detector, NER, dataset profile, and clearing this browser's chat history.

## Voice input

The browser records audio with MediaRecorder. The server decodes it with PyAV, resamples it to 16 kHz mono and sends it to `mesolitica/malaysian-whisper-base`. Language is not forced. The transcript is placed in the message box so the customer can correct it before pressing Send. Measure accuracy with word error rate on recordings with hand-corrected transcripts.

See `README.md` for the full flow, the NLP pipeline and the dashboard.
