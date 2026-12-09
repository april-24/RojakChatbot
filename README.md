# Rojak Wardrobe — Malaysian Rojak Shopping Assistant

An online shop for women's Baju Kurung and kurta with a customer-support chatbot that understands English, Bahasa Melayu and mixed Malaysian Rojak, typed or spoken. The assistant answers from verified shop information first, backs product-experience answers with customer reviews, answers delivery, refund, payment and order-status questions, notices when a customer is upset and responds with empathy, and learns new slang only after an admin approves it. Buying, paying and cancelling happen on the website's own pages, which the chatbot links to.

## Run locally

Use Python 3.11.

```powershell
# Windows PowerShell, from the project folder
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe web_app.py
```

```bash
# macOS / Linux
python3 -m venv venv311
source venv311/bin/activate
python3 -m pip install -r requirements.txt
python3 web_app.py
```

Open `http://127.0.0.1:8765` and choose **Guest** or **Admin**. The admin password is `admin12345`; set `ROJAK_ADMIN_PASSWORD` before starting the server to use a different one. The first voice transcription downloads the Malaysian Whisper model from Hugging Face (internet needed once). To load the trained spaCy NER model, run `python train_ner.py` once and restart the server.

Carts, orders, payments, staff messages and chat memory are stored in `data/shop.db`; feedback, approved vocabulary and evaluation runs in `data/learning.db`. Both are created automatically and survive refreshes and restarts. Delete them to start over.

## Try the full flow

1. **Language** — open **Settings** (⚙, top right) and switch the website between English and Bahasa Melayu. The chatbot still replies in the language of each message.
2. **Add to cart / Buy now** — on a product card press **Add to cart** or **Buy now**. A pop-up opens to choose colour, size (with a size guide) and quantity. Without a size you get a clear prompt; **Buy now** adds the item and goes straight to checkout.
3. **Cart** — open **Cart**: change colour, size or quantity on each line, remove items, and see the subtotal, shipping (RM8.00, free from RM150.00) and total.
4. **Checkout** — enter name, phone, optional email and a Malaysian address. Press **Place order** with empty or invalid fields to see the field errors.
5. **Payment** — the new order is created with an ID such as `RJ-261209-4821` and status **Pending payment**. Choose cash on delivery, online banking (FPX) or e-wallet.
   - **Cancel payment** keeps the order as Pending payment and shows **Retry payment** and **Cancel order**.
   - **Pay** marks the order **Paid** (COD orders become **Confirmed · COD**) and shows the confirmation page.
6. **My Orders** — every order with its status. **Cancel order** asks for confirmation and is offered only until an order ships. The two existing orders (`RJ-261120-1042` in transit and `RJ-241102-2078` delivered) show that shipped orders cannot be cancelled.
7. **Chat** — open **Chat with us** and try the questions below.

The assistant answers questions. For buying, changing the cart, paying, cancelling, returning and tracking it gives a short step-by-step guide (stored in `data/shop_facts.json`) with a button to the right page.

| Customer says | What the assistant does |
|---|---|
| `Kain kurta panas tak?` | Short answer from the kurta's verified fabric facts, then the material and customer-review evidence |
| `What about the red one?` / `Does it come in blue?` | Remembers the kurta; answers about its Crimson Red / Sapphire Blue options |
| `size chart for baju kurung modern size L` / `how do i wash the kurta` | Size-chart measurements / care instructions from shop facts |
| `ada stok tak?` | Says live stock can't be checked rather than guessing |
| `shipping fee berapa?` / `bila sampai kalau order hari ni?` | Shipping fee / delivery days from shop policy |
| `can i get a refund?` / `boleh tukar saiz kalau tak muat?` | Refund, return and exchange policy |
| `pay later boleh?` / `COD boleh?` | Says pay-later isn't offered; lists COD (up to RM500), FPX and e-wallet |
| `Where's my order?` / `RJ-241102-2078` | Uses the attached order, the order in focus, or your only order; otherwise asks which one. Shows status, items, parcel code and ETA |
| `how do i cancel my order` / `cancel order RJ-…` | Step-by-step guide; with an order ID it first says whether that order can still be cancelled (only before shipping) and links to it. Shipped orders also get **Contact staff** |
| `how do i order?` / `macam mana nak order baju kurung classic?` | Step-by-step ordering guide, with a button that opens that product's pop-up; the chat never changes the cart |
| `macam mana nak bayar` / `how do i cancel the payment` / `how to change size in my cart` | Step-by-step guides with buttons to the payment page or cart (and the order waiting for payment, if there is one) |
| `macam mana nak pulangkan barang` / `how do i track my order` | Return/exchange steps with **Contact staff**; tracking steps or the order's status |
| `berapa total?` | Cart total with shipping, plus Cart / Checkout links |
| `recommend a baju for raya` | Asks occasion, colour, budget and comfort, then ranks the catalogue and explains why. Understands "under 50", "RM80-100", "no budget", "tak nak hitam", "blue or green", changes of mind, side questions, `cancel`, `start over`, `why?` and `the other one?` |
| `which is better, classic or modern?` / `cheapest?` / `best seller?` | Comparison and catalogue answers |
| `carcel my order` | Asks “cancel” or “parcel?” with buttons, then continues with the chosen word |
| `my parcel is missing an item` | Acknowledges the problem and opens a **Contact staff** form |
| `Why havent deliver!!!! waited so long already!!!!!!` | Detects an angry, frustrated customer: apologises first (in their language), gives delivery times and order status, and offers **Contact staff**. Never asks a spelling question to an upset customer |
| `recommend baju melayu for my husband` | Explains the collection is women's wear only |

Below each answer, **Was this helpful?** → **No** records an unhelpful mark, an optional better answer and an optional slang suggestion (“word → meaning”). All of these wait for admin approval.

## Live NLP pipeline

Customer text / voice → speech transcription if needed → Rojak and typo normalisation → intent / aspect prediction → entity extraction → knowledge / review retrieval → response.

| Step | Technique | Where |
|---|---|---|
| Speech-to-text | `mesolitica/malaysian-whisper-base` via Hugging Face Transformers; PyAV resamples browser audio to 16 kHz mono. The transcript is editable before sending. | `web_app.py` |
| Normalisation | Editable dictionary (`brp → berapa`, `x / tk → tak`, `sze → size`…) plus admin-approved slang. Negation scope is tracked (`tak panas` → `NOT_panas`). Order IDs, parcel codes, product IDs, sizes, catalogue colours and capitalised names are protected. Unknown words are compared with shop vocabulary by Damerau-Levenshtein distance and surrounding words; non-approved corrections are confirmed with the customer and then remembered for the session. | `normaliser.py`, `data/normalisation_dictionary.csv`, `data/common_words.txt` |
| Customer emotion | Hybrid: TF-IDF + Logistic Regression trained on the reviews (star ratings as proxy labels) + bilingual cue words with negation (`tak puas hati` negative, `tak lambat` not a delay) + intensity (repeated `!`, CAPITALS, stretched words, emojis) → frustrated / angry / disappointed / happy / neutral with an intensity score. Drives the opening apology and staff hand-off | `emotion.py` |
| Language choice | Lexical marker counts → English / Malay / Rojak reply; the website language is used only when a message has no clear markers | `nlp_engine.classify_language` |
| Intent | Word + character TF-IDF with Logistic Regression over 20 shop intents (English, Malay and Rojak training examples); a few precise rules for information questions (policies, complaints, comparisons); keyword fallback below the confidence threshold | `dialogue.py` |
| Aspect | Word + character TF-IDF with class-balanced Logistic Regression (fit, fabric, quality, colour, delivery), rule fallback below 0.38 confidence | `learning.py` |
| Entities & slots | spaCy NER (if trained) + EntityRuler; regex slots for order ID, size, quantity, budget, payment method, occasion, comfort | `rojak_ner.py`, `dialogue.py` |
| Dialogue state | Product / colour / size / order in focus, pending questions and yes/no confirmations, per chat session | `dialogue.py`, `shop.py` |
| Knowledge | Verified materials, size charts, care, delivery, return, payment and cancellation policies, plus step-by-step guides for ordering, changing the cart, paying, cancelling a payment or an order, returning and tracking | `data/shop_facts.json` |
| Review retrieval | Word + character TF-IDF cosine similarity; the most relevant sentence is quoted | `nlp_engine.py`, `web_app.py` |
| Recommendation | Content-based scoring of occasion, colour, budget and comfort against catalogue attributes | `dialogue.rank_products` |
| Response | Answer first, explanation second, review evidence in a collapsible list; EN / BM / Rojak templates | `dialogue.py`, `web_app.py` |

## Admin dashboard

Sign in as Admin. The dashboard is split into five tabs (the open tab is remembered on refresh; the Retrieval & other NLP tab has its own sub-tabs):

- **System overview** — the pipeline diagram, each technique in plain language with the file that uses it, and whether the trained spaCy NER model or only the EntityRuler is active. It also states clearly that the evaluated hybrid covers the aspect classifier only, not NER or the rest of the live pipeline.
- **Aspect classifier performance** — keyword rules vs TF-IDF + Logistic Regression vs LR + rule fallback on the same fixed held-out test set (`data/aspect_test_set.csv`, 60 questions, 12 per class). It shows accuracy, macro precision, macro recall and macro F1 in a table and a grouped bar chart (hover for values), with test-set size, class counts and evaluation time. Below that: per-class precision, recall, F1 and support, and a confusion-matrix heatmap (actual rows, predicted columns) for the chosen model. Nothing is shown until an evaluation has been run.
- **Learning loop** — the seed-only model vs the model trained with admin-approved corrections, on the same test set. Shows the number of approved corrections and training examples, and says so when there are none. Contains the approval queue (corrections, unhelpful marks, slang suggestions), the full normalisation dictionary with the source of each mapping, and messages sent to staff.
- **Retrieval and other NLP** — Precision@5, Recall@5 and MRR with a per-query table; review sentiment distribution (star ratings as proxy labels) with the text classifier in an expandable panel; guided LDA themes with keywords, counts and example reviews; a live customer-emotion detector (label, emotion, intensity, cues and classifier probabilities); a live NER box; and a dataset language profile (heuristic).
- **Clear this browser's chat history** — after confirmation, removes `rojak-chat-v1` from this browser and the server-side memory of that conversation. Other open tabs reset straight away and the next chat starts with a fresh greeting. Feedback, approved vocabulary and slang, evaluation runs, reviews, carts and orders are not touched, and other customers' devices are unaffected.

### Limits of each metric

- **Accuracy** can look good when a model does well on large classes only; the test set is balanced here, but real traffic may not be.
- **Macro precision / recall / F1** weigh every class equally, so one small class can move them a lot. With 12 questions per class, one mistake changes a class's recall by about 8 points.
- **The aspect test set is small and written by the team.** Treat scores as a sanity check, and expand it with unseen classmate questions before drawing general conclusions.
- **Before/after learning** only reflects the corrections an admin has approved. With few approvals, any difference is small and may be noise.
- **Precision@5 / Recall@5 / MRR** depend on the hand-labelled relevance sets. Recall@5 is low by design when a query has dozens of relevant reviews, because only five can be shown.
- **Sentiment** uses star ratings as proxy labels; a 5-star review can still complain about delivery.
- **Customer emotion** is scored on 32 team-written chat messages (`data/emotion_test_set.csv`), so 100% there is optimistic. The review-trained classifier alone scores much lower on chat complaints, which is why cue words and intensity are combined with it.
- **LDA** themes need human interpretation and have no accuracy score; a review can belong to several themes.
- **Language profile** is a word-list heuristic, not verified language identification.
- **Speech-to-text** should be measured separately with word error rate on recordings that have hand-corrected transcripts.

## Host online

The server reads `HOST` and `PORT` from the environment (defaults `127.0.0.1` and `8765`).

**Render (free web service).** Push the project to GitHub, then in Render choose **New → Blueprint** and pick the repository; `render.yaml` sets everything up. It installs `requirements-web.txt` (no voice input, about 280 MB RAM, within the free 512 MB). Optionally set `ROJAK_ADMIN_PASSWORD` in the service's environment. The site gets an `https://<name>.onrender.com` address. Free services sleep after 15 minutes without visitors (the next visit takes about a minute) and start with fresh databases after each restart or redeploy.

**Hugging Face Spaces (Docker).** Create a Space with the Docker SDK, add this front matter at the top of the Space's `README.md`, and upload the project files:

```
---
title: Rojak Wardrobe
sdk: docker
app_port: 7860
---
```

The `Dockerfile` installs the full `requirements.txt`, so voice input works too. Data is also reset when the Space restarts.

**From your own computer.** Run `python web_app.py`, then in a second terminal `cloudflared tunnel --url http://127.0.0.1:8765` (Cloudflare quick tunnel, no account needed) and share the `https://….trycloudflare.com` link. Everything works, including saved orders, as long as your computer and both terminals stay on.

## Tests

```bash
python3 -m pytest -q                      # 173 Python tests
node --test tests/js/chat_store.test.js   # browser chat-history storage (Node 18+)
```

They cover cart totals and shipping, cart edits and validation, checkout validation, unique order IDs, payment status changes (pay, COD, cancel payment, retry), cancellation rules, persistence after a restart, short forms, negation, protected tokens, typo questions, the slang approval loop, customer emotion detection and empathetic replies, chatbot requests in English/Malay/Rojak, enquiry-only handling of buy/pay/cancel requests (no changes from the chat), unexpected recommendation inputs, 48 differently worded questions, conversation memory, recommendations, complaints, stored evaluation runs, LDA multi-theme counts, and clearing chat history without touching other data.

## Colab notebook

`notebooks/RojakChatbot_Walkthrough.ipynb` runs on Google Colab in three stages: **1 · Import** (project files, libraries, the project's `.py` modules and the dataset), **2 · Train algorithms** (preprocessing, then training the aspect classifier, intent classifier, retrieval index, review sentiment classifier, customer emotion detector, guided LDA and optional NER, followed by the trained chatbot in scripted and interactive conversations) and **3 · Evaluation** (comparisons with interactive Plotly charts — hover for details). Open it in Colab and run the cells from the top; the first cell gets the project files.

## Data

- `data/dataset.csv` — 450 customer reviews in English, Malay and Rojak (Pheiying Malaysian Rojak review dataset). Reviews are not tagged by product, so the assistant labels them as general customer reviews and uses `data/shop_facts.json` for product-specific facts.
- `data/shop_facts.json` — materials, size charts, care instructions and shop policies.
- `data/normalisation_dictionary.csv` and `data/common_words.txt` — editable normalisation resources.
- `data/aspect_test_set.csv`, `data/intent_test_set.csv`, `data/emotion_test_set.csv`, `data/retrieval_test_set.csv` — fixed evaluation sets, never used for training.

## Project structure

- `web_app.py` — HTTP server, chat pipeline, shop and admin endpoints, Whisper transcription
- `dialogue.py` — intents, slots, dialogue state, product/policy/order-status answers, recommendations, comparisons, complaints, reply templates
- `normaliser.py` — short forms, negation, protected tokens, Malay affix check, typo suggestions
- `emotion.py` — customer emotion detection (classifier + cues + intensity) and empathetic openings
- `shop.py` — catalogue, shop facts, carts, orders, payments, staff messages, chat memory (SQLite)
- `learning.py` — aspect classifier, feedback approval, approved slang, evaluation runs
- `nlp_engine.py` — review retrieval, sentiment, guided LDA, language profile
- `rojak_ner.py`, `ner_training_data.py`, `train_ner.py` — domain NER
- `web/` — storefront (`index.html`, `app.js`, `chat_store.js`, `styles.css`, `shop.css`) and dashboard (`admin.html`, `admin.js`, `admin.css`)
- `notebooks/` — Colab walkthrough
- `tests/` — pytest suite and the Node chat-storage test
- `render.yaml`, `requirements-web.txt`, `Dockerfile` — online hosting (Render, Hugging Face Spaces)
