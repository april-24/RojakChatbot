const $ = (selector) => document.querySelector(selector);
const LANG_KEY = "rojak-ui-lang";
const stored = window.ChatStore.load(localStorage);
const state = {
  products: [], orders: [], cart: { items: [], item_count: 0, subtotal: 0, shipping: 0, total: 0 }, facts: {},
  states: [], messages: stored.messages, lastOpen: stored.lastOpen, sessionId: stored.sessionId,
  uiLang: localStorage.getItem(LANG_KEY) === "ms" ? "ms" : "en",
  recorder: null, voiceStream: null, audioUrl: null, audioContext: null, meterFrame: null, voiceText: "", voiceSession: 0,
  recording: false, attachment: null, paymentOrder: null, paymentMethod: null
};
const palette = { navy: ["#143a72", "#315ca1"], sage: ["#6e1733", "#9c3b58"], sand: ["#a32135", "#d44752"] };

/* ------------------------------------------------------------ website language */
const I18N = {
  en: {
    login_kicker: "WELCOME TO ROJAK WARDROBE", login_title: "How would you<br><i>like to enter?</i>", login_intro: "A little help with your shopping, whichever way you choose.",
    login_guest: "Continue as Guest", login_guest_sub: "Browse the collection and chat with us", login_admin_sub: "Enter the learning dashboard",
    admin_access: "Admin access", enter_password: "Enter password", continue: "Continue", login_foot: "Modern Malaysian style · English, BM or Rojak",
    announcement: "Free shipping on orders RM150 and above · Ask us in English, BM or Rojak", nav_shop: "Shop", nav_orders: "My Orders", nav_story: "Our Story",
    settings: "Settings", site_language: "Website language", settings_note: "Our assistant replies in the language you type in: English, Malay or a mix.",
    cart: "Cart", back_login: "Back to login", chat_with_us: "Chat with us",
    hero_kicker: "THE MODERN HERITAGE EDIT", hero_title: "Tradition that<br><i>feels like you.</i>", hero_text: "Modern Baju Kurung and kurta styles for every gathering. Browse our women's collection, then ask us about fabric, colour and finish.",
    hero_button: "Explore the collection", hero_foot_1: "Curated for everyday confidence", hero_foot_2: "Inspired by Malaysian style",
    value1: "Real review insights", value1_sub: "See what shoppers actually said", value2: "Ask your way", value2_sub: "English, BM or both together", value3: "Here to help", value3_sub: "Chat about products, your cart or orders",
    collection_kicker: "DISCOVER THE COLLECTION", collection_title: "Made for the moment.", collection_text: "Pick your colour and size, add to cart, or ask us about fit, fabric and finish.",
    band_kicker: "NEED A SECOND OPINION?", band_title: "Ask about the details.", band_text: "“Saiz dia accurate ke?” or “Is the kain panas?” Our assistant checks our shop information and customer reviews, and shows you the evidence.", band_button: "Open customer support",
    cart_kicker: "YOUR BAG", cart_title: "Shopping cart", cart_sub: "Change colour, size or quantity before you check out.", continue_shopping: "Continue shopping",
    checkout_kicker: "CHECKOUT", checkout_title: "Delivery details", checkout_sub: "Fields marked * are required.", back_to_cart: "Back to cart",
    f_name: "Full name", f_phone: "Phone number", f_email: "Email", optional: "(optional)", f_address: "Street address", f_postcode: "Postcode", f_city: "City", f_state: "State", place_order: "Place order",
    payment_kicker: "PAYMENT", payment_title: "Choose how to pay", my_orders: "My orders", account_kicker: "YOUR ACCOUNT", orders_sub: "Track your purchases, pay, or cancel before shipping.",
    back_to_shop: "Back to shop", order_kicker: "ORDER DETAILS", order_sub: "Everything about this order in one place.", back_to_orders: "Back to orders",
    story_kicker: "OUR STORY", story_title: "Style, with context.", story_h2: "A shop built around honest answers.",
    story_p1: "Rojak Wardrobe brings Baju Kurung and women's kurta styles together with helpful customer conversations. Ask our assistant about fabric, colour, quality or delivery; it shows the shop information and customer reviews behind its answer.",
    story_p2: "We believe shopping should feel simple, welcoming and natural, whether you ask in English, Bahasa Melayu or a little of both.", story_button: "Talk to our assistant",
    footer_text: "Modern Malaysian style. Honest, evidence-backed answers.", footer_tag: "Made for your moments", need_help: "Need help?", here_to_help: "Here to help you",
    voice_hint: "English · BM · Rojak detected automatically", chat_placeholder: "Ask in English, BM or Rojak…", send: "Send", chat_disclaimer: "Answers use our shop information and customer reviews.",
    buy_now: "Buy now", options_summary: "{n} colours · sizes {sizes}", bust: "Bust", waist: "Waist", hip: "Hip", length: "Length", cm_note: "Garment measurements in cm.",
    colour: "Colour", size: "Size", qty: "Qty", add_to_cart: "Add to cart", ask_about: "Ask about this", added: "Added to cart", choose_size: "Please choose a size first",
    photo_shows: "Photo shows", size_guide: "Size guide", subtotal: "Subtotal", shipping: "Shipping", total: "Total", free: "Free",
    free_hint: "Add RM{amount} more for free shipping.", free_reached: "You get free shipping.", checkout: "Checkout", remove: "Remove",
    empty_cart: "Your cart is empty.", empty_cart_sub: "Browse the collection and add something you love.", browse: "Browse the collection",
    order_summary: "Order summary", items: "items", required: "This field is required.", invalid_phone: "Enter a Malaysian mobile number, e.g. 012-345 6789.",
    invalid_email: "Enter a valid email address.", invalid_postcode: "Postcode must be 5 digits.", choose_state: "Choose a state", fix_fields: "Please check the highlighted fields.",
    pay_order: "Order {id} · total RM{total}", method_cod: "Cash on delivery (COD)", method_cod_sub: "Pay in cash when your parcel arrives · orders up to RM500",
    method_fpx: "Online banking (FPX)", method_fpx_sub: "Pay from your bank account", method_ewallet: "E-wallet", method_ewallet_sub: "Pay with your e-wallet app",
    pay_now: "Pay RM{total}", confirm_cod: "Confirm COD order", cancel_payment: "Cancel payment", retry_payment: "Retry payment", cancel_order: "Cancel order",
    choose_method: "Please choose a payment method.", payment_cancelled: "Payment cancelled. Your order is still Pending payment, so you can retry or cancel the order.",
    not_payable: "This order can no longer be paid.", thank_you: "Thank you for your order!", paid_text: "Payment received. Order {id} is now Paid.",
    cod_text: "Order {id} is confirmed. Please pay RM{total} in cash when it arrives.", est_delivery: "Estimated delivery", view_orders: "View my orders",
    order_id: "Order ID", parcel_code: "Parcel code", not_shipped: "Not shipped yet", ordered: "Ordered", view_details: "View details", copy_id: "Copy order ID",
    copy_parcel: "Copy parcel code", ask_support: "Ask customer support", order_journey: "Order journey", payment: "Payment", deliver_to: "Deliver to",
    confirm_cancel_title: "Cancel this order?", confirm_cancel_text: "Order {id} ({total}) will be cancelled. This can't be undone.", yes_cancel: "Yes, cancel order", keep_order: "Keep order",
    order_cancelled: "Order {id} is cancelled.", refund_note: "Your payment will be refunded within 7 working days.", no_orders: "No orders yet.",
    copied: "Copied to clipboard", greeting: "Hi! 👋 Welcome to Rojak Wardrobe. What can I help you with today? Ask in English, BM or Rojak.",
    ask_product: "What would you like to know about {name}? You can ask about fabric, size, colour or add it to your cart.", ask_order: "What would you like to know about order {id}?",
    view_reviews: "View {n} customer reviews", general_reviews: "General customer reviews, not specific to this item.", shop_info: "Shop information",
    helpful: "Was this helpful?", yes: "Yes", no: "No", thanks_feedback: "Thanks for the feedback!", what_wrong: "What went wrong?",
    reason_wrong: "Wrong or incomplete answer", reason_word: "Misunderstood a word", reason_other: "Something else", better_answer: "What should the answer have been? (optional)",
    suggest_word: "Suggest a word I should learn", word: "Word or slang", meaning: "What it means", submit: "Submit", feedback_saved: "Thanks! Our team will review this before the assistant changes.",
    contact_staff: "Contact staff", staff_title: "Message our staff", staff_topic: "Topic", topic_missing: "Missing item", topic_damaged: "Damaged or wrong item",
    topic_refund: "Refund", topic_delivery: "Delivery", topic_other: "Something else", staff_message: "Tell us what happened", staff_contact: "Phone or email (optional)",
    staff_sent: "Sent to our staff (ticket #{id}). They reply Monday to Saturday, 9am–6pm.", could_not_save: "Could not save. Please try again.",
    connection_error: "Sorry, I couldn't connect. Please try again.", product_enquiry: "PRODUCT ENQUIRY", order_enquiry: "ORDER ENQUIRY",
    quick_1: "Kain dia panas tak?", quick_2: "Recommend a baju for raya", quick_3: "Berapa total cart saya?", quick_4: "Where is my order?",
    status_Pending_payment: "Pending payment", status_Paid: "Paid", status_Confirmed: "Confirmed · COD", status_In_transit: "In transit", status_Delivered: "Delivered", status_Cancelled: "Cancelled", status_Shipped: "Shipped",
    could_not_load: "Could not load the shop. Please restart the server."
  },
  ms: {
    login_kicker: "SELAMAT DATANG KE ROJAK WARDROBE", login_title: "Bagaimana anda<br><i>mahu masuk?</i>", login_intro: "Sedikit bantuan untuk membeli-belah, mengikut pilihan anda.",
    login_guest: "Teruskan sebagai Tetamu", login_guest_sub: "Lihat koleksi dan berbual dengan kami", login_admin_sub: "Masuk ke papan pemuka pembelajaran",
    admin_access: "Akses admin", enter_password: "Masukkan kata laluan", continue: "Teruskan", login_foot: "Gaya Malaysia moden · English, BM atau Rojak",
    announcement: "Penghantaran percuma untuk pesanan RM150 ke atas · Tanya kami dalam English, BM atau Rojak", nav_shop: "Kedai", nav_orders: "Pesanan Saya", nav_story: "Kisah Kami",
    settings: "Tetapan", site_language: "Bahasa laman web", settings_note: "Pembantu kami membalas dalam bahasa yang anda taip: English, Melayu atau campuran.",
    cart: "Troli", back_login: "Kembali ke log masuk", chat_with_us: "Sembang dengan kami",
    hero_kicker: "KOLEKSI WARISAN MODEN", hero_title: "Tradisi yang<br><i>serasi dengan anda.</i>", hero_text: "Baju Kurung dan kurta moden untuk setiap majlis. Lihat koleksi wanita kami, kemudian tanya tentang kain, warna dan kemasan.",
    hero_button: "Lihat koleksi", hero_foot_1: "Dipilih untuk keyakinan harian", hero_foot_2: "Diilhamkan oleh gaya Malaysia",
    value1: "Pandangan ulasan sebenar", value1_sub: "Lihat apa kata pembeli", value2: "Tanya cara anda", value2_sub: "English, BM atau kedua-duanya", value3: "Sedia membantu", value3_sub: "Sembang tentang produk, troli atau pesanan",
    collection_kicker: "TEROKA KOLEKSI", collection_title: "Untuk setiap saat.", collection_text: "Pilih warna dan saiz, masukkan ke troli, atau tanya kami tentang saiz, kain dan kemasan.",
    band_kicker: "PERLUKAN PENDAPAT KEDUA?", band_title: "Tanya tentang butirannya.", band_text: "“Saiz dia accurate ke?” atau “Kain panas tak?” Pembantu kami menyemak maklumat kedai dan ulasan pelanggan, dan menunjukkan buktinya.", band_button: "Buka khidmat pelanggan",
    cart_kicker: "BEG ANDA", cart_title: "Troli beli-belah", cart_sub: "Tukar warna, saiz atau kuantiti sebelum checkout.", continue_shopping: "Teruskan membeli-belah",
    checkout_kicker: "CHECKOUT", checkout_title: "Butiran penghantaran", checkout_sub: "Ruangan bertanda * wajib diisi.", back_to_cart: "Kembali ke troli",
    f_name: "Nama penuh", f_phone: "Nombor telefon", f_email: "E-mel", optional: "(pilihan)", f_address: "Alamat", f_postcode: "Poskod", f_city: "Bandar", f_state: "Negeri", place_order: "Buat pesanan",
    payment_kicker: "PEMBAYARAN", payment_title: "Pilih cara bayaran", my_orders: "Pesanan saya", account_kicker: "AKAUN ANDA", orders_sub: "Jejak pembelian, bayar, atau batalkan sebelum dihantar.",
    back_to_shop: "Kembali ke kedai", order_kicker: "BUTIRAN PESANAN", order_sub: "Semua maklumat pesanan di satu tempat.", back_to_orders: "Kembali ke pesanan",
    story_kicker: "KISAH KAMI", story_title: "Gaya, dengan konteks.", story_h2: "Kedai yang dibina atas jawapan jujur.",
    story_p1: "Rojak Wardrobe menggabungkan Baju Kurung dan kurta wanita dengan perbualan pelanggan yang membantu. Tanya pembantu kami tentang kain, warna, kualiti atau penghantaran; ia menunjukkan maklumat kedai dan ulasan pelanggan di sebalik jawapannya.",
    story_p2: "Kami percaya membeli-belah patut mudah, mesra dan semula jadi, sama ada anda bertanya dalam English, Bahasa Melayu atau sedikit kedua-duanya.", story_button: "Berbual dengan pembantu kami",
    footer_text: "Gaya Malaysia moden. Jawapan jujur berasaskan bukti.", footer_tag: "Untuk setiap detik anda", need_help: "Perlu bantuan?", here_to_help: "Sedia membantu anda",
    voice_hint: "English · BM · Rojak dikesan secara automatik", chat_placeholder: "Tanya dalam English, BM atau Rojak…", send: "Hantar", chat_disclaimer: "Jawapan menggunakan maklumat kedai dan ulasan pelanggan.",
    buy_now: "Beli sekarang", options_summary: "{n} warna · saiz {sizes}", bust: "Dada", waist: "Pinggang", hip: "Pinggul", length: "Panjang", cm_note: "Ukuran pakaian dalam cm.",
    colour: "Warna", size: "Saiz", qty: "Kuantiti", add_to_cart: "Masukkan ke troli", ask_about: "Tanya tentang ini", added: "Dimasukkan ke troli", choose_size: "Sila pilih saiz dahulu",
    photo_shows: "Gambar menunjukkan", size_guide: "Panduan saiz", subtotal: "Subjumlah", shipping: "Penghantaran", total: "Jumlah", free: "Percuma",
    free_hint: "Tambah RM{amount} lagi untuk penghantaran percuma.", free_reached: "Anda layak penghantaran percuma.", checkout: "Checkout", remove: "Buang",
    empty_cart: "Troli anda kosong.", empty_cart_sub: "Lihat koleksi dan tambah pilihan kegemaran anda.", browse: "Lihat koleksi",
    order_summary: "Ringkasan pesanan", items: "barang", required: "Ruangan ini wajib diisi.", invalid_phone: "Masukkan nombor telefon bimbit Malaysia, cth. 012-345 6789.",
    invalid_email: "Masukkan alamat e-mel yang sah.", invalid_postcode: "Poskod mesti 5 digit.", choose_state: "Pilih negeri", fix_fields: "Sila semak ruangan yang ditanda.",
    pay_order: "Pesanan {id} · jumlah RM{total}", method_cod: "Bayar semasa terima (COD)", method_cod_sub: "Bayar tunai semasa bungkusan sampai · pesanan sehingga RM500",
    method_fpx: "Perbankan dalam talian (FPX)", method_fpx_sub: "Bayar dari akaun bank anda", method_ewallet: "E-dompet", method_ewallet_sub: "Bayar dengan aplikasi e-dompet",
    pay_now: "Bayar RM{total}", confirm_cod: "Sahkan pesanan COD", cancel_payment: "Batalkan bayaran", retry_payment: "Cuba bayar semula", cancel_order: "Batalkan pesanan",
    choose_method: "Sila pilih kaedah pembayaran.", payment_cancelled: "Bayaran dibatalkan. Pesanan anda masih Menunggu bayaran, jadi anda boleh cuba semula atau batalkan pesanan.",
    not_payable: "Pesanan ini tidak boleh dibayar lagi.", thank_you: "Terima kasih atas pesanan anda!", paid_text: "Bayaran diterima. Pesanan {id} kini Telah dibayar.",
    cod_text: "Pesanan {id} disahkan. Sila bayar RM{total} secara tunai semasa barang sampai.", est_delivery: "Anggaran sampai", view_orders: "Lihat pesanan saya",
    order_id: "ID pesanan", parcel_code: "Kod bungkusan", not_shipped: "Belum dihantar", ordered: "Dipesan", view_details: "Lihat butiran", copy_id: "Salin ID pesanan",
    copy_parcel: "Salin kod bungkusan", ask_support: "Tanya khidmat pelanggan", order_journey: "Perjalanan pesanan", payment: "Bayaran", deliver_to: "Hantar ke",
    confirm_cancel_title: "Batalkan pesanan ini?", confirm_cancel_text: "Pesanan {id} ({total}) akan dibatalkan. Tindakan ini tidak boleh diundur.", yes_cancel: "Ya, batalkan", keep_order: "Kekalkan pesanan",
    order_cancelled: "Pesanan {id} telah dibatalkan.", refund_note: "Bayaran anda akan dipulangkan dalam 7 hari bekerja.", no_orders: "Belum ada pesanan.",
    copied: "Disalin", greeting: "Hai! 👋 Selamat datang ke Rojak Wardrobe. Apa yang boleh saya bantu hari ini? Tanya dalam English, BM atau Rojak.",
    ask_product: "Apa yang anda ingin tahu tentang {name}? Tanya tentang kain, saiz, warna atau masukkan ke troli.", ask_order: "Apa yang anda ingin tahu tentang pesanan {id}?",
    view_reviews: "Lihat {n} ulasan pelanggan", general_reviews: "Ulasan pelanggan umum, bukan khusus untuk item ini.", shop_info: "Maklumat kedai",
    helpful: "Adakah jawapan ini membantu?", yes: "Ya", no: "Tidak", thanks_feedback: "Terima kasih atas maklum balas!", what_wrong: "Apa yang tidak kena?",
    reason_wrong: "Jawapan salah atau tidak lengkap", reason_word: "Salah faham perkataan", reason_other: "Lain-lain", better_answer: "Apakah jawapan yang sepatutnya? (pilihan)",
    suggest_word: "Cadangkan perkataan untuk dipelajari", word: "Perkataan atau slanga", meaning: "Maksudnya", submit: "Hantar", feedback_saved: "Terima kasih! Pasukan kami akan menyemak sebelum pembantu berubah.",
    contact_staff: "Hubungi staf", staff_title: "Mesej kepada staf", staff_topic: "Topik", topic_missing: "Barang hilang", topic_damaged: "Barang rosak atau salah",
    topic_refund: "Bayaran balik", topic_delivery: "Penghantaran", topic_other: "Lain-lain", staff_message: "Ceritakan apa yang berlaku", staff_contact: "Telefon atau e-mel (pilihan)",
    staff_sent: "Dihantar kepada staf (tiket #{id}). Mereka membalas Isnin hingga Sabtu, 9 pagi–6 petang.", could_not_save: "Tidak dapat disimpan. Sila cuba lagi.",
    connection_error: "Maaf, sambungan gagal. Sila cuba lagi.", product_enquiry: "PERTANYAAN PRODUK", order_enquiry: "PERTANYAAN PESANAN",
    quick_1: "Kain dia panas tak?", quick_2: "Cadangkan baju untuk raya", quick_3: "Berapa total cart saya?", quick_4: "Mana pesanan saya?",
    status_Pending_payment: "Menunggu bayaran", status_Paid: "Telah dibayar", status_Confirmed: "Disahkan · COD", status_In_transit: "Dalam perjalanan", status_Delivered: "Telah sampai", status_Cancelled: "Dibatalkan", status_Shipped: "Telah dihantar",
    could_not_load: "Tidak dapat memuatkan kedai. Sila mulakan semula pelayan."
  }
};

function t(key, values = {}) {
  const text = (I18N[state.uiLang] && I18N[state.uiLang][key]) || I18N.en[key] || key;
  return text.replace(/\{(\w+)\}/g, (_, name) => values[name] ?? "");
}
function statusLabel(status) { return t("status_" + String(status).replace(/\s+/g, "_")); }
function money(value) { return Number(value || 0).toFixed(2); }

function applyLanguage() {
  document.documentElement.lang = state.uiLang;
  document.querySelectorAll("[data-i18n]").forEach(node => { node.textContent = t(node.dataset.i18n); });
  document.querySelectorAll("[data-i18n-html]").forEach(node => { node.innerHTML = t(node.dataset.i18nHtml); });
  document.querySelectorAll("[data-i18n-placeholder]").forEach(node => { node.placeholder = t(node.dataset.i18nPlaceholder); });
  document.querySelectorAll("input[name=ui-lang]").forEach(input => { input.checked = input.value === state.uiLang; });
  renderStateOptions();
}

function setLanguage(lang) {
  state.uiLang = lang === "ms" ? "ms" : "en";
  try { localStorage.setItem(LANG_KEY, state.uiLang); } catch (_) {}
  applyLanguage(); renderProducts(); renderCartBadge(); rerenderCurrentPage(); renderMessages();
  if ($("#product-dialog").open) renderProductDialog();
}

/* ------------------------------------------------------------ helpers */
function garmentSvg(style) {
  const [base, trim] = palette[style] || palette.navy;
  return `<svg viewBox="0 0 300 390" aria-hidden="true" xmlns="http://www.w3.org/2000/svg">
    <defs><linearGradient id="cloth-${style}" x1="0" y1="0" x2="1" y2="1"><stop stop-color="${trim}"/><stop offset="1" stop-color="${base}"/></linearGradient></defs>
    <path d="M105 25 80 41 33 62 8 157 54 172 79 118 80 229 55 350 Q150 377 245 350 L220 229 221 118 246 172 292 157 267 62 220 41 195 25 176 46 150 55 124 46Z" fill="url(#cloth-${style})" stroke="${base}" stroke-width="2"/>
    <path d="M105 25Q123 57 150 61Q177 57 195 25L178 18Q168 41 150 43Q132 41 122 18Z" fill="${base}" stroke="${trim}" stroke-width="2"/>
    <path d="M150 58V240" stroke="${trim}" stroke-width="3"/><circle cx="150" cy="90" r="3" fill="#e7ddc7"/><circle cx="150" cy="125" r="3" fill="#e7ddc7"/><circle cx="150" cy="160" r="3" fill="#e7ddc7"/><circle cx="150" cy="195" r="3" fill="#e7ddc7"/>
    <path d="M78 225Q150 239 222 225M61 338Q150 357 239 338M28 151 56 158M244 158 272 151" fill="none" stroke="${trim}" stroke-width="3" opacity=".6"/>
  </svg>`;
}

function productImage(product, className = "garment") {
  const id = product.product_id || product.id;
  const style = product.style || state.products.find(p => p.id === id)?.style || "navy";
  return `<div class="${className}"><img src="/assets/${id}.jpg" alt="" onload="this.nextElementSibling.hidden=true" onerror="this.style.display='none'"/><span class="garment-fallback">${garmentSvg(style)}</span></div>`;
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function toast(text) {
  const node = $("#toast"); node.textContent = text; node.classList.add("show");
  clearTimeout(toast.timer); toast.timer = setTimeout(() => node.classList.remove("show"), 2800);
}

async function api(url, body) {
  const response = await fetch(url, { method: body ? "POST" : "GET", headers: body ? { "Content-Type": "application/json" } : {}, body: body ? JSON.stringify(body) : undefined, cache: "no-store" });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) { const error = new Error(data.error || "Request failed"); error.code = data.code; error.fields = data.fields; throw error; }
  return data;
}

let currentPage = "home";
function showPage(page) {
  currentPage = page;
  document.querySelectorAll(".page").forEach(node => node.classList.toggle("active", node.id === `${page}-page`));
  document.querySelectorAll(".site-header nav button").forEach(node => node.classList.toggle("nav-active", node.dataset.page === page));
  if (page === "cart") renderCart();
  if (page === "checkout") renderCheckout();
  if (page === "orders") loadOrders();
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function rerenderCurrentPage() {
  if (currentPage === "cart") renderCart();
  if (currentPage === "checkout") renderCheckout();
  if (currentPage === "orders") renderOrders();
  if (currentPage === "payment" && state.paymentOrder) renderPayment(state.paymentOrder);
  if (currentPage === "order" && state.viewOrder) renderOrderDetail(state.viewOrder);
  if (currentPage === "confirmation" && state.confirmed) renderConfirmation(state.confirmed);
}

/* ------------------------------------------------------------ products */
function renderProducts() {
  $("#hero-garment").innerHTML = `<img src="/assets/hero.jpg?v=2" alt="Woman wearing Rojak Wardrobe clothing" onload="this.nextElementSibling.hidden=true" onerror="this.style.display='none'"><span class="garment-fallback">${garmentSvg("navy")}</span>`;
  const root = $("#product-grid"); root.replaceChildren();
  state.products.forEach(product => {
    const card = el("article", "product-card"); card.id = `card-${product.id}`;
    card.innerHTML = `<div class="product-image ${product.style}"><span class="tag">${product.tag}</span>${productImage(product)}</div>
      <div class="product-info"><h3></h3><div class="product-meta"></div><div class="colour-dots" aria-hidden="true"></div>
      <div class="product-price"><strong></strong></div>
      <div class="product-actions"><button type="button" class="primary add-cart">${t("add_to_cart")}</button><button type="button" class="secondary buy-now">${t("buy_now")}</button></div>
      <button type="button" class="link-button ask">${t("ask_about")}</button></div>`;
    card.querySelector("h3").textContent = product.name;
    card.querySelector(".product-meta").textContent = t("options_summary", { n: product.colours.length, sizes: `${product.sizes[0]}–${product.sizes[product.sizes.length - 1]}` });
    product.colours.forEach(colour => { const dot = el("i"); dot.style.background = colour.hex; dot.title = colour.name; card.querySelector(".colour-dots").append(dot); });
    card.querySelector("strong").textContent = `RM ${money(product.price)}`;
    card.querySelector(".add-cart").addEventListener("click", () => openProductDialog(product.id));
    card.querySelector(".buy-now").addEventListener("click", () => openProductDialog(product.id, null, "buy"));
    card.querySelector(".ask").addEventListener("click", () => openChat({ kind: "product", id: product.id, name: product.name, variant: product.colour, style: product.style }));
    root.append(card);
  });
}

/* Pop-up for choosing colour, size and quantity before adding to cart or buying. */
const picker = { product: null, colour: null, size: null, quantity: 1, mode: "cart" };

function renderProductDialog() {
  const product = picker.product;
  $("#pd-image").innerHTML = `<div class="product-image ${product.style}">${productImage(product)}</div>`;
  $("#pd-tag").textContent = product.tag;
  $("#pd-name").textContent = product.name;
  $("#pd-price").textContent = `RM ${money(product.price)}`;
  $("#pd-colour-name").textContent = picker.colour;
  $("#pd-photo-note").textContent = picker.colour === product.colour ? "" : `${t("photo_shows")} ${product.colour}`;
  const colours = $("#pd-colours"); colours.replaceChildren();
  product.colours.forEach(colour => {
    const swatch = el("button", "colour-swatch"); swatch.type = "button"; swatch.title = colour.name;
    swatch.setAttribute("role", "radio"); swatch.setAttribute("aria-label", colour.name); swatch.setAttribute("aria-checked", String(colour.name === picker.colour));
    swatch.setAttribute("aria-pressed", String(colour.name === picker.colour)); swatch.style.setProperty("--swatch", colour.hex);
    swatch.addEventListener("click", () => { picker.colour = colour.name; renderProductDialog(); });
    colours.append(swatch);
  });
  const sizes = $("#pd-sizes"); sizes.replaceChildren();
  product.sizes.forEach(size => {
    const chip = el("button", "size-chip", size); chip.type = "button";
    chip.setAttribute("role", "radio"); chip.setAttribute("aria-checked", String(size === picker.size)); chip.setAttribute("aria-pressed", String(size === picker.size));
    chip.addEventListener("click", () => { picker.size = size; $("#pd-error").textContent = ""; renderProductDialog(); });
    sizes.append(chip);
  });
  const chart = state.facts[product.id]?.size_chart || {};
  const guide = $("#pd-guide"); guide.replaceChildren();
  const table = el("table"); const head = el("tr");
  [t("size"), t("bust"), t("waist"), t("hip"), t("length")].forEach(h => head.append(el("th", "", h)));
  table.append(head);
  Object.entries(chart).forEach(([size, m]) => { const row = el("tr", size === picker.size ? "selected" : ""); [size, m.bust, m.waist, m.hip, m.length].forEach(v => row.append(el("td", "", String(v)))); table.append(row); });
  guide.append(table, el("small", "", t("cm_note")));
  $("#pd-qty").textContent = picker.quantity;
  $("#pd-add").classList.toggle("primary", picker.mode === "cart"); $("#pd-add").classList.toggle("secondary", picker.mode !== "cart");
  $("#pd-buy").classList.toggle("primary", picker.mode === "buy"); $("#pd-buy").classList.toggle("secondary", picker.mode !== "buy");
}

function openProductDialog(productId, colour = null, mode = "cart") {
  const product = state.products.find(p => p.id === productId);
  if (!product) return;
  Object.assign(picker, { product, colour: colour && product.colours.some(c => c.name === colour) ? colour : product.colour, size: null, quantity: 1, mode });
  $("#pd-error").textContent = ""; $("#pd-guide").hidden = true;
  renderProductDialog();
  const dialog = $("#product-dialog");
  if (!dialog.open) dialog.showModal();
}

async function confirmProductDialog(mode) {
  if (!picker.size) { $("#pd-error").textContent = t("choose_size"); return; }
  const { product, colour, size, quantity } = picker;
  try {
    const result = await api("/api/cart/add", { product_id: product.id, colour, size, quantity });
    state.cart = result.cart; renderCartBadge();
    $("#product-dialog").close();
    if (mode === "buy") showPage("checkout");
    else toast(`${t("added")} · ${product.name} (${colour}, ${size})`);
  } catch (error) { $("#pd-error").textContent = error.message; }
}

function focusProduct(productId, colour) {
  closeChat(); showPage("home");
  openProductDialog(productId, colour);
}

/* ------------------------------------------------------------ cart */
function renderCartBadge() { $("#cart-count").textContent = state.cart.item_count || 0; }

async function loadCart() {
  try { state.cart = await api("/api/cart"); renderCartBadge(); if (currentPage === "cart") renderCart(); if (currentPage === "checkout") renderCheckout(); } catch (_) {}
}

function summaryRows(root, cart) {
  root.replaceChildren();
  root.append(el("h2", "", t("order_summary")));
  const rows = [[t("subtotal"), `RM ${money(cart.subtotal)}`], [t("shipping"), cart.shipping ? `RM ${money(cart.shipping)}` : t("free")]];
  rows.forEach(([label, value]) => { const row = el("div", "summary-row"); row.append(el("span", "", label), el("strong", "", value)); root.append(row); });
  const total = el("div", "summary-row total"); total.append(el("span", "", t("total")), el("strong", "", `RM ${money(cart.total)}`)); root.append(total);
  if (cart.subtotal > 0) root.append(el("p", "summary-hint", cart.shipping ? t("free_hint", { amount: money(cart.free_shipping_from - cart.subtotal) }) : t("free_reached")));
}

function renderCart() {
  const lines = $("#cart-lines"), summary = $("#cart-summary");
  lines.replaceChildren();
  if (!state.cart.items.length) {
    const empty = el("div", "empty-state"); empty.append(el("h2", "", t("empty_cart")), el("p", "", t("empty_cart_sub")));
    const browse = el("button", "primary", t("browse")); browse.addEventListener("click", () => { showPage("home"); setTimeout(() => $("#collection").scrollIntoView({ behavior: "smooth" }), 200); });
    empty.append(browse); lines.append(empty); summary.hidden = true; return;
  }
  summary.hidden = false;
  state.cart.items.forEach(line => {
    const row = el("article", "cart-line");
    const art = el("div", `cart-thumb ${line.style}`); art.innerHTML = productImage(line, "attached-image");
    const info = el("div", "cart-info"); info.append(el("h3", "", line.name), el("p", "muted-line", `RM ${money(line.unit_price)}`));
    const controls = el("div", "cart-controls");
    const colourSelect = document.createElement("select"); colourSelect.setAttribute("aria-label", `${t("colour")} · ${line.name}`);
    line.colours.forEach(c => colourSelect.append(new Option(c, c, false, c === line.colour)));
    const sizeSelect = document.createElement("select"); sizeSelect.setAttribute("aria-label", `${t("size")} · ${line.name}`);
    line.sizes.forEach(s => sizeSelect.append(new Option(s, s, false, s === line.size)));
    const stepper = el("div", "qty-stepper");
    const minus = el("button", "", "−"), value = el("span", "qty-value", String(line.quantity)), plus = el("button", "", "+");
    minus.type = plus.type = "button"; minus.setAttribute("aria-label", "−"); plus.setAttribute("aria-label", "+");
    stepper.append(minus, value, plus);
    const label = (text, control) => { const wrap = el("label", "mini-field"); wrap.append(el("span", "", text), control); return wrap; };
    controls.append(label(t("colour"), colourSelect), label(t("size"), sizeSelect), label(t("qty"), stepper));
    const side = el("div", "cart-side"); side.append(el("strong", "", `RM ${money(line.line_total)}`));
    const remove = el("button", "link-button", t("remove")); remove.type = "button"; side.append(remove);
    const error = el("small", "line-error"); error.setAttribute("role", "alert");
    info.append(controls, error);
    const change = async (body) => {
      try { state.cart = await api("/api/cart/update", { line_id: line.id, ...body }); renderCartBadge(); renderCart(); }
      catch (failure) { error.textContent = failure.message; }
    };
    colourSelect.addEventListener("change", () => change({ colour: colourSelect.value }));
    sizeSelect.addEventListener("change", () => change({ size: sizeSelect.value }));
    minus.addEventListener("click", () => line.quantity > 1 ? change({ quantity: line.quantity - 1 }) : removeLine(line.id));
    plus.addEventListener("click", () => change({ quantity: line.quantity + 1 }));
    remove.addEventListener("click", () => removeLine(line.id));
    row.append(art, info, side); lines.append(row);
  });
  summaryRows(summary, state.cart);
  const checkout = el("button", "primary wide", t("checkout")); checkout.addEventListener("click", () => showPage("checkout")); summary.append(checkout);
}

async function removeLine(lineId) {
  try { state.cart = await api("/api/cart/remove", { line_id: lineId }); renderCartBadge(); renderCart(); } catch (error) { toast(error.message); }
}

/* ------------------------------------------------------------ checkout */
function renderStateOptions() {
  const select = $("#co-state"); if (!select) return;
  const current = select.value; select.replaceChildren(new Option(t("choose_state"), ""));
  state.states.forEach(name => select.append(new Option(name, name, false, name === current)));
}

function renderCheckout() {
  if (!state.cart.items.length) { showPage("cart"); return; }
  const summary = $("#checkout-summary");
  summaryRows(summary, state.cart);
  const list = el("ul", "summary-items");
  state.cart.items.forEach(line => list.append(el("li", "", `${line.quantity} × ${line.name} · ${line.colour} / ${line.size}`)));
  summary.insertBefore(list, summary.children[1]);
}

function showFieldErrors(fields) {
  document.querySelectorAll("#checkout-form .field-error").forEach(node => { node.textContent = ""; });
  document.querySelectorAll("#checkout-form [aria-invalid]").forEach(node => node.removeAttribute("aria-invalid"));
  Object.entries(fields || {}).forEach(([name, code]) => {
    const message = { required: t("required"), invalid_phone: t("invalid_phone"), invalid_email: t("invalid_email"), invalid_postcode: t("invalid_postcode") }[code] || t("required");
    const target = document.querySelector(`#checkout-form .field-error[data-for="${name}"]`);
    if (target) target.textContent = message;
    document.querySelector(`#checkout-form [name="${name}"]`)?.setAttribute("aria-invalid", "true");
  });
}

function validateCheckout(values) {
  const errors = {};
  if (values.name.trim().length < 2) errors.name = "required";
  if (!/^(?:\+?60|0)1\d{8,9}$/.test(values.phone.replace(/[\s-]/g, ""))) errors.phone = values.phone.trim() ? "invalid_phone" : "required";
  if (values.email.trim() && !/^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$/.test(values.email.trim())) errors.email = "invalid_email";
  if (values.address.trim().length < 5) errors.address = "required";
  if (values.city.trim().length < 2) errors.city = "required";
  if (!/^\d{5}$/.test(values.postcode.trim())) errors.postcode = values.postcode.trim() ? "invalid_postcode" : "required";
  if (!values.state) errors.state = "required";
  return errors;
}

async function submitCheckout(event) {
  event.preventDefault();
  const form = event.currentTarget, values = Object.fromEntries(new FormData(form).entries());
  const banner = $("#checkout-error"); banner.hidden = true;
  const errors = validateCheckout(values);
  showFieldErrors(errors);
  if (Object.keys(errors).length) { banner.textContent = t("fix_fields"); banner.hidden = false; form.querySelector("[aria-invalid]")?.focus(); return; }
  const button = $("#place-order"); button.disabled = true;
  try {
    const order = await api("/api/checkout", { details: values });
    state.cart = { items: [], item_count: 0, subtotal: 0, shipping: 0, total: 0 }; renderCartBadge();
    form.reset(); openPayment(order);
  } catch (error) {
    if (error.fields) showFieldErrors(error.fields);
    banner.textContent = error.code === "invalid_details" ? t("fix_fields") : error.message; banner.hidden = false;
  } finally { button.disabled = false; }
}

/* ------------------------------------------------------------ payment */
function openPayment(order) {
  state.paymentOrder = order; state.paymentMethod = order.payment_method || null;
  showPage("payment"); renderPayment(order);
}

async function openPaymentById(orderId) {
  try { openPayment(await api(`/api/orders/${encodeURIComponent(orderId)}`)); } catch (error) { toast(error.message); }
}

function orderSummary(root, order) {
  root.replaceChildren(); root.append(el("h2", "", t("order_summary")));
  const list = el("ul", "summary-items");
  order.items.forEach(item => list.append(el("li", "", `${item.quantity} × ${item.name} · ${item.colour} / ${item.size}`)));
  root.append(list);
  [[t("subtotal"), `RM ${money(order.subtotal)}`], [t("shipping"), order.shipping ? `RM ${money(order.shipping)}` : t("free")]].forEach(([a, b]) => {
    const row = el("div", "summary-row"); row.append(el("span", "", a), el("strong", "", b)); root.append(row);
  });
  const total = el("div", "summary-row total"); total.append(el("span", "", t("total")), el("strong", "", `RM ${money(order.total)}`)); root.append(total);
  if (order.address) { root.append(el("p", "summary-hint", `${t("deliver_to")}: ${order.customer_name}, ${order.address}`)); }
}

function renderPayment(order) {
  $("#payment-sub").textContent = t("pay_order", { id: order.id, total: money(order.total) });
  orderSummary($("#payment-summary"), order);
  const panel = $("#payment-panel"); panel.replaceChildren();
  const status = el("div", "status-line"); status.append(el("span", `status status-${order.status.replace(/\s+/g, "-").toLowerCase()}`, statusLabel(order.status)));
  panel.append(status);
  if (!order.can_pay) {
    panel.append(el("p", "notice", t("not_payable")));
    const view = el("button", "primary", t("view_orders")); view.addEventListener("click", () => showPage("orders")); panel.append(view); return;
  }
  const notice = el("div", "notice"); notice.setAttribute("role", "status"); notice.hidden = !order.payment_cancelled;
  notice.textContent = t("payment_cancelled"); panel.append(notice);
  const error = el("div", "form-error"); error.setAttribute("role", "alert"); error.hidden = true; panel.append(error);
  const methods = el("div", "method-list"); methods.setAttribute("role", "radiogroup");
  [["cod", "method_cod", "method_cod_sub", "💵"], ["fpx", "method_fpx", "method_fpx_sub", "🏦"], ["ewallet", "method_ewallet", "method_ewallet_sub", "📱"]].forEach(([value, title, sub, icon]) => {
    const option = el("label", "method-option");
    const input = document.createElement("input"); input.type = "radio"; input.name = "pay-method"; input.value = value; input.checked = state.paymentMethod === value;
    const text = el("span", "method-text"); text.append(el("strong", "", t(title)), el("small", "", t(sub)));
    option.append(input, el("span", "method-icon", icon), text);
    input.addEventListener("change", () => { state.paymentMethod = value; error.hidden = true; updatePayButton(); });
    methods.append(option);
  });
  panel.append(methods);
  const actions = el("div", "payment-actions");
  const pay = el("button", "primary", ""); pay.type = "button";
  const cancelPay = el("button", "secondary", t("cancel_payment")); cancelPay.type = "button";
  const cancelOrder = el("button", "link-button danger-text", t("cancel_order")); cancelOrder.type = "button";
  const updatePayButton = () => { pay.textContent = state.paymentMethod === "cod" ? t("confirm_cod") : (order.payment_cancelled ? t("retry_payment") + " · " : "") + t("pay_now", { total: money(order.total) }); };
  updatePayButton();
  pay.addEventListener("click", async () => {
    if (!state.paymentMethod) { error.textContent = t("choose_method"); error.hidden = false; return; }
    pay.disabled = true;
    try { const paid = await api("/api/orders/pay", { order_id: order.id, method: state.paymentMethod }); state.paymentOrder = null; renderConfirmation(paid); loadOrders(); }
    catch (failure) { error.textContent = failure.message; error.hidden = false; }
    finally { pay.disabled = false; }
  });
  cancelPay.addEventListener("click", async () => {
    try { const updated = await api("/api/orders/cancel-payment", { order_id: order.id, method: state.paymentMethod }); state.paymentOrder = updated; renderPayment(updated); loadOrders(); }
    catch (failure) { error.textContent = failure.message; error.hidden = false; }
  });
  cancelOrder.addEventListener("click", () => confirmCancel(order, updated => { state.paymentOrder = updated; renderOrderDetail(updated); showPage("order"); }));
  actions.append(pay, cancelPay, cancelOrder); panel.append(actions);
}

function renderConfirmation(order) {
  state.confirmed = order; showPage("confirmation");
  const panel = $("#confirmation-panel"); panel.replaceChildren();
  panel.append(el("div", "confirm-icon", "✓"), el("div", "kicker", order.id), el("h1", "", t("thank_you")));
  panel.append(el("p", "", order.status === "Confirmed" ? t("cod_text", { id: order.id, total: money(order.total) }) : t("paid_text", { id: order.id })));
  const details = el("div", "confirm-details");
  [[t("order_id"), order.id], [t("payment"), order.payment_status], [t("est_delivery"), order.eta || "—"], [t("total"), `RM ${money(order.total)}`]].forEach(([a, b]) => {
    const row = el("div", "summary-row"); row.append(el("span", "", a), el("strong", "", b)); details.append(row);
  });
  panel.append(details);
  const actions = el("div", "order-actions");
  const view = el("button", "primary", t("view_orders")); view.addEventListener("click", () => showPage("orders"));
  const shopMore = el("button", "", t("continue_shopping")); shopMore.addEventListener("click", () => showPage("home"));
  actions.append(view, shopMore); panel.append(actions);
}

/* ------------------------------------------------------------ orders */
async function loadOrders() {
  try { state.orders = (await api("/api/orders")).orders; renderOrders(); } catch (_) {}
}

function copyCode(code) {
  navigator.clipboard.writeText(code).then(() => toast(t("copied"))).catch(() => toast(code));
}

function statusBadge(order) {
  return el("span", `status status-${order.status.replace(/\s+/g, "-").toLowerCase()}`, statusLabel(order.status));
}

function renderOrders() {
  const root = $("#orders-list"); root.replaceChildren();
  if (!state.orders.length) { root.append(el("p", "empty-state", t("no_orders"))); return; }
  state.orders.forEach(order => {
    const card = el("article", "order-card");
    const info = el("div");
    info.append(statusBadge(order), el("h2", "", order.product), el("p", "order-sub", `${order.variant} · ${t("ordered")} ${order.date}`), el("strong", "", `RM ${money(order.total)}`));
    const codes = el("div", "order-codes");
    const idBox = el("span", "", t("order_id")); idBox.append(el("code", "", order.id));
    const parcel = el("span", "", t("parcel_code")); parcel.append(el("code", "", order.tracking || t("not_shipped")));
    codes.append(idBox, parcel); info.append(codes);
    const actions = el("div", "order-actions");
    const view = el("button", "view", t("view_details")); view.addEventListener("click", () => renderOrderDetail(order, true));
    actions.append(view);
    if (order.can_pay) { const pay = el("button", "primary-outline", t("payment_title")); pay.addEventListener("click", () => openPayment(order)); actions.append(pay); }
    if (order.can_cancel) { const cancel = el("button", "danger-outline", t("cancel_order")); cancel.addEventListener("click", () => confirmCancel(order, () => loadOrders())); actions.append(cancel); }
    const copy = el("button", "copy", t("copy_id")); copy.addEventListener("click", () => copyCode(order.id)); actions.append(copy);
    card.append(info, actions); root.append(card);
  });
}

function renderOrderDetail(order, navigate = false) {
  state.viewOrder = order;
  $("#order-title").textContent = order.id;
  const root = $("#order-detail"); root.replaceChildren();
  const card = el("div", "order-detail-card");
  const left = el("div");
  left.append(statusBadge(order), el("h2", "", order.product));
  const items = el("ul", "summary-items"); order.items.forEach(i => items.append(el("li", "", `${i.quantity} × ${i.name} · ${i.colour} / ${i.size} · RM ${money(i.unit_price)}`))); left.append(items);
  const cancelled = order.status === "Cancelled";
  const rows = [[t("order_id"), order.id], [t("parcel_code"), order.tracking || t("not_shipped")], [t("payment"), order.payment_status]];
  if (!cancelled) rows.push([t("est_delivery"), order.eta || "—"]);
  rows.push([t("total"), `RM ${money(order.total)}`]);
  if (order.address) rows.push([t("deliver_to"), `${order.customer_name}, ${order.address}`, "address"]);
  rows.forEach(([a, b, extra]) => { const row = el("div", "detail-row" + (extra ? " " + extra : "")); row.append(el("span", "", a), el("strong", "", b)); left.append(row); });
  const actions = el("div", "order-actions"); actions.style.marginTop = "24px";
  if (order.can_pay) { const pay = el("button", "primary", t("payment_title")); pay.addEventListener("click", () => openPayment(order)); actions.append(pay); }
  if (order.can_cancel) { const cancel = el("button", "danger-outline", t("cancel_order")); cancel.addEventListener("click", () => confirmCancel(order, updated => renderOrderDetail(updated))); actions.append(cancel); }
  const copy = el("button", "", t("copy_id")); copy.addEventListener("click", () => copyCode(order.id)); actions.append(copy);
  if (order.tracking) { const parcel = el("button", "", t("copy_parcel")); parcel.addEventListener("click", () => copyCode(order.tracking)); actions.append(parcel); }
  const support = el("button", "", t("ask_support"));
  support.addEventListener("click", () => openChat({ kind: "order", id: order.id, name: order.product, variant: order.variant, product_id: order.items[0]?.product_id }));
  actions.append(support); left.append(actions);
  const right = el("div"); right.append(el("h2", "", t("order_journey")));
  const timeline = el("div", "timeline"); (order.steps || []).forEach(step => timeline.append(el("div", "", step))); right.append(timeline);
  card.append(left, right); root.append(card);
  if (navigate || currentPage !== "order") showPage("order");
}

function confirmCancel(order, after) {
  const dialog = $("#confirm-dialog");
  $("#confirm-title").textContent = t("confirm_cancel_title");
  $("#confirm-text").textContent = t("confirm_cancel_text", { id: order.id, total: `RM ${money(order.total)}` });
  $("#confirm-yes").textContent = t("yes_cancel"); $("#confirm-no").textContent = t("keep_order");
  dialog.returnValue = "";
  dialog.onclose = async () => {
    if (dialog.returnValue !== "ok") return;
    try {
      const updated = await api("/api/orders/cancel", { order_id: order.id });
      toast(t("order_cancelled", { id: order.id }) + (updated.payment_status === "Refund pending" ? " " + t("refund_note") : ""));
      await loadOrders(); after && after(updated);
    } catch (error) { toast(error.message); await loadOrders(); }
  };
  dialog.showModal();
}

/* ------------------------------------------------------------ chat */
function saveChat() { window.ChatStore.save(localStorage, state); }

function resetChatState() {
  const fresh = window.ChatStore.fresh();
  state.messages = fresh.messages; state.lastOpen = 0; state.sessionId = fresh.sessionId; state.attachment = null;
  renderAttachment(); renderMessages();
  if ($("#chat-panel").classList.contains("open")) openChat();
}

function renderAttachment() {
  const box = $("#chat-attachment"); box.replaceChildren();
  const item = state.attachment; box.hidden = !item;
  if (!item) return;
  const card = el("div", "attached-card");
  const art = el("div", `attached-art ${item.style || "navy"}`);
  if (item.kind === "product") art.innerHTML = productImage(item, "attached-image"); else art.textContent = "▣";
  const info = el("div", "attached-info");
  info.append(el("span", "", item.kind === "order" ? t("order_enquiry") : t("product_enquiry")), el("strong", "", item.name), el("small", "", item.kind === "order" ? `${item.id} · ${item.variant}` : item.variant));
  const close = el("button", "attachment-remove", "×"); close.type = "button"; close.setAttribute("aria-label", "Remove attached item");
  close.addEventListener("click", () => { state.attachment = null; renderAttachment(); $("#chat-input").focus(); });
  card.append(art, info, close); box.append(card);
}

function previousCustomer(index) {
  return state.messages.slice(0, index).reverse().find(item => item.role === "customer");
}

function runAction(action, message, index) {
  const previous = previousCustomer(index);
  if (action.type === "send") return sendMessage(action.text);
  if (action.type === "line") return sendMessage(action.text);
  if (action.type === "correction") return sendMessage(action.text, previous?.attachment || null, { token: action.token, word: action.word });
  if (action.type === "edit") { $("#chat-input").value = action.text; $("#chat-input").focus(); return; }
  if (action.type === "staff") return showStaffForm(action, index);
  if (action.type === "product") return focusProduct(action.product_id, action.colour);
  if (action.type === "page") {
    closeChat();
    if (action.page === "payment") return openPaymentById(action.order_id);
    if (action.page === "order") return api(`/api/orders/${encodeURIComponent(action.order_id)}`).then(o => renderOrderDetail(o, true)).catch(e => toast(e.message));
    return showPage(action.page);
  }
}

function showStaffForm(action, index) {
  const existing = document.querySelector(`.staff-form[data-index="${index}"]`);
  if (existing) { existing.querySelector("textarea").focus(); return; }
  const form = el("form", "staff-form chat-form"); form.dataset.index = index;
  form.append(el("strong", "", t("staff_title")));
  const topic = document.createElement("select"); topic.setAttribute("aria-label", t("staff_topic"));
  [["missing_item", "topic_missing"], ["damaged", "topic_damaged"], ["refund", "topic_refund"], ["delivery", "topic_delivery"], ["other", "topic_other"]]
    .forEach(([value, key]) => topic.append(new Option(t(key), value, false, value === action.category)));
  const orderField = document.createElement("input"); orderField.placeholder = t("order_id"); orderField.value = action.order_id || ""; orderField.setAttribute("aria-label", t("order_id"));
  const message = document.createElement("textarea"); message.placeholder = t("staff_message"); message.required = true; message.maxLength = 2000; message.setAttribute("aria-label", t("staff_message"));
  const contact = document.createElement("input"); contact.placeholder = t("staff_contact"); contact.setAttribute("aria-label", t("staff_contact"));
  const submit = el("button", "", t("submit")); submit.type = "submit";
  form.append(topic, orderField, message, contact, submit);
  form.addEventListener("submit", async event => {
    event.preventDefault();
    try {
      const ticket = await api("/api/support", { category: topic.value, order_id: orderField.value.trim(), message: message.value, contact: contact.value });
      form.remove(); appendMessage("assistant", t("staff_sent", { id: ticket.id }), { type: "staff_sent", language: state.uiLang });
    } catch (error) { toast(error.message || t("could_not_save")); }
  });
  const anchor = document.querySelector(`[data-msg-index="${index}"]`);
  (anchor || $("#chat-messages")).after(form); message.focus();
}

function feedbackBlock(message, index) {
  const wrap = el("div", "feedback-wrap");
  const helpful = el("div", "helpful-prompt"); helpful.append(el("span", "", t("helpful")));
  const yes = el("button", "", t("yes")), no = el("button", "", t("no")); yes.type = no.type = "button";
  yes.addEventListener("click", () => helpful.replaceChildren(document.createTextNode(t("thanks_feedback"))));
  no.addEventListener("click", () => {
    helpful.replaceChildren(document.createTextNode(t("what_wrong")));
    const form = el("form", "feedback-form chat-form");
    const reason = document.createElement("select"); reason.setAttribute("aria-label", t("what_wrong"));
    [["wrong", "reason_wrong"], ["word", "reason_word"], ["other", "reason_other"]].forEach(([v, k]) => reason.append(new Option(t(k), v)));
    const better = document.createElement("textarea"); better.placeholder = t("better_answer"); better.maxLength = 2000;
    const slang = el("details", "slang-box"); slang.append(el("summary", "", t("suggest_word")));
    const term = document.createElement("input"); term.placeholder = t("word"); term.maxLength = 30;
    const meaning = document.createElement("input"); meaning.placeholder = t("meaning"); meaning.maxLength = 80;
    slang.append(term, meaning);
    reason.addEventListener("change", () => { slang.open = reason.value === "word"; });
    const submit = el("button", "", t("submit")); submit.type = "submit";
    const staff = el("button", "secondary-chip", t("contact_staff")); staff.type = "button";
    staff.addEventListener("click", () => showStaffForm({ category: "other" }, index));
    form.append(reason, better, slang, submit, staff);
    form.addEventListener("submit", async event => {
      event.preventDefault();
      const question = previousCustomer(index)?.text || "";
      try {
        await api("/api/feedback", { kind: "unhelpful", question, correction: better.value, reason: reason.value, answer: message.text });
        if (term.value.trim() && meaning.value.trim()) await api("/api/feedback", { kind: "slang", question, slang_term: term.value, slang_meaning: meaning.value });
        form.replaceWith(el("p", "feedback-done", t("feedback_saved")));
      } catch (error) { toast(error.message || t("could_not_save")); }
    });
    wrap.append(form); reason.focus();
  });
  helpful.append(yes, no); wrap.append(helpful);
  return wrap;
}

function renderMessages() {
  const root = $("#chat-messages"); root.replaceChildren();
  root.append(el("div", "date-chip", "Rojak Wardrobe"));
  const lastGreeting = state.messages.findLastIndex(message => message.quickReplies);
  const promptVisible = lastGreeting >= 0 && !state.messages.slice(lastGreeting + 1).some(message => message.role === "customer");
  const lastIndex = state.messages.length - 1;
  state.messages.forEach((message, index) => {
    const row = el("div", `msg ${message.role}`); row.dataset.msgIndex = index;
    const icon = el("span", "msg-icon", message.role === "customer" ? "👤" : "✳");
    const bubble = el("div", "bubble");
    if (message.attachment) {
      const mini = el("div", "sent-attachment");
      const thumb = el("div", `sent-thumb ${message.attachment.style || "navy"}`);
      if (message.attachment.kind === "product") thumb.innerHTML = productImage(message.attachment, "attached-image"); else thumb.textContent = "▣";
      const info = el("div"); info.append(el("strong", "", message.attachment.name), el("small", "", message.attachment.kind === "order" ? message.attachment.id : message.attachment.variant));
      mini.append(thumb, info); bubble.append(mini);
    }
    bubble.append(el("div", "bubble-answer", message.text));
    if (message.details) bubble.append(el("div", "bubble-details", message.details));
    if (message.source === "shop") bubble.append(el("div", "source-tag", t("shop_info")));
    if (message.role === "customer") row.append(bubble, icon); else row.append(icon, bubble);
    root.append(row);
    if (index === lastGreeting && promptVisible) {
      const choices = el("div", "quick-replies");
      ["quick_1", "quick_2", "quick_3", "quick_4"].forEach(key => { const button = el("button", "", t(key)); button.addEventListener("click", () => sendMessage(t(key))); choices.append(button); });
      root.append(choices);
    }
    if (message.evidence?.length) {
      const details = el("details", "evidence");
      details.append(el("summary", "", t("view_reviews", { n: message.evidence.length })));
      if (message.evidenceNote === "general") details.append(el("p", "evidence-note", t("general_reviews")));
      message.evidence.forEach(hit => details.append(el("blockquote", "", `${hit.rating ?? "–"}★  ${hit.review}`)));
      root.append(details);
    }
    // Older questions keep only links (pages, products, staff); their answer buttons disappear once the chat moves on.
    const actions = (message.actions || []).filter(a => index === lastIndex || ["page", "product", "staff"].includes(a.type));
    if (message.role === "assistant" && actions.length) {
      const choices = el("div", "quick-replies action-choices");
      actions.forEach(action => {
        const button = el("button", action.type === "staff" ? "staff-chip" : action.type === "page" || action.type === "product" ? "page-chip" : "", action.label);
        button.type = "button"; button.addEventListener("click", () => runAction(action, message, index)); choices.append(button);
      });
      root.append(choices);
    } else if (message.role === "assistant" && message.type === "clarify" && message.suggestions?.length && index === lastIndex) {
      const choices = el("div", "quick-replies action-choices");
      message.suggestions.forEach(option => {
        const button = el("button", "", option.label); button.type = "button";
        button.addEventListener("click", () => sendMessage(message.language === "ms" ? `Saya nak tahu tentang ${option.label}` : `Tell me about ${option.label}`, previousCustomer(index)?.attachment || null));
        choices.append(button);
      });
      root.append(choices);
    }
    if (message.role === "assistant" && index > 0 && ["reviews", "order", "catalogue", "catalogue_price", "sentiment", "insufficient", "shop_fact", "policy", "payment_policy", "recommendation", "cart", "complaint", "uncertain", "guide", "comparison", "recommendation_info"].includes(message.type)) {
      root.append(feedbackBlock(message, index));
    }
  });
  root.scrollTop = root.scrollHeight;
}

function appendMessage(role, text, extra = {}) {
  state.messages.push({ role, text, ...extra }); saveChat(); renderMessages();
}

function openChat(attachment = null) {
  const now = Date.now();
  if (!state.messages.length || now - state.lastOpen > 30 * 60 * 1000) appendMessage("assistant", t("greeting"), { quickReplies: true });
  state.lastOpen = now; saveChat(); renderMessages();
  $("#chat-panel").classList.add("open"); $("#chat-panel").setAttribute("aria-hidden", "false");
  $("#floating-chat").hidden = true;
  if (attachment) {
    state.attachment = attachment; renderAttachment();
    appendMessage("assistant", attachment.kind === "order" ? t("ask_order", { id: attachment.id }) : t("ask_product", { name: attachment.name }));
  }
  $("#chat-input").focus();
}

function closeChat() {
  discardVoice();
  $("#chat-panel").classList.remove("open"); $("#chat-panel").setAttribute("aria-hidden", "true");
  $("#floating-chat").hidden = false;
}

async function sendMessage(preset = null, contextOverride = null, correction = null) {
  const input = $("#chat-input"); const text = (preset || input.value).trim();
  if (!text) return;
  const attached = contextOverride || state.attachment;
  input.value = ""; appendMessage("customer", text, attached ? { attachment: attached } : {});
  state.attachment = null; renderAttachment();
  const send = $("#send-button"); send.disabled = true;
  try {
    const data = await api("/api/chat", { message: text, session_id: state.sessionId, ui_lang: state.uiLang, confirm_correction: correction,
      context: attached ? { kind: attached.kind, id: attached.id, variant: attached.variant } : null });
    appendMessage("assistant", data.reply, { details: data.details || "", evidence: data.evidence || [], evidenceNote: data.evidence_note || null, actions: data.actions || [],
      suggestions: data.suggestions || [], type: data.type, language: data.language, source: data.source || null, intent: data.intent });
    if ((data.refresh || []).includes("cart")) loadCart();
    if ((data.refresh || []).includes("orders")) { loadOrders(); if (state.paymentOrder) openPaymentById(state.paymentOrder.id); }
  } catch (_) { appendMessage("assistant", t("connection_error"), { type: "error" }); }
  finally { send.disabled = false; input.focus(); }
}

/* ------------------------------------------------------------ voice (Malaysian Whisper) */
function setVoiceStatus(text) { $("#voice-status").textContent = text; }

function startVoiceMeter(stream) {
  const AudioContext = window.AudioContext || window.webkitAudioContext;
  if (!AudioContext) return;
  try {
    const context = new AudioContext(); state.audioContext = context;
    const source = context.createMediaStreamSource(stream);
    const analyser = context.createAnalyser(); analyser.fftSize = 256;
    source.connect(analyser);
    const levels = new Uint8Array(analyser.frequencyBinCount);
    const bars = [...document.querySelectorAll(".voice-wave i")];
    bars.forEach(bar => { bar.style.animation = "none"; });
    const update = () => {
      if (!state.recording) return;
      analyser.getByteFrequencyData(levels);
      const volume = levels.reduce((sum, value) => sum + value, 0) / levels.length;
      bars.forEach((bar, index) => { bar.style.height = `${Math.min(20, 4 + volume * (.22 + index * .05))}px`; });
      state.meterFrame = requestAnimationFrame(update);
    };
    update();
  } catch (_) { /* The CSS listening animation remains available. */ }
}

function stopVoiceMeter() {
  if (state.meterFrame) cancelAnimationFrame(state.meterFrame);
  state.meterFrame = null;
  if (state.audioContext) state.audioContext.close().catch(() => {});
  state.audioContext = null;
  document.querySelectorAll(".voice-wave i").forEach(bar => { bar.style.animation = ""; bar.style.height = ""; });
}

function stopVoice() {
  if (!state.recording) return;
  state.recording = false;
  stopVoiceMeter();
  $("#voice-preview").classList.remove("listening");
  $("#voice-button").classList.remove("recording");
  $("#voice-button").setAttribute("aria-pressed", "false");
  $("#voice-button").setAttribute("aria-label", "Speak a question");
  setVoiceStatus("Processing recording…");
  if (state.recorder?.state === "recording") state.recorder.stop();
  state.voiceStream?.getTracks().forEach(track => track.stop());
  state.voiceStream = null;
}

function discardVoice() {
  state.voiceSession++;
  if (state.recording) stopVoice();
  if (state.audioUrl) URL.revokeObjectURL(state.audioUrl);
  state.audioUrl = null; state.voiceText = "";
  $("#voice-playback").pause(); $("#voice-playback").removeAttribute("src"); $("#voice-playback").hidden = true;
  $("#voice-preview").hidden = true;
  $("#voice-preview").classList.remove("listening", "transcribing", "ready", "voice-error");
}

async function startVoice() {
  if (state.recording) { stopVoice(); return; }
  if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) { toast("Audio recording is unavailable in this browser"); return; }
  discardVoice();
  const session = state.voiceSession;
  let stream;
  try { stream = await navigator.mediaDevices.getUserMedia({ audio: true }); }
  catch (_) { toast("Microphone permission is needed to record your voice"); return; }
  if (session !== state.voiceSession) { stream.getTracks().forEach(track => track.stop()); return; }
  let recorder;
  try { recorder = new MediaRecorder(stream); }
  catch (_) { stream.getTracks().forEach(track => track.stop()); toast("Audio recording is unavailable in this browser"); return; }
  state.voiceStream = stream; state.recording = true;
  $("#voice-preview").hidden = false; $("#voice-preview").classList.add("listening");
  $("#voice-button").classList.add("recording"); $("#voice-button").setAttribute("aria-pressed", "true"); $("#voice-button").setAttribute("aria-label", "Stop voice recording");
  $("#voice-transcript").textContent = "Speak now. Your words will appear here.";
  setVoiceStatus("Listening… tap the mic to stop");
  startVoiceMeter(stream);
  const chunks = [];
  state.recorder = recorder;
  recorder.ondataavailable = event => { if (event.data.size) chunks.push(event.data); };
  recorder.onstop = async () => {
    if (session !== state.voiceSession) return;
    if (!chunks.length) { setVoiceStatus("No audio was captured. Try again."); return; }
    if (state.audioUrl) URL.revokeObjectURL(state.audioUrl);
    const clip = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
    state.audioUrl = URL.createObjectURL(clip);
    const playback = $("#voice-playback"); playback.src = state.audioUrl; playback.hidden = false;
    $("#voice-preview").classList.add("transcribing");
    setVoiceStatus("Transcribing your recording…");
    $("#voice-transcript").textContent = "Whisper is processing your English, BM or mixed-language speech. This may take a moment.";
    try {
      const dataUrl = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result);
        reader.onerror = () => reject(new Error("Could not read the recording"));
        reader.readAsDataURL(clip);
      });
      const audio = String(dataUrl).split(",")[1] || "";
      const response = await fetch("/api/transcribe", { method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify({audio}) });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || "Whisper transcription failed");
      if (session !== state.voiceSession) return;
      $("#voice-preview").classList.remove("transcribing");
      $("#voice-preview").classList.add("ready");
      state.voiceText = result.text || "";
      $("#voice-transcript").textContent = state.voiceText || "No speech detected.";
      if (state.voiceText) {
        // The transcript goes into the message box so the customer can fix recognition mistakes before sending.
        $("#chat-input").value = state.voiceText;
        $("#chat-input").focus();
        setVoiceStatus("Transcript ready");
      } else {
        setVoiceStatus("No speech detected · try recording again");
      }
    } catch (error) {
      if (session !== state.voiceSession) return;
      $("#voice-preview").classList.remove("transcribing");
      $("#voice-preview").classList.add("voice-error");
      $("#voice-transcript").textContent = error.message;
      setVoiceStatus("Transcription failed");
    }
  };
  recorder.start();
}

/* ------------------------------------------------------------ start-up */
async function init() {
  applyLanguage();
  try {
    const data = await api("/api/catalog");
    state.products = data.products; state.orders = data.orders; state.cart = data.cart; state.facts = data.facts; state.states = data.states;
    renderStateOptions(); renderProducts(); renderOrders(); renderCartBadge();
  } catch (_) { toast(t("could_not_load")); }
  window.ChatStore.watch(window, resetChatState);
  document.querySelectorAll("[data-page]").forEach(button => button.addEventListener("click", () => { closeChat(); showPage(button.dataset.page); }));
  document.querySelectorAll("input[name=ui-lang]").forEach(input => input.addEventListener("change", () => setLanguage(input.value)));
  const settingsButton = $("#settings-button"), settingsPanel = $("#settings-panel");
  settingsButton.addEventListener("click", event => {
    event.stopPropagation(); settingsPanel.hidden = !settingsPanel.hidden; settingsButton.setAttribute("aria-expanded", String(!settingsPanel.hidden));
  });
  document.addEventListener("click", event => { if (!settingsPanel.hidden && !settingsPanel.contains(event.target)) { settingsPanel.hidden = true; settingsButton.setAttribute("aria-expanded", "false"); } });
  $("#checkout-form").addEventListener("submit", submitCheckout);
  $("#pd-close").addEventListener("click", () => $("#product-dialog").close());
  $("#product-dialog").addEventListener("click", event => { if (event.target.id === "product-dialog") $("#product-dialog").close(); });
  $("#pd-minus").addEventListener("click", () => { picker.quantity = Math.max(1, picker.quantity - 1); renderProductDialog(); });
  $("#pd-plus").addEventListener("click", () => { picker.quantity = Math.min(10, picker.quantity + 1); renderProductDialog(); });
  $("#pd-guide-toggle").addEventListener("click", () => { $("#pd-guide").hidden = !$("#pd-guide").hidden; });
  $("#pd-add").addEventListener("click", () => confirmProductDialog("cart"));
  $("#pd-buy").addEventListener("click", () => confirmProductDialog("buy"));
  $("#guest-entry").addEventListener("click", () => { document.body.classList.remove("role-gate"); $("#login-screen").setAttribute("aria-hidden", "true"); });
  $("#return-login").addEventListener("click", () => {
    closeChat(); showPage("home");
    document.body.classList.add("role-gate"); $("#login-screen").setAttribute("aria-hidden", "false");
    $("#admin-entry-form").hidden = true; $("#admin-entry-text").value = "";
  });
  $("#admin-entry").addEventListener("click", () => { $("#admin-entry-form").hidden = false; $("#admin-entry-text").focus(); });
  $("#admin-entry-form").addEventListener("submit", async event => {
    event.preventDefault();
    const error = $("#admin-entry-error"), button = $("#admin-entry-form button[type=submit]");
    error.hidden = true; button.disabled = true;
    try { await api("/api/admin/login", { password: $("#admin-entry-text").value }); window.location.href = "/admin"; }
    catch (failure) { error.textContent = failure.message; error.hidden = false; $("#admin-entry-text").focus(); }
    finally { button.disabled = false; }
  });
  if (new URLSearchParams(window.location.search).has("admin")) $("#admin-entry-form").hidden = false;
  ["#header-support", "#floating-chat", "#band-support", "#story-support"].forEach(selector => $(selector).addEventListener("click", () => openChat()));
  $("#hero-shop").addEventListener("click", () => $("#collection").scrollIntoView({ behavior: "smooth" }));
  $("#chat-back").addEventListener("click", closeChat); $("#chat-close").addEventListener("click", closeChat);
  $("#send-button").addEventListener("click", () => sendMessage());
  $("#chat-input").addEventListener("keydown", event => { if (event.key === "Enter") { event.preventDefault(); sendMessage(); } });
  $("#voice-button").addEventListener("click", startVoice);
  $("#voice-discard").addEventListener("click", discardVoice);
  document.addEventListener("keydown", event => { if (event.key === "Escape" && !$("#confirm-dialog").open && !$("#product-dialog").open) closeChat(); });
}

init();
