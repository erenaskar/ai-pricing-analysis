# Veri Sözlüğü

Bu belge, projede kullanılan iki tablonun her sütununu açıklar: ne anlama geldiğini, tipini, birimini ve analizde dikkat edilmesi gerekenleri.

- **Kaynak:** Kaggle, *AI Models Pricing & Price History (2023–2026)*. Veri, LiteLLM'in model fiyat ve bağlam penceresi listesinden üretilmiş (MIT lisansı, `data/raw/LICENSE_LiteLLM_source_data.txt`).
- **Veri tarihi:** Eylül 2026
- **Son güncelleme:** 23 Aralık 2026 (`01_ilk_bakis` ve `02_eksik_degerler` bulgularına göre)

> Notlar sütununda **(dış bilgi)** yazan ifadeler veriden değil, dış kaynaklardan geliyor. **(doğrulanacak)** yazanlar henüz notebook'ta kontrol edilmedi.

---

## İçindekiler

1. [Önce bunları oku](#1-önce-bunları-oku)
2. [`ai_models_2026.csv`](#2-ai_models_2026csv)
3. [`ai_model_price_history.csv`](#3-ai_model_price_historycsv)
4. [Bilinen veri sorunları](#4-bilinen-veri-sorunları)

---

## 1. Önce bunları oku

### Gözlem birimi: Bir satır neyi temsil ediyor?

| Tablo | Bir satır = | Anahtar |
|---|---|---|
| `ai_models_2026.csv` | Bir modelin, bir sağlayıcıda, belirli bir seçenekle (bölge, kalite, çözünürlük, batch…) satışa sunulmuş hâli. Bir **liste kaydı**, bir model değil. | `model_id` |
| `ai_model_price_history.csv` | Bir liste kaydının bir haftadaki fiyatı. | `week_start` + `model_id` |

Aynı model birden fazla satırda geçebilir. Örneğin `gpt-image-2` 4 sağlayıcıda 22 satır. Satırların ortalamasını almak, çok satırı olan modelleri fazla ağırlıklandırır. Hesaplamadan önce "neyin ortalaması?" sorusunu sor.

### Tablolar bir katalog, kullanım kaydı değil

Satırlar "bu ürün ne kadar tutuyor, neler yapabiliyor?" sorusuna cevap veriyor. Kimin, ne zaman, neyi kullandığına dair bilgi yok.

### Gizli eksik değerler

`isna()` ile yakalanmayan, ama aslında "bilinmiyor" anlamına gelen değerler:

| Sütun | Gizli eksik değer | Açıklama |
|---|---|---|
| `developer_country` | `"Unknown"` | 255 satır |
| Fiyat sütunları | `0` | Sıfır her zaman "bedava" değil. Bazıları eksik veri olabilir. Ayrıntı: `input_price_per_1m_tokens` |
| `supports_*` sütunları | `False` | "Desteklemiyor" ya da "bilgi girilmemiş" olabilir |
| `deprecation_date` | `2098-12-31` | Yer tutucu değer |

### Sıfır fiyatın dört anlamı

| Anlamı | Örnek |
|---|---|
| Gerçekten bedava | OpenRouter `:free` sürümleri |
| Token ücreti yok, başka maliyet var | Ollama, Lemonade (yerel), SageMaker (kiralık sunucu) **(dış bilgi)** |
| Uygulanamaz | Rerank modelleri, görsel başına fiyatlanan modeller, embedding çıkış fiyatı |
| Eksik veri olabilir | GigaChat-2-Pro/Max, Volcengine sohbet modelleri **(doğrulanacak)** |

---

## 2. `ai_models_2026.csv`

4.403 satır × 31 sütun. Eylül 2026 itibarıyla anlık durum.

### Kimlik ve kategori sütunları

| Sütun | Tip | Anlamı | Eksik | Notlar |
|---|---|---|---|---|
| `model_id` | str | Liste kaydının benzersiz kimliği. Çoğunlukla `sağlayıcı/…/model` biçiminde. | %0 | Benzersiz (4.403). İçinde bölge (`azure/eu/`), kalite ve çözünürlük (`fal_ai/high/1920-x-1080/`) ya da seçenek (`:free`, `:batch`) bilgisi olabilir. |
| `model_name` | str | Modelin adı | 1 satır | 2.265 farklı değer. Küçük harfe çevrilince 2.138, Kaggle'daki sayı bu. Aynı model farklı yazılmış olabilir (`gpt-image-2` / `openai/gpt-image-2`). |
| `developer` | str | Modeli geliştiren şirket | %0 | 51 farklı geliştirici |
| `developer_country` | str | Geliştiricinin ülkesi | %0 | 12 değer. **255 satır `"Unknown"`** (gizli eksik). |
| `provider` | str | Modeli API ile sunan sağlayıcı | %0 | 133 farklı sağlayıcı. Geliştiriciyle aynı olmak zorunda değil (ör. OpenAI modeli Azure'da). |
| `mode` | str | Modelin türü | %0 | 14 tür: `chat` (3.340), `image_generation`, `embedding`, `responses`, `audio_transcription`, `realtime`, `video_generation`, `audio_speech`, `completion`, `image_edit`, `rerank`, `search`, `ocr`, `moderation`. **Bazı kayıtlarda yanlış:** Gemini'deki 6 Lyria modeli `chat` olarak girilmiş, ama ses modeli. |

### Token fiyatları

Birim: **ABD doları / 1 milyon token**

| Sütun | Tip | Anlamı | Eksik | Notlar |
|---|---|---|---|---|
| `input_price_per_1m_tokens` | float | Modele gönderilen metnin fiyatı | %17,1 | Medyan 0,55 $, ortalama 1,90 $ (sağa çarpık, **medyan kullan**). En yüksek 150 $ (`o1-pro`, gerçek). `image_edit`, `search`, `video_generation` türlerinde hiç yok (yapısal eksik). 157 satırda **0** (bkz. [sıfır fiyat](#sıfır-fiyatın-dört-anlamı)). **Hata:** Cohere `embed-multilingual-light-v3.0` 100 $ görünüyor, doğrusu 0,10 $. |
| `output_price_per_1m_tokens` | float | Modelin ürettiği metnin fiyatı | %17,4 | Medyan 1,60 $, giriş fiyatının yaklaşık 3 katı. En yüksek 600 $ (`o1-pro`). **Embedding modellerinde anlamsız** (metin üretmezler), çoğunda 0, bazılarında NaN: aynı anlam iki farklı şekilde kaydedilmiş. |
| `cached_input_price_per_1m_tokens` | float | Önbelleğe alınmış (daha önce gönderilmiş) metnin fiyatı | %62,1 | Normal giriş fiyatından çok daha ucuz. Aynı satırlarda medyan oran yaklaşık 0,1 **(doğrulanacak)**. `supports_prompt_caching` ile tutarsız satırlar var **(doğrulanacak)**. |
| `batch_input_price_per_1m_tokens` | float | Toplu (batch) işlemde giriş fiyatı | %91,7 | Medyanı (0,875 $) normal giriş medyanından yüksek görünüyor, çünkü sadece pahalı modellerin bir alt kümesinde var. **Farklı alt kümelerin özetlerini karşılaştırma.** Aynı satırlarda normal fiyatın yaklaşık yarısı **(doğrulanacak)**. |
| `batch_output_price_per_1m_tokens` | float | Toplu işlemde çıkış fiyatı | %92,1 | Yukarıdakiyle aynı uyarı |

### Diğer fiyat birimleri

| Sütun | Tip | Birim | Anlamı | Eksik | Notlar |
|---|---|---|---|---|---|
| `price_per_image` | float | $ / görsel | Üretilen ya da düzenlenen görsel başına fiyat | %92,6 | `image_edit` modellerinin hepsinde, `image_generation` modellerinin 281/405'inde var. **Sadece görsel değil:** Lyria (müzik) modellerinin fiyatı da burada (0,04 $ / 0,08 $). "Üretilen şey başına" gibi kullanılmış. Fiyat kalite ve çözünürlüğe göre çok değişiyor (`gpt-image-2`, fal_ai: 0,005 $ – 0,401 $). |
| `input_price_per_second` | float | $ / saniye | Giriş sesi ya da videosunun saniye başına fiyatı | %97,5 | Çoğunlukla ses tanıma (`audio_transcription`) modelleri. Değerler çok küçük (medyan 0,0001 $): 3 ondalıkla gösterilince `0.000` görünür. |
| `output_price_per_second` | float | $ / saniye | Üretilen ses ya da videonun saniye başına fiyatı | %99,0 | Sadece 45 satırda var |

### Bağlam penceresi

Birim: **token**

| Sütun | Tip | Anlamı | Eksik | Notlar |
|---|---|---|---|---|
| `max_input_tokens` | float | Modelin tek seferde okuyabileceği en fazla token | %17,5 | Medyan 200.000. En büyük 10.485.760 (Llama 4 Scout, gerçek. "10M" bazı kayıtlarda 10.000.000, bazılarında 10 × 1024 × 1024 yazılmış). En küçük 77 (CLIP metin kodlayıcısının sınırı, gerçek olabilir **(dış bilgi)**). Tam sayı olmalı ama eksik değerler yüzünden `float`. |
| `max_output_tokens` | float | Modelin tek seferde üretebileceği en fazla token | %18,4 | **36 satırda giriş limitinden büyük**, şüpheli. Vertex AI'daki 2 Llama 4 Scout kaydında 10.000.000 (giriş limiti çıkışa kopyalanmış olabilir). Görsel modellerinde anlamsız (ör. 77). |

### Yetenek bayrakları

12 sütun, hepsi **bool** (True/False), eksik değer **görünmüyor**.

⚠️ **Bu sütunlarda "bilinmiyor" seçeneği yok.** Kanıtlar, girilmemiş bilginin False olarak kaydedildiğini gösteriyor. Örnek: `azure/eu/gpt-5` ile `azure/eu/gpt-5-2025-08-07` aynı bölgede, aynı fiyatta, ama ilkinde bütün bayraklar False, ikincisinde True. Kaynakta bayraklar isteğe bağlı, girilmeyenler False dönüyor **(dış bilgi: LiteLLM belgeleri)**. Yüzdeleri **alt sınır** olarak oku.

| Sütun | Anlamı | True % (tümü) | True % (chat) |
|---|---|---|---|
| `supports_vision` | Görsel okuyabiliyor | 39,7 | 41,9 |
| `supports_function_calling` | Araç / fonksiyon çağırabiliyor | 59,6 | 73,1 |
| `supports_reasoning` | Akıl yürütme modu var | 39,5 | 49,2 |
| `supports_prompt_caching` | İstem önbelleğe alınabiliyor | 30,8 | 38,1 |
| `supports_pdf_input` | PDF okuyabiliyor | 16,5 | 18,8 |
| `supports_web_search` | Web araması yapabiliyor | 12,5 | 13,1 |
| `supports_audio_input` | Ses girişi kabul ediyor | 4,7 | 4,0 |
| `supports_audio_output` | Ses üretebiliyor | 1,6 | 0,5 |
| `supports_video_input` | Video girişi kabul ediyor | 2,7 | 3,4 |
| `supports_response_schema` | Belirli bir yapıda (ör. JSON şeması) cevap verebiliyor | 40,6 | 50,9 |
| `supports_computer_use` | Bilgisayar kullanabiliyor (ekran görüp tıklama) | 5,6 | 7,3 |
| `supports_system_messages` | `system` rolündeki talimat mesajını kabul ediyor | 15,2 | 17,8 |

Diğer notlar:

- 1.244 satırda (sohbet modellerinde 649) 12 bayrağın hepsi False.
- `supports_system_messages` sohbet modellerinde %17,8, gerçekçi değil.
- Adıyla çelişen bayraklar var: `azure/eu/computer-use-preview` → `supports_computer_use` = False. `azure/eu/o3…` → `supports_reasoning` = False.

### Tarih ve kaynak sütunları

| Sütun | Tip | Anlamı | Eksik | Notlar |
|---|---|---|---|---|
| `deprecation_date` | str | Modelin kullanımdan kaldırılacağı tarih | %85,4 | Boş = kaldırılma tarihi açıklanmamış (yapısal eksik). Aralık: 2024-08-22 – **2098-12-31**. 2098 bir yer tutucu, 4 satırda var (hepsi OpenRouter). Bazı tarihler veri tarihinden önce: kaldırılmış ama listede duran modeller. Metin olarak okunuyor, tarihe çevrilmeli. |
| `first_listed_week` | str | Kaydın kaynakta ilk göründüğü hafta | %0,1 | **Modelin çıkış tarihi değil**, kaynağa eklendiği hafta. En erken değer 2023-09-18, yani geçmiş verisinin başlangıcı. Bu tarihi taşıyan kayıtlar "o hafta veya daha önce" eklenmiş demek. Metin olarak okunuyor, tarihe çevrilmeli. |
| `source_url` | str | Fiyat bilgisinin alındığı sayfa | %32,8 | Analizde kullanılmıyor |

---

## 3. `ai_model_price_history.csv`

167.787 satır × 9 sütun. 18 Eylül 2023 – 28 Eylül 2026 arasında haftalık. Sadece token ile fiyatlanan metin ve embedding modellerini içeriyor.

| Sütun | Tip | Anlamı | Eksik | Notlar |
|---|---|---|---|---|
| `week_start` | str | Haftanın başlangıç günü (pazartesi) | %0 | 157 hafta. **2 hafta eksik: 2023-10-02 ve 2023-12-18.** Metin olarak okunuyor, tarihe çevrilmeli. |
| `model_id` | str | Liste kaydının kimliği | %0 | 4.297 farklı kayıt. Son haftada 3.500'ü var, yaklaşık 800 kayıt listeden çıkmış. Biçimi anlık tablodakiyle her zaman aynı olmayabilir **(doğrulanacak)**. |
| `model_name` | str | Modelin adı | 42 satır | 2.271 farklı değer |
| `developer` | str | Geliştirici | %0 | 43 farklı geliştirici |
| `provider` | str | Sağlayıcı | %0 | 103 farklı sağlayıcı |
| `mode` | str | Tür | %0 | Sadece 4 tür: `chat`, `embedding`, `completion`, `responses` |
| `input_price_per_1m_tokens` | float | Giriş fiyatı, $ / 1M token | %0,6 | **Hata:** 4 watsonx modeli 2025-10-06 haftasında 250 $ görünüyor, ertesi hafta 0,20–0,35 $. **Hata:** Cohere `embed-multilingual-light-v3.0` ilk haftasından beri 100 $ (doğrusu 0,10 $). |
| `output_price_per_1m_tokens` | float | Çıkış fiyatı, $ / 1M token | %0,7 | Aynı watsonx hatası: 1.000 $ |
| `max_input_tokens` | float | Bağlam penceresi, token | %8,0 | |

⚠️ **Kapsam zamanla değişiyor.** Haftalık satır sayısı 65'ten (Eylül 2023) 3.500'e (Eylül 2026) çıkıyor. Bu artış dünyadaki model sayısından çok kaynağın kapsamının büyümesini yansıtıyor olabilir. Haftalık medyan gibi hesaplar her hafta **farklı bir model kümesi** üzerinden yapılmış olur. Fiyat düşüşü ile listeye ucuz model eklenmesini ayırmak gerekir.

---

## 4. Bilinen veri sorunları

Temizleme aşamasında (`03_temizleme`) ele alınacaklar:

| # | Sorun | Tablo | Önerilen işlem |
|---|---|---|---|
| 1 | Cohere `embed-multilingual-light-v3.0`: 100 $ (birim hatası, doğrusu 0,10 $) | İkisi de | Düzelt, belgele |
| 2 | 4 watsonx modeli, 2025-10-06: 250 $ / 1.000 $ | history | Düzelt ya da çıkar |
| 3 | `developer_country` = `"Unknown"` (255) | models | NaN yap |
| 4 | `deprecation_date` = `2098-12-31` (4) | models | NaN yap |
| 5 | Tarih sütunları metin | İkisi de | Tarihe çevir |
| 6 | Embedding çıkış fiyatı: 0 ve NaN karışık | models | Tek biçime getir |
| 7 | Sıfır fiyatlar dört farklı anlamda | models | Anlamlarına göre ayır |
| 8 | Lyria: `mode` = `chat`, aslında ses modeli | models | Türü düzelt |
| 9 | `max_output_tokens` > `max_input_tokens` (36) | models | İncele |
| 10 | Yetenek bayraklarında gizli eksik (False) | models | Aynı modelin kayıtlarını karşılaştır |
| 11 | `model_name` yazım farklılıkları | İkisi de | Normalleştir (küçük harf, önek) |
| 12 | 2 eksik hafta | history | Grafiklerde belirt |
