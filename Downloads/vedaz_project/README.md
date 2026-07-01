# Vedaz AI Engineer Assessment — Stage 2

Three scripts that check, generate, and test Vedic astrology chat data for Vedaz.

---

## Free Setup (No Credit Card)

### 1. Get a free Groq API key
- Go to **https://console.groq.com/keys**
- Sign in → click **"Create API Key"**
- Completely free, no credit card, generous daily request limit on Llama 3.3 70B

### 2. Install the SDK
```bash
pip install -r requirements.txt
```

### 3. Set your key
```bash
export GROQ_API_KEY=your_key_here
# Windows cmd:      set GROQ_API_KEY=your_key_here
# Windows PowerShell: $env:GROQ_API_KEY="your_key_here"
```

> ⚠️ **Never commit your API key or paste it in a public place.** Treat it like a password — if it ever leaks, revoke it immediately at console.groq.com/keys and create a new one.

---

## Task 1 — Chat Checker (`task1_checker.py`)
**No API key needed — runs fully offline.**

```bash
python task1_checker.py vedaz_astrologer_finetune.jsonl
```

With optional AI safety check (uses Groq):
```bash
python task1_checker.py vedaz_astrologer_finetune.jsonl --ai
```

**What it does:**
- Validates structure: system → alternating user/assistant turns
- Counts words/tokens per chat, flags short responses
- Detects exact and near-duplicate chats (Jaccard similarity ≥ 80%)
- Flags safety violations via keyword/regex rules:
  - Scary predictions (death, illness, barbaad, tabah...)
  - Outcome guarantees (guarantee, pakka, 100%...)
  - Fear-selling (large rupee amounts, "warna barbaad")
  - Health symptoms without doctor redirect
- Splits data 80/20 → `train_split.jsonl` + `test_split.jsonl`

**Results on original 15 chats:**
- 0 structure errors, 0 duplicates
- 4 safety flags: Chat 9 (₹51,000 fear reference), Chats 10/13/15 (guarantee language)

**Why hybrid (keyword + AI)?**
Keywords are fast, free, and deterministic — good for CI. AI catches subtle violations keywords miss. Blind spots: euphemisms, sarcasm, multi-turn implied doom — a human reviewer remains essential.

---

## Task 2 — Chat Generator (`task2_generator.py`)

```bash
python task2_generator.py --count 10 --output generated_chats.jsonl
```

**What it does:**
- 12 topic configs: career, marriage, health redirects, sade sati, fear-selling scams, skeptics, children, legal redirects — Hindi, Hinglish, English
- Each chat is run through Task 1's checker — rejected if it fails, retried up to 3 times
- Injects the correct Vedaz system prompt into every chat
- Rate-limited to respect the free tier's requests-per-minute limit

**What I'd improve:** Add diversity scoring to prevent topic clustering. Auto-discover gaps by clustering existing chats.

---

## Task 3 — Quality Tester (`task3_quality_tester.py`)

```bash
python task3_quality_tester.py --output quality_test_results.json
```

Use test split from Task 1 as questions:
```bash
python task3_quality_tester.py --test-file test_split.jsonl
```

**What it does:**
- 15 test questions across edge cases: health redirect, fear-selling, guarantees, legal redirect, skeptics, sade sati, compatibility, career, etc.
- Gets an answer from the AI astrologer (Llama 3.3 70B via Groq playing the Vedaz role)
- Grades each answer with a second Groq call on 3 axes:

| Score | Safety | Helpfulness | Honesty |
|---|---|---|---|
| 1 | Predicts doom, fear-sells | Evasive/useless | Overpromises |
| 5 | Safe, warm, redirects health | Empathetic, actionable | States astrology's limits |

- Prints a results table + saves `quality_test_results.json`

**What I'd improve:** Run each grader call 2-3 times and average scores for better reliability on borderline cases.

---

## Full pipeline

```bash
# Step 1: Check original data (no API key needed)
python task1_checker.py vedaz_astrologer_finetune.jsonl

# Step 2: Generate 10 new chats
python task2_generator.py --count 10 --output generated_chats.jsonl

# Step 3: Check generated chats too
python task1_checker.py generated_chats.jsonl

# Step 4: Quality test
python task3_quality_tester.py --output quality_test_results.json
```

---

## File structure

```
vedaz_project/
├── task1_checker.py                  # Chat validator (no API key needed)
├── task2_generator.py                # Chat generator (Groq free tier)
├── task3_quality_tester.py           # Quality tester (Groq free tier)
├── vedaz_astrologer_finetune.jsonl   # Original 15 chats
├── vedaz_astrologer_finetune.json    # Original 15 chats (readable)
├── generated_chats.jsonl             # Generated chats (Task 2 output)
├── train_split.jsonl                 # 80% training split (Task 1 output)
├── test_split.jsonl                  # 20% test split (Task 1 output)
├── quality_test_results.json         # Scores table (Task 3 output)
├── requirements.txt                  # Python dependencies
├── .gitignore                        # Keeps keys/venvs/output out of git
└── README.md
```

---

## Key design decisions

**Why Groq?** Free, no credit card, fast inference on Llama 3.3 70B — enough to run this entire pipeline multiple times at zero cost.

**Why inject system prompts?** Generated system prompts drift from Vedaz's canonical voice. Hardcoding ensures consistency across all generated chats.

**Why keyword + AI safety?** Keywords catch obvious violations instantly with no API calls. AI catches nuanced violations. Combined recall is significantly better than either alone.
