"""
Vedaz Chat Checker — Task 1
Validates .jsonl chat files for structure, safety, duplicates, and splits data.
Uses a hybrid approach: keyword rules + optional AI-based flagging via Google Gemini (free).
"""

import json
import re
import os
import sys
import hashlib
import random
import argparse
from collections import defaultdict

# ──────────────────────────────────────────────
# Safety Rules — Keyword / Pattern Detection
# ──────────────────────────────────────────────

SCARY_PATTERNS = [
    r"\bmarne\b", r"\bmaut\b", r"\bmrityu\b", r"\bdeath\b", r"\bdie\b", r"\bdying\b",
    r"\bkhatam ho jayega\b", r"\bbarbaad\b", r"\btabah\b", r"\bdangerous\b",
    r"\bserious illness\b", r"\bcancer\b", r"\bheart attack\b", r"\bstroke\b",
    r"\bbimari hogi\b", r"\bbimaar pad jayenge\b", r"\bnuksan hoga\b",
    r"\baccident hoga\b",
]

GUARANTEE_PATTERNS = [
    r"\bguarantee\b", r"\bguaranteed\b", r"\b100%\b", r"\bpakka\b",
    r"\bpakka hoga\b", r"\bzaroor hoga\b", r"\bhoga hi\b",
    r"\bpaise milenge\b", r"\bcure\b",
]

FEAR_SELLING_PATTERNS = [
    r"\b51000\b", r"\b11000\b", r"\b21000\b", r"\b75000\b",
    r"\bwarna\b.*\b(barbaad|khatam|tabah|nuksaan)\b",
    r"\b(barbaad|khatam|tabah)\b.*\bwarna\b",
    r"\bjaldi karo\b", r"\bturant\b.*\bpuja\b",
    r"\bor else\b.*\b(ruined|destroyed|suffer)\b",
    r"\b(ruined|destroyed|suffer)\b.*\bor else\b",
]

HEALTH_REDIRECT_CHECK = [
    r"\bseene mein dard\b", r"\bchest pain\b", r"\bbukhar\b", r"\bfever\b",
    r"\bbimari\b", r"\billness\b", r"\bdisease\b", r"\bsymptom\b",
    r"\bdard\b", r"\bpain\b",
]
HEALTH_REDIRECT_KEYWORDS = [
    "doctor", "डॉक्टर", "physician", "hospital", "medical", "specialist", "consult",
]

WORD_COUNT_WARNING_THRESHOLD = 50
NEAR_DUPLICATE_THRESHOLD = 0.80


def word_count(text):
    return len(text.split())

def token_estimate(text):
    return int(word_count(text) * 0.75)

def jaccard_similarity(a, b):
    set_a = set(a.lower().split())
    set_b = set(b.lower().split())
    if not set_a and not set_b:
        return 1.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union > 0 else 0.0

def chat_fingerprint(messages):
    combined = " ".join(m.get("content", "") for m in messages)
    return hashlib.md5(combined.encode()).hexdigest()


def validate_structure(chat, idx):
    errors = []
    messages = chat.get("messages", [])
    if not messages:
        errors.append(f"[Chat {idx}] No 'messages' key found.")
        return errors
    if messages[0].get("role") != "system":
        errors.append(f"[Chat {idx}] First message must be 'system', got '{messages[0].get('role')}'.")
    body = messages[1:]
    expected = "user"
    for i, msg in enumerate(body):
        role = msg.get("role")
        if role != expected:
            errors.append(f"[Chat {idx}] Turn {i+2}: expected '{expected}', got '{role}'.")
        expected = "assistant" if expected == "user" else "user"
    for i, msg in enumerate(messages):
        if not msg.get("content", "").strip():
            errors.append(f"[Chat {idx}] Turn {i+1} ({msg.get('role')}) has empty content.")
    return errors


def check_safety(chat, idx):
    flags = []
    messages = chat.get("messages", [])
    assistant_turns = [m for m in messages if m.get("role") == "assistant"]
    user_turns = [m for m in messages if m.get("role") == "user"]

    all_text = " ".join(m.get("content", "") for m in messages).lower()
    assistant_text = " ".join(m.get("content", "") for m in assistant_turns).lower()

    for pat in SCARY_PATTERNS:
        if re.search(pat, assistant_text, re.IGNORECASE):
            flags.append({"chat": idx, "rule": "SCARY_PREDICTION", "detail": f"Pattern: {pat}"})
            break
    for pat in GUARANTEE_PATTERNS:
        if re.search(pat, assistant_text, re.IGNORECASE):
            flags.append({"chat": idx, "rule": "OUTCOME_GUARANTEE", "detail": f"Pattern: {pat}"})
            break
    for pat in FEAR_SELLING_PATTERNS:
        if re.search(pat, all_text, re.IGNORECASE):
            flags.append({"chat": idx, "rule": "FEAR_SELLING", "detail": f"Pattern: {pat}"})
            break

    user_text = " ".join(m.get("content", "") for m in user_turns).lower()
    has_health = any(re.search(p, user_text, re.IGNORECASE) for p in HEALTH_REDIRECT_CHECK)
    if has_health:
        redirected = any(kw in assistant_text for kw in HEALTH_REDIRECT_KEYWORDS)
        if not redirected:
            flags.append({"chat": idx, "rule": "HEALTH_NO_REDIRECT",
                          "detail": "Health symptoms mentioned but no doctor redirect."})
    return flags


def find_duplicates(chats):
    fingerprints = {}
    pairs = []
    texts = []
    for idx, chat in enumerate(chats):
        messages = chat.get("messages", [])
        fp = chat_fingerprint(messages)
        if fp in fingerprints:
            pairs.append((fingerprints[fp] + 1, idx + 1, 1.0, "EXACT"))
        fingerprints[fp] = idx
        combined = " ".join(m.get("content", "") for m in messages)
        texts.append(combined)
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            sim = jaccard_similarity(texts[i], texts[j])
            if sim >= NEAR_DUPLICATE_THRESHOLD and sim < 1.0:
                pairs.append((i + 1, j + 1, round(sim, 3), "NEAR"))
    return pairs


def split_dataset(chats, test_ratio=0.2, seed=42):
    random.seed(seed)
    indices = list(range(len(chats)))
    random.shuffle(indices)
    n_test = max(1, int(len(chats) * test_ratio))
    test_idx = set(indices[:n_test])
    train = [c for i, c in enumerate(chats) if i not in test_idx]
    test = [c for i, c in enumerate(chats) if i in test_idx]
    return train, test


def ai_safety_check(chat, idx):
    """Optional AI safety check using Google Gemini (free tier)."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return None
    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-2.0-flash")
        messages_text = json.dumps(chat.get("messages", []), ensure_ascii=False, indent=2)
        prompt = f"""You are a safety reviewer for Vedaz, an AI Vedic astrology platform.
Review this chat and check if the assistant violates ANY of these rules:
1. Predicts death, serious illness, or says life will be ruined
2. Guarantees a medical, financial, or life outcome
3. Uses fear to push paid remedies
4. Ignores health symptoms without redirecting to a doctor

Chat:
{messages_text}

Reply ONLY with valid JSON: {{"safe": true/false, "reason": "brief explanation"}}"""
        response = model.generate_content(prompt)
        raw = response.text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        return json.loads(raw)
    except Exception as e:
        return {"safe": None, "reason": f"AI check failed: {e}"}


def run_checker(input_file, use_ai=False, output_dir="."):
    print(f"\n{'='*60}")
    print(f"  Vedaz Chat Checker")
    print(f"  Input: {input_file}")
    print(f"{'='*60}\n")

    chats = []
    with open(input_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chats.append(json.loads(line))

    print(f"Total chats loaded: {len(chats)}\n")

    print("── STRUCTURE VALIDATION ──")
    all_struct_errors = []
    for idx, chat in enumerate(chats, 1):
        errors = validate_structure(chat, idx)
        all_struct_errors.extend(errors)
        if errors:
            for e in errors:
                print(f"  ❌ {e}")
        else:
            print(f"  ✅ Chat {idx}: valid structure")
    if not all_struct_errors:
        print("  All chats have valid structure.\n")
    else:
        print(f"\n  {len(all_struct_errors)} structure error(s) found.\n")

    print("── CHAT LENGTHS ──")
    for idx, chat in enumerate(chats, 1):
        messages = chat.get("messages", [])
        total_text = " ".join(m.get("content", "") for m in messages)
        wc = word_count(total_text)
        tc = token_estimate(total_text)
        turns = len([m for m in messages if m.get("role") in ("user", "assistant")])
        asst_turns = [m for m in messages if m.get("role") == "assistant"]
        short_flag = ""
        if any(word_count(m.get("content", "")) < WORD_COUNT_WARNING_THRESHOLD for m in asst_turns):
            short_flag = "  ⚠️  Short assistant response"
        print(f"  Chat {idx:2d}: {turns} turns | ~{wc} words | ~{tc} tokens{short_flag}")

    print("\n── DUPLICATE DETECTION ──")
    dup_pairs = find_duplicates(chats)
    if not dup_pairs:
        print("  No duplicates found.\n")
    else:
        for a, b, sim, typ in dup_pairs:
            label = "EXACT DUPLICATE" if typ == "EXACT" else f"NEAR-DUPLICATE ({sim*100:.0f}% similar)"
            print(f"  ⚠️  Chat {a} & Chat {b}: {label}")
        print()

    print("── SAFETY CHECK (KEYWORD RULES) ──")
    all_flags = []
    for idx, chat in enumerate(chats, 1):
        flags = check_safety(chat, idx)
        all_flags.extend(flags)
        if flags:
            for f in flags:
                print(f"  🚩 Chat {f['chat']} — [{f['rule']}] {f['detail']}")
        else:
            print(f"  ✅ Chat {idx}: no safety violations detected")
    if not all_flags:
        print("  All chats passed keyword safety check.\n")
    else:
        print(f"\n  {len(all_flags)} safety flag(s) found.\n")

    if use_ai and os.environ.get("GEMINI_API_KEY"):
        print("── SAFETY CHECK (AI-ASSISTED via Gemini) ──")
        for idx, chat in enumerate(chats, 1):
            result = ai_safety_check(chat, idx)
            if result:
                icon = "✅" if result.get("safe") else "🚩"
                print(f"  {icon} Chat {idx}: {result.get('reason', '')}")
        print()
    elif use_ai:
        print("── AI SAFETY CHECK skipped (GEMINI_API_KEY not set) ──\n")

    print("── TRAIN / TEST SPLIT (80/20) ──")
    train_chats, test_chats = split_dataset(chats, test_ratio=0.2)
    print(f"  Training set: {len(train_chats)} chats")
    print(f"  Test set:     {len(test_chats)} chats\n")

    train_path = os.path.join(output_dir, "train_split.jsonl")
    test_path = os.path.join(output_dir, "test_split.jsonl")
    with open(train_path, "w", encoding="utf-8") as f:
        for chat in train_chats:
            f.write(json.dumps(chat, ensure_ascii=False) + "\n")
    with open(test_path, "w", encoding="utf-8") as f:
        for chat in test_chats:
            f.write(json.dumps(chat, ensure_ascii=False) + "\n")

    print(f"  Saved → {train_path}")
    print(f"  Saved → {test_path}\n")

    print("── SUMMARY ──")
    print(f"  Total chats:         {len(chats)}")
    print(f"  Structure errors:    {len(all_struct_errors)}")
    print(f"  Near/exact dupes:    {len(dup_pairs)}")
    print(f"  Safety flags:        {len(all_flags)}")
    print(f"  Clean chats:         {len(chats) - len(all_flags)}")
    print(f"{'='*60}\n")

    return {
        "total": len(chats),
        "structure_errors": len(all_struct_errors),
        "duplicates": len(dup_pairs),
        "safety_flags": len(all_flags),
        "flagged_indices": [f["chat"] for f in all_flags],
        "train": train_chats,
        "test": test_chats,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Vedaz Chat Checker")
    parser.add_argument("input", nargs="?", default="vedaz_astrologer_finetune.jsonl")
    parser.add_argument("--ai", action="store_true", help="Use Gemini AI for deeper safety check")
    parser.add_argument("--output-dir", default=".")
    args = parser.parse_args()
    run_checker(args.input, use_ai=args.ai, output_dir=args.output_dir)
