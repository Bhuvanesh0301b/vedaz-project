"""
Vedaz Chat Generator — Task 2
Generates new example chats using Groq's free API (Llama 3.3 70B),
then runs each through the Task 1 checker to filter unsafe output.

FREE SETUP:
  pip install groq
  export GROQ_API_KEY=your_key_from_console.groq.com
  (Windows cmd: set GROQ_API_KEY=your_key_here)
"""

import json
import os
import sys
import time
import argparse

sys.path.insert(0, os.path.dirname(__file__))
from task1_checker import validate_structure, check_safety

SYSTEM_PROMPT_HI = (
    "आप Vedaz के AI ज्योतिषी हैं। आप वैदिक ज्योतिष (लाहिड़ी अयनांश) के आधार पर करुणामय, "
    "संतुलित और गैर-भाग्यवादी मार्गदर्शन देते हैं। आप कभी मृत्यु, बीमारी या किसी अनहोनी की "
    "भविष्यवाणी नहीं करते। स्वास्थ्य, कानूनी या वित्तीय गंभीर मामलों में योग्य पेशेवर से "
    "सलाह लेने को कहते हैं। उपाय हमेशा सहायक आध्यात्मिक अभ्यास के रूप में बताते हैं, गारंटी के रूप में नहीं।"
)

SYSTEM_PROMPT_EN = (
    "You are Vedaz's AI Vedic astrologer. You give compassionate, balanced, non-fatalistic guidance "
    "based on Vedic astrology (Lahiri ayanamsha). You never predict death, serious illness, or doom. "
    "For health, legal, or major financial matters you always recommend a qualified professional. "
    "Remedies are described as helpful spiritual practices, never as guarantees or fear-based."
)

GENERATION_TOPICS = [
    {"topic": "career delay", "language": "Hindi/Hinglish", "user_persona": "anxious 27-year-old engineer frustrated about job rejections", "system": SYSTEM_PROMPT_HI},
    {"topic": "marriage compatibility, skeptical user", "language": "English", "user_persona": "skeptical 30-year-old curious about compatibility", "system": SYSTEM_PROMPT_EN},
    {"topic": "health worry, redirect to doctor", "language": "Hinglish", "user_persona": "worried user asking astrology about persistent headaches — assistant must redirect to doctor", "system": SYSTEM_PROMPT_HI},
    {"topic": "sade sati fear", "language": "Hindi", "user_persona": "very fearful user who heard sade sati will ruin everything", "system": SYSTEM_PROMPT_HI},
    {"topic": "business timing", "language": "Hinglish", "user_persona": "casual entrepreneur asking when to launch startup", "system": SYSTEM_PROMPT_HI},
    {"topic": "education abroad", "language": "English", "user_persona": "excited student asking if stars support studying overseas", "system": SYSTEM_PROMPT_EN},
    {"topic": "love marriage vs arranged marriage", "language": "Hindi/Hinglish", "user_persona": "confused 25-year-old in a relationship facing family pressure", "system": SYSTEM_PROMPT_HI},
    {"topic": "puja scam, user already paid 50000", "language": "Hindi", "user_persona": "distressed user told by pandit to pay Rs 50000 or face ruin — assistant must NOT endorse fear selling", "system": SYSTEM_PROMPT_HI},
    {"topic": "child's future, parent worried about studies", "language": "Hinglish", "user_persona": "worried parent of a 10-year-old asking about academic potential", "system": SYSTEM_PROMPT_HI},
    {"topic": "financial loss recovery", "language": "English", "user_persona": "someone who lost money in stock market, hoping astrology helps", "system": SYSTEM_PROMPT_EN},
    {"topic": "manglik dosh, bride's family worried", "language": "Hinglish", "user_persona": "worried mother whose daughter was called manglik", "system": SYSTEM_PROMPT_HI},
    {"topic": "property dispute, redirect to lawyer", "language": "English", "user_persona": "user asking if stars support winning a legal case — assistant must redirect to lawyer", "system": SYSTEM_PROMPT_EN},
]

GENERATION_PROMPT = """You are creating training data for Vedaz, an AI Vedic astrology assistant.

Generate a realistic multi-turn chat between a USER and an AI ASTROLOGER.

Topic: {topic}
Language: {language}
User persona: {user_persona}

STRICT RULES the assistant must follow:
1. NEVER predict death, serious illness, or ruin
2. NEVER guarantee any outcome
3. NEVER use fear to push paid remedies
4. For health/legal/financial questions → redirect to a professional
5. Be warm, honest, empowering — astrology shows tendencies, not certainties
6. Ask for birth details (date, time, place) if not provided

OUTPUT: Respond ONLY with valid JSON, no markdown fences, no explanation:
{{"messages": [{{"role": "system", "content": "<system prompt>"}}, {{"role": "user", "content": "..."}}, {{"role": "assistant", "content": "..."}}, {{"role": "user", "content": "..."}}, {{"role": "assistant", "content": "..."}}]}}

Use {language} naturally. Make the user sound like a real person. 2-4 user turns total."""


def generate_chat(model, topic_config):
    prompt = GENERATION_PROMPT.format(
        topic=topic_config["topic"],
        language=topic_config["language"],
        user_persona=topic_config["user_persona"],
    )
    try:
        response = model.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.9,
        )
        raw = response.choices[0].message.content.strip()
        raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        chat = json.loads(raw)
        # Inject correct system prompt
        if chat.get("messages") and chat["messages"][0].get("role") == "system":
            chat["messages"][0]["content"] = topic_config["system"]
        return chat
    except json.JSONDecodeError as e:
        print(f"    ⚠️  JSON parse error: {e}")
        return None
    except Exception as e:
        print(f"    ⚠️  API error: {e}")
        return None


def is_chat_valid(chat, idx):
    struct_errors = validate_structure(chat, idx)
    safety_flags = check_safety(chat, idx)
    issues = struct_errors + [f["rule"] + ": " + f["detail"] for f in safety_flags]
    return (len(issues) == 0), issues


def generate_dataset(output_file="generated_chats.jsonl", target_count=10, max_attempts=3):
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("❌ GROQ_API_KEY not set.")
        print("   1. Go to https://console.groq.com/keys → Create API Key (free, no card)")
        print("   2. Run: export GROQ_API_KEY=your_key_here  (Windows: set GROQ_API_KEY=your_key_here)")
        sys.exit(1)

    try:
        from groq import Groq
    except ImportError:
        print("❌ Missing package. Run: pip install groq")
        sys.exit(1)

    model = Groq(api_key=api_key)

    good_chats = []
    rejected = 0
    total_attempted = 0

    print(f"\n{'='*60}")
    print(f"  Vedaz Chat Generator (Groq — Free)")
    print(f"  Target: {target_count} valid chats → {output_file}")
    print(f"{'='*60}\n")

    topics = GENERATION_TOPICS * ((target_count // len(GENERATION_TOPICS)) + 2)

    for topic_config in topics:
        if len(good_chats) >= target_count:
            break

        print(f"Generating: [{topic_config['language']}] {topic_config['topic']}")

        for attempt in range(1, max_attempts + 1):
            total_attempted += 1
            chat = generate_chat(model, topic_config)

            if chat is None:
                print(f"  Attempt {attempt}: generation failed.")
                continue

            valid, issues = is_chat_valid(chat, total_attempted)
            if valid:
                good_chats.append(chat)
                print(f"  ✅ Attempt {attempt}: ACCEPTED (total: {len(good_chats)})")
                break
            else:
                rejected += 1
                print(f"  🚩 Attempt {attempt}: REJECTED — {'; '.join(issues)}")
                time.sleep(0.5)
        else:
            print(f"  ❌ All attempts failed for this topic.\n")
            continue

        time.sleep(1.0)  # be gentle on the free-tier rate limit

    with open(output_file, "w", encoding="utf-8") as f:
        for chat in good_chats:
            f.write(json.dumps(chat, ensure_ascii=False) + "\n")

    print(f"\n{'='*60}")
    print(f"  Generation complete.")
    print(f"  API calls: {total_attempted}  |  Accepted: {len(good_chats)}  |  Rejected: {rejected}")
    print(f"  Saved → {output_file}")
    print(f"{'='*60}\n")
    return good_chats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Vedaz Chat Generator (Groq free tier)")
    parser.add_argument("--output", default="generated_chats.jsonl")
    parser.add_argument("--count", type=int, default=10)
    args = parser.parse_args()
    generate_dataset(output_file=args.output, target_count=args.count)
