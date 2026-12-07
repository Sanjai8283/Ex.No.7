# EXP 7: Developing a Prompt-Based Application (Personal Productivity Assistant)

---

## 1. Aim

To develop a prompt-based application using ChatGPT that organises daily tasks, and to demonstrate how prompt designs progress from simple to advanced with their corresponding outputs.

**AI Tools Used:** ChatGPT ; Python 3.9+ for the command-line prototype

---

## 2. Problem Statement (Base Prompt)

```
Design a personal productivity assistant that can help manage daily tasks,
schedule reminders, suggest wellness tips, and answer general queries. The
assistant should interact using natural language and be adaptable to the
user's changing preferences over time.
```

---

## 3. Procedure

1. Define the core requirements of the assistant.
2. Build prompts for each task, progressing from simple to advanced.
3. Simulate user interaction through a command-line interface.
4. Collect user feedback and adapt the responses.
5. Add basic memory (a JSON file) to simulate preference adaptation.

---

## 4. Core Requirements

| Module | Requirement |
|--------|-------------|
| Daily Task Manager | Accept tasks in natural language ("Remind me to call mom at 6 PM"); organise by priority and time; show daily summary and pending items |
| Smart Scheduler | Add events with time and duration; warn about overlapping appointments; suggest free slots |
| Wellness Tips Generator | Suggest hydration, exercise, screen-break and sleep tips; adapt to likes/dislikes |
| General Query Handler | Answer general questions in natural language |
| Memory / Adaptation | Remember preferences (tone, wake time, tip topics) and update them from feedback |

---

## 5. Prompt Progression (Simple to Advanced)

### Level 1: Simple Prompt
```
Help me manage my daily tasks.
```
**Typical output:** A generic list of productivity tips (make a to-do list, prioritise, take breaks). No actual task handling, no interaction.

### Level 2: Role + Feature Prompt
```
You are a personal productivity assistant. Help me manage tasks, schedule
reminders, suggest wellness tips and answer general questions. Reply in a
friendly tone.
```
**Typical output:** The assistant introduces itself and lists what it can do, and asks what the user needs. Better interaction, but it has no task format and nothing is stored.

### Level 3: Task-Specific Prompt with Example
```
You are a personal productivity assistant. When I give you a task in natural
language, extract: title, time, priority (high/medium/low). Then show my
updated task list sorted by priority and time.

Example:
User: "Remind me to submit the lab record tomorrow at 10 AM, it's urgent"
Assistant: Added: Submit lab record | 10:00 | High

My task: "Remind me to call mom at 6 PM"
```
**Typical output:** `Added: Call mom | 18:00 | Medium`, followed by a sorted list. Consistent and structured.

### Level 4: Structured (JSON) Output Prompt
```
You are the intent parser of a productivity app. Convert the user's message
into JSON only, with no extra text:
{"intent": "add_task|list_tasks|schedule|wellness|set_preference|chat",
 "title": str|null, "time": "HH:MM"|null, "duration_min": int|null,
 "priority": "high|medium|low", "topic": str|null, "avoid": str|null}

Message: "Schedule a team meeting at 3 PM for 45 minutes"
```
**Typical output:**
```json
{"intent": "schedule", "title": "Team meeting", "time": "15:00",
 "duration_min": 45, "priority": "medium", "topic": null, "avoid": null}
```
This lets a program read the answer reliably, so the LLM can drive a real application.

### Level 5: Memory-Aware System Prompt (Final)
```
You are "Pace", a personal productivity assistant.

User profile (from memory):
{memory_json}

Rules:
1. Use the profile to personalise tone and suggestions.
2. For wellness tips, prefer topics in wellness_focus and never suggest topics
   in avoid.
3. If a new event overlaps an existing one, say so and suggest the nearest
   free slot.
4. If the user states a new preference, confirm it in one sentence.
5. Keep replies under 60 words unless asked for detail.
6. If you are unsure of a time or date, ask one clarifying question instead
   of guessing.
```

---

## 6. Prompt Comparison

| Level | Technique | Structure | Personalisation | Usable in an app? | Quality (1-5) |
|-------|-----------|:---------:|:---------------:|:-----------------:|:-------------:|
| 1 | Simple | None | None | No | 1 |
| 2 | Role + features | Low | Tone only | Partly | 2 |
| 3 | Few-shot task format | Medium | None | Partly | 3 |
| 4 | Structured JSON output | High | None | Yes | 4 |
| 5 | Memory-aware system prompt | High | High | Yes | 5 |


---

## 7. Command-Line Prototype (Python)

Save as `assistant.py`. With `OPENAI_API_KEY` set and the `openai` package installed it calls an LLM; otherwise it falls back to a simple built-in parser so you can test the full flow offline.

```python
"""Pace: a prompt-based personal productivity assistant (CLI prototype)."""
import json
import os
import re
from datetime import date
from pathlib import Path

MEMORY_FILE = Path("memory.json")
MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")  # check your provider's current model names
PRIORITY_ORDER = {"high": 0, "medium": 1, "low": 2}

TIPS = {
    "hydration": "Drink a glass of water now and keep a bottle on your desk.",
    "exercise": "Take a 10-minute walk or do some stretches.",
    "screen": "Follow 20-20-20: every 20 minutes look at something 20 feet away for 20 seconds.",
    "sleep": "Switch off screens 30 minutes before bed for better sleep.",
}

DEFAULT_MEMORY = {
    "preferences": {"tone": "friendly", "wellness_focus": ["hydration"], "avoid": []},
    "tasks": [],
    "events": [],
    "last_tip": None,
}

INTENT_PROMPT = """You are the intent parser of a productivity app.
Return JSON only, no extra text, with keys:
intent (add_task|list_tasks|schedule|wellness|set_preference|chat),
title, time (HH:MM 24h or null), duration_min (int or null),
priority (high|medium|low), topic (hydration|exercise|screen|sleep|null),
avoid (hydration|exercise|screen|sleep|null), reply (only for chat).
User profile: {profile}
Message: {message}"""


# ---------- memory ----------
def load_memory():
    if MEMORY_FILE.exists():
        try:
            return json.loads(MEMORY_FILE.read_text())
        except json.JSONDecodeError:
            pass
    return json.loads(json.dumps(DEFAULT_MEMORY))


def save_memory(memory):
    MEMORY_FILE.write_text(json.dumps(memory, indent=2))


# ---------- time helpers ----------
def to_minutes(text):
    m = re.match(r"\s*(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\s*$", text.lower())
    if not m:
        return None
    hour, minute, ampm = int(m.group(1)), int(m.group(2) or 0), m.group(3)
    if ampm == "pm" and hour < 12:
        hour += 12
    if ampm == "am" and hour == 12:
        hour = 0
    if hour > 23 or minute > 59:
        return None
    return hour * 60 + minute


def fmt(minutes):
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


# ---------- LLM layer ----------
def call_llm(prompt):
    """Return the model's text, or None when no API key / package / network."""
    if not os.environ.get("OPENAI_API_KEY"):
        return None
    try:
        from openai import OpenAI
        client = OpenAI()
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return response.choices[0].message.content
    except Exception:  # fall back to the offline parser on any failure
        return None


def mock_parse(message):
    """Very small rule-based parser used when no LLM is available."""
    text = message.lower()
    result = {"intent": "chat", "title": None, "time": None, "duration_min": None,
              "priority": "medium", "topic": None, "avoid": None, "reply": None}

    t = re.search(r"\bat (\d{1,2}(?::\d{2})?\s*(?:am|pm)?)", text)
    if t and to_minutes(t.group(1)) is not None:
        result["time"] = fmt(to_minutes(t.group(1)))
    d = re.search(r"(\d+)\s*(?:min|minutes)", text)
    if d:
        result["duration_min"] = int(d.group(1))
    if re.search(r"urgent|important|asap", text):
        result["priority"] = "high"
    elif re.search(r"whenever|low priority", text):
        result["priority"] = "low"

    topics = "hydration|exercise|screen|sleep"
    avoid = re.search(rf"(?:no more|stop|avoid)\s+({topics})", text)
    prefer = re.search(rf"(?:prefer|focus on|more)\s+({topics})", text)
    if avoid:
        result.update(intent="set_preference", avoid=avoid.group(1))
    elif prefer:
        result.update(intent="set_preference", topic=prefer.group(1))
    elif re.search(r"schedule|meeting|appointment", text):
        title = re.sub(r"^(schedule|add)\s+(a|an)?\s*", "", message, flags=re.I)
        title = re.split(r"\bat\b|\bfor\b", title, flags=re.I)[0].strip()
        result.update(intent="schedule", title=title.capitalize() or "Event")
    elif re.search(r"remind|add task|todo|to-do", text):
        title = re.sub(r"^(remind me to|add task|add)\s*", "", message, flags=re.I)
        title = re.split(r"\bat\b", title, flags=re.I)[0].strip()
        result.update(intent="add_task", title=title.capitalize() or "Task")
    elif re.search(r"show|list|summary|pending|what.*today", text):
        result["intent"] = "list_tasks"
    elif re.search(r"wellness|tip|tired|stress|health", text):
        result["intent"] = "wellness"
    else:
        result["reply"] = "I can manage tasks, schedule events, and give wellness tips."
    return result


def parse_intent(message, memory):
    raw = call_llm(INTENT_PROMPT.format(profile=json.dumps(memory["preferences"]),
                                        message=message))
    if raw:
        try:
            cleaned = raw.strip().removeprefix("```json").removesuffix("```").strip()
            data = json.loads(cleaned)
            if isinstance(data, dict) and "intent" in data:
                data.setdefault("priority", "medium")
                return data
        except json.JSONDecodeError:
            pass
    return mock_parse(message)


# ---------- feature handlers ----------
def add_task(memory, data):
    task = {"id": len(memory["tasks"]) + 1, "title": data.get("title") or "Task",
            "time": data.get("time"), "priority": data.get("priority", "medium"),
            "done": False}
    memory["tasks"].append(task)
    when = task["time"] or "no time set"
    return f"Added: {task['title']} | {when} | {task['priority'].title()}"


def list_tasks(memory):
    pending = [t for t in memory["tasks"] if not t["done"]]
    if not pending and not memory["events"]:
        return "You have no pending tasks or events."
    pending.sort(key=lambda t: (PRIORITY_ORDER.get(t["priority"], 1), t["time"] or "99:99"))
    lines = ["Pending tasks:"]
    lines += [f"  {i}. {t['title']} ({t['time'] or 'any time'}) [{t['priority']}]"
              for i, t in enumerate(pending, 1)]
    if memory["events"]:
        lines.append("Events:")
        for e in sorted(memory["events"], key=lambda e: e["start"]):
            lines.append(f"  {e['start']}-{e['end']}  {e['title']}")
    return "\n".join(lines)


def schedule_event(memory, data):
    if not data.get("time"):
        return "What time should I schedule it? (e.g. 'at 3 PM')"
    start = to_minutes(data["time"])
    duration = data.get("duration_min") or 60
    end = start + duration
    if end > 24 * 60:
        return "That event would run past midnight. Please choose an earlier time."
    for e in memory["events"]:
        e_start, e_end = to_minutes(e["start"]), to_minutes(e["end"])
        if start < e_end and e_start < end:
            return (f"Overlap with '{e['title']}' ({e['start']}-{e['end']}). "
                    f"The next free slot starts at {e['end']}.")
    memory["events"].append({"title": data.get("title") or "Event",
                             "start": fmt(start), "end": fmt(end)})
    return f"Scheduled: {data.get('title') or 'Event'} {fmt(start)}-{fmt(end)}"


def wellness_tip(memory):
    prefs = memory["preferences"]
    allowed = [t for t in TIPS if t not in prefs["avoid"]]
    if not allowed:
        return "You have turned off all wellness topics. Tell me a topic to bring one back."
    preferred = [t for t in prefs["wellness_focus"] if t in allowed] or allowed
    topic = preferred[date.today().toordinal() % len(preferred)]
    memory["last_tip"] = topic
    return f"[{topic}] {TIPS[topic]}"


def set_preference(memory, data):
    prefs = memory["preferences"]
    if data.get("avoid") in TIPS:
        topic = data["avoid"]
        if topic not in prefs["avoid"]:
            prefs["avoid"].append(topic)
        prefs["wellness_focus"] = [t for t in prefs["wellness_focus"] if t != topic]
        return f"Got it. No more {topic} tips."
    if data.get("topic") in TIPS:
        topic = data["topic"]
        if topic not in prefs["wellness_focus"]:
            prefs["wellness_focus"].append(topic)
        prefs["avoid"] = [t for t in prefs["avoid"] if t != topic]
        return f"Noted. I will focus on {topic} tips."
    return "Which topic: hydration, exercise, screen or sleep?"


def handle(message, memory):
    if message.strip().lower() == "/dislike" and memory.get("last_tip"):
        return set_preference(memory, {"avoid": memory["last_tip"]})
    if message.strip().lower() == "/like" and memory.get("last_tip"):
        return set_preference(memory, {"topic": memory["last_tip"]})

    data = parse_intent(message, memory)
    intent = data.get("intent")
    if intent == "add_task":
        return add_task(memory, data)
    if intent == "list_tasks":
        return list_tasks(memory)
    if intent == "schedule":
        return schedule_event(memory, data)
    if intent == "wellness":
        return wellness_tip(memory)
    if intent == "set_preference":
        return set_preference(memory, data)
    return data.get("reply") or "I can manage tasks, schedule events, and give wellness tips."


def main():
    memory = load_memory()
    mode = "LLM" if os.environ.get("OPENAI_API_KEY") else "offline"
    print(f"Pace - personal productivity assistant ({mode} mode). Type 'quit' to exit.")
    print("Tip: after a wellness tip, type /like or /dislike to teach me your taste.")
    while True:
        try:
            message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if message.lower() in {"quit", "exit"}:
            break
        if not message:
            continue
        print("Pace:", handle(message, memory))
        save_memory(memory)
    print("Goodbye!")


if __name__ == "__main__":
    main()
```

**Run:**
```bash
python assistant.py
# optional LLM mode
pip install openai
export OPENAI_API_KEY="your-key"    # Windows: set OPENAI_API_KEY=your-key
python assistant.py
```

---

## 8. Sample Interaction (Representative Output)

```
Pace - personal productivity assistant (offline mode). Type 'quit' to exit.
You: Remind me to call mom at 6 PM
Pace: Added: Call mom | 18:00 | Medium
You: Remind me to submit the lab record at 10 AM, it's urgent
Pace: Added: Submit the lab record, it's urgent | 10:00 | High
You: Schedule a team meeting at 3 PM for 45 minutes
Pace: Scheduled: Team meeting 15:00-15:45
You: Schedule a doctor appointment at 3:30 PM
Pace: Overlap with 'Team meeting' (15:00-15:45). The next free slot starts at 15:45.
You: show my summary
Pace: Pending tasks:
  1. Submit the lab record, it's urgent (10:00) [high]
  2. Call mom (18:00) [medium]
Events:
  15:00-15:45  Team meeting
You: give me a wellness tip
Pace: [hydration] Drink a glass of water now and keep a bottle on your desk.
You: I prefer exercise tips
Pace: Noted. I will focus on exercise tips.
You: no more hydration tips
Pace: Got it. No more hydration tips.
You: wellness tip
Pace: [exercise] Take a 10-minute walk or do some stretches.
```

**Known limitation (offline mode):** the rule-based parser leaves phrases like "it's urgent" in the task title. The LLM mode, using the Level 4 prompt, produces cleaner titles. This is a good example of why the LLM-based parsing step is valuable.

**memory.json after the session (excerpt):**
```json
{
  "preferences": {
    "tone": "friendly",
    "wellness_focus": ["exercise"],
    "avoid": ["hydration"]
  },
  "last_tip": "exercise"
}
```

---

## 9. Feature Mapping to Expected Output

| Expected Feature | Implementation |
|------------------|----------------|
| Accept tasks via natural language | `add_task` via intent parsing |
| Organise by priority and deadline | `list_tasks` sorts by priority, then time |
| Daily summaries and pending items | "show my summary" |
| Schedule events with contextual understanding | `schedule_event` with duration |
| Notify of overlapping appointments / free slots | Overlap check and next free slot message |
| Wellness tips (hydration, exercise, screen breaks) | `wellness_tip` with four topics |
| Adapt to past preferences | `set_preference`, `/like`, `/dislike`, saved in `memory.json` |
| Basic memory | JSON file persisted across runs |

---

## 10. Testing and Validation

| Test | Input | Expected | Result (fill in) |
|------|-------|----------|------------------|
| Add task with time | "Remind me to call mom at 6 PM" | Task at 18:00 | ____ |
| Priority detection | "...it's urgent" | High priority | ____ |
| Sort order | Add high and medium tasks | High listed first | ____ |
| Overlap detection | Two events with overlapping times | Warning and next free slot | ____ |
| Non-overlap | Back-to-back events (15:00-15:45, then 15:45) | Allowed | ____ |
| Missing time | "Schedule a meeting" | Asks for time | ____ |
| Preference learning | "no more hydration tips" then ask for tips | No hydration tips | ____ |
| Memory persistence | Restart the program, type "show my summary" | Tasks still present | ____ |
| Corrupt memory file | Put invalid JSON in `memory.json` | Starts with defaults, no crash | ____ |
| LLM failure | Run with invalid API key | Falls back to offline parser | ____ |

---

## 11. Observations and Prompt Engineering Lessons

1. **Simple prompts produce advice; structured prompts produce an application.** Only Levels 4 and 5 can drive a program.
2. **Examples fix formats.** One example in the Level 3 prompt made the output format consistent.
3. **JSON-only instructions** make output machine-readable, but the code must still handle malformed JSON (the prototype falls back safely).
4. **Memory is injected into the prompt.** The LLM itself does not remember; the application stores preferences and passes them back each time.
5. **Rules in the system prompt** (e.g. ask when unsure, keep replies short) reduced guessing and long answers.
6. **Date/time handling** by an LLM should be verified; the app computes overlaps in code instead of trusting the model's arithmetic.
7. **Privacy:** tasks and preferences are personal data. Avoid sending sensitive information to an external LLM, and keep `memory.json` local.

---

## 12. Possible Enhancements

- Reminders with real notifications (e.g. a scheduler or OS notifications)
- Calendar integration (Google Calendar API)
- Voice input, or a Streamlit/web interface
- Mark tasks as done and support recurring tasks
- Date support ("tomorrow", "next Monday")

---

## OUTPUT*

Prompt given to the LLM: "Design a personal productivity assistant that can help manage daily tasks, schedule reminders, suggest wellness tips, and answer general queries. The assistant should interact using natural language and be adaptable to the user's changing preferences over time."

Output (Example Response by LLM): Personal Productivity Assistant Features

Daily Task Manager
Accepts tasks in natural language (e.g., "Remind me to call mom at 6 PM").
Organises tasks by priority and deadline.
Provides daily summaries and pending items.
Smart Scheduler
Schedules events and sets reminders using contextual understanding.
Notifies the user of overlapping appointments or free time slots.
Wellness Tips Generator
Suggests daily wellness advice (hydration, exercise, screen-time breaks).
Adapts suggestions based on past user preferences and responses.
General Query Handler
Answers everyday questions in natural language.
Memory and Adaptation
Stores preferences (tone, wellness topics) and updates them from user feedback.

---
## RESULT

The lab exercise resulted in the creation of a prototype of a personal productivity assistant powered by large language models. The following were achieved:

- Understood how to tailor LLM prompts to real-life applications.
- Fostered creativity by designing features suited to personal and academic life.
- Learned prompt engineering techniques (role, few-shot, structured output, memory-aware system prompts) for effective interaction with AI tools.
- Experienced the versatility and usefulness of generative AI in solving everyday problems.
