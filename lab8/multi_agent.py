import os
from getpass import getpass
from google import genai
from google.genai import types

MODEL = "gemini-3.6-flash"


def load_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    if os.path.exists(".env"):
        with open(".env", "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("GEMINI_API_KEY="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    return getpass("Введіть GEMINI_API_KEY (символи приховано): ").strip()


def call_agent(client: genai.Client, system_prompt: str, user_payload: str) -> str:
    response = client.models.generate_content(
        model=MODEL,
        contents=user_payload,
        config=types.GenerateContentConfig(
            temperature=0.2,
            max_output_tokens=2000,
            system_instruction=system_prompt,
        ),
    )
    return response.text.strip()


def planner_agent(client: genai.Client, task: str) -> str:
    system_prompt = (
        "Ти — Агент-планувальник у системі підготовки навчальних тестів. "
        "Твоє завдання: проаналізувати запит користувача, виділити 4–5 ключових понять теми "
        "та скласти чіткий покроковий план створення тесту для Агента-виконавця. "
        "Самі тестові запитання не пиши — сформуй лише план і перелік понять."
    )
    return call_agent(client, system_prompt, f"Завдання користувача: {task}")


def executor_agent(client: genai.Client, task: str, plan: str) -> str:
    system_prompt = (
        "Ти — Агент-виконавець. На основі завдання та плану від Агента-планувальника "
        "створи тестові запитання закритого типу (по 4 варіанти відповіді: А, Б, В, Г). "
        "Після запитань обов'язково додай блок «Правильні відповіді та короткі пояснення»."
    )
    payload = f"Завдання: {task}\n\nПлан від Агента-планувальника:\n{plan}"
    return call_agent(client, system_prompt, payload)


def reviewer_agent(client: genai.Client, task: str, plan: str, draft_test: str) -> str:
    system_prompt = (
        "Ти — Агент-перевіряльник (експерт з якості тестів). "
        "Перевір чернетку тесту від Агента-виконавця на відповідність плану, фактичну точність, "
        "однозначність формулювань та правильність вказаних ключів.\n"
        "Сформуй відповідь у двох частинах:\n"
        "1. «Результат перевірки:» (оцінка якості, знайдені неточності або підтвердження, що помилок немає).\n"
        "2. «Фінальний затверджений тест:» (остаточна відредагована версія тесту з ключами)."
    )
    payload = (
        f"Початкове завдання: {task}\n\n"
        f"План:\n{plan}\n\n"
        f"Чернетка тесту від виконавця:\n{draft_test}"
    )
    return call_agent(client, system_prompt, payload)


def run_multi_agent_pipeline(client: genai.Client, task: str):
    print("=" * 70)
    print(f"ЗАВДАННЯ: {task}")
    print("=" * 70)

    plan = planner_agent(client, task)
    print("\n[1] АГЕНТ-ПЛАНУВАЛЬНИК (План та ключові поняття):\n")
    print(plan)

    draft = executor_agent(client, task, plan)
    print("\n" + "-" * 70)
    print("[2] АГЕНТ-ВИКОНАВЕЦЬ (Згенерований тест та ключі):\n")
    print(draft)

    final_output = reviewer_agent(client, task, plan, draft)
    print("\n" + "-" * 70)
    print("[3] АГЕНТ-ПЕРЕВІРЯЛЬНИК (Перевірка та фінальний результат):\n")
    print(final_output)
    print("=" * 70 + "\n")


if __name__ == "__main__":
    api_key = load_api_key()
    gemini_client = genai.Client(api_key=api_key)

    print("Мультиагентну систему запущено. Введіть завдання або 'exit' для виходу.\n")
    while True:
        user_task = input("Введіть завдання (тему тесту): ").strip()
        if not user_task:
            continue
        if user_task.lower() == "exit":
            break
        run_multi_agent_pipeline(gemini_client, user_task)