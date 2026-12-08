import os
from getpass import getpass
from datetime import datetime
from google import genai
from google.genai import types

MODEL = "gemini-3.6-flash"

SYSTEM_INSTRUCTION = (
    "Ти — інтелектуальний АІ-агент «Генератор тестів». "
    "Твої функції: виділяти основні поняття теми, створювати тестові запитання з варіантами відповідей (А, Б, В, Г), "
    "перевіряти відповіді студента та формувати підсумковий результат.\n"
    "Правила роботи:\n"
    "1. Завжди спирайся на історію діалогу (Memory): пам'ятай обрану тему, згенеровані тобою запитання та правильні відповіді на них.\n"
    "2. Перед виконанням кожного завдання спочатку виводь короткий нумерований план у блоці «План дій:».\n"
    "3. Під час перевірки відповідей студента обов'язково виклич інструмент calculate_score(correct, total) для точного обчислення відсотка й оцінки.\n"
    "4. Якщо користувач просить зберегти результат або завершити тестування — виклич інструмент save_test_report(topic, summary).\n"
    "5. Після виклику інструментів сформуй чітку фінальну відповідь у блоці «Відповідь:»."
)

TOOL_LOGS: list[str] = []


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


def calculate_score(correct: int, total: int) -> str:
    if total <= 0:
        output = "Помилка: загальна кількість запитань має бути більшою за 0."
    elif correct < 0 or correct > total:
        output = f"Помилка: кількість правильних відповідей ({correct}) не може бути меншою за 0 або більшою за {total}."
    else:
        percent = round((correct / total) * 100, 2)
        if percent >= 90:
            grade = "Відмінно (5)"
        elif percent >= 70:
            grade = "Добре (4)"
        elif percent >= 50:
            grade = "Задовільно (3)"
        else:
            grade = "Незадовільно (2)"
        output = f"Результат: {correct} з {total} ({percent}%). Оцінка: {grade}."

    TOOL_LOGS.append(f"[Tool: calculate_score] Вхід: correct={correct}, total={total} -> {output}")
    return output


def save_test_report(topic: str, summary: str) -> str:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    record = f"[{timestamp}] Тема: {topic}\n{summary}\n{'-' * 50}\n"
    with open("test_results.txt", "a", encoding="utf-8") as f:
        f.write(record)

    output = "Протокол тестування успішно збережено у файл test_results.txt."
    TOOL_LOGS.append(f"[Tool: save_test_report] Тема: {topic!r} -> {output}")
    return output


def create_chat_session(client: genai.Client):
    return client.chats.create(
        model=MODEL,
        config=types.GenerateContentConfig(
            temperature=0.2,
            max_output_tokens=2000,
            system_instruction=SYSTEM_INSTRUCTION,
            tools=[calculate_score, save_test_report],
        ),
    )


def main():
    api_key = load_api_key()
    client = genai.Client(api_key=api_key)
    chat = create_chat_session(client)

    
    while True:
        try:
            user_input = input(">> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nРоботу завершено.")
            break

        if not user_input:
            continue
        if user_input.lower() == "exit":
            print("Роботу завершено.")
            break
        if user_input.lower() == "clear":
            chat = create_chat_session(client)
            print("[Система] Пам'ять діалогу очищено.\n")
            continue

        TOOL_LOGS.clear()
        try:
            response = chat.send_message(user_input)
            if TOOL_LOGS:
                for log in TOOL_LOGS:
                    print(log)
            else:
                print("Інструменти не викликалися.")
            print(f"\nАгент:\n{response.text.strip()}\n")
        except Exception as e:
            print(f"\n[Помилка]: {e}\n")


if __name__ == "__main__":
    main()