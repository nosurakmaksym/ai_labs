from google import genai
from google.genai import types

API_KEY = "AQ.Ab8RN6JWfnoVdudu3G0AUGrM59g5exWteONP0dZdhRaOHShSWA"  
client = genai.Client(api_key=API_KEY)
MODEL = "gemini-3.6-flash"

temperature = 0.7
top_p = 0.95
max_tokens = 1200
SYSTEM_INSTRUCTION = "Відповідай стисло, структуровано та лише по суті, без зайвої води."


def get_config(temp: float = None, p: float = None, tokens: int = None) -> types.GenerateContentConfig:
    return types.GenerateContentConfig(
        temperature=temperature if temp is None else temp,
        top_p=top_p if p is None else p,
        max_output_tokens=max_tokens if tokens is None else tokens,
        system_instruction=SYSTEM_INSTRUCTION
    )


def create_chat():
    return client.chats.create(model=MODEL)


def read_prompt() -> str:
    lines = []
    while True:
        line = input("\n>> " if not lines else "   ")
        if not lines:
            first = line.strip()
            if first.lower() in ("q", "exit") or first.startswith("/"):
                return first
        if line.strip() == "///":
            break
        lines.append(line)
    return "\n".join(lines).strip()


def split_chunks(text: str, size: int = 1500) -> list[str]:
    return [text[i:i + size] for i in range(0, len(text), size)]


chat = create_chat()

while True:
    prompt = read_prompt()

    if prompt.lower() in ("q", "exit"):
        print("")
        break

    if not prompt:
        continue

    if prompt == "/clear":
        chat = create_chat()
        print("Історію діалогу очищено.")
        continue

    if prompt.startswith("/temp"):
        try:
            temperature = float(prompt.split()[1])
            print(f"temperature = {temperature}")
        except (IndexError, ValueError):
            print("Приклад: /temp 0.5")
        continue

    if prompt.startswith("/topp"):
        try:
            top_p = float(prompt.split()[1])
            print(f"top_p = {top_p}")
        except (IndexError, ValueError):
            print("Приклад: /topp 0.8")
        continue

    if prompt.startswith("/tokens"):
        try:
            max_tokens = int(prompt.split()[1])
            print(f"max_output_tokens = {max_tokens}")
        except (IndexError, ValueError):
            print("Приклад: /tokens 1000")
        continue

    if prompt == "/chunk":
        print("Встав великий текст документа:")
        big_text = read_prompt()
        if not big_text:
            continue

        chunks = split_chunks(big_text)
        print(f"\nДокумент ({len(big_text)} симв.) розділено на {len(chunks)} фрагментів (C1..C{len(chunks)}).")

        try:
            summaries = []
            for i, chunk in enumerate(chunks, 1):
                res = client.models.generate_content(
                    model=MODEL,
                    contents=f"Виконай стисле узагальнення фрагмента C{i} технічного документа:\n\n{chunk}",
                    config=get_config(temp=0.2)
                )
                summary_text = res.text.strip()
                summaries.append(f"S{i} (узагальнення C{i}):\n{summary_text}")
                print(f"\n--- S{i} готово ---")
                print(summary_text)

            final = client.models.generate_content(
                model=MODEL,
                contents=(
                    "На основі отриманих проміжних узагальнень (S1..SN) сформуй єдине "
                    "загальне узагальнення всього документа:\n\n" + "\n\n".join(summaries)
                ),
                config=get_config(temp=0.2)
            )
            
            print(final.text)
        except Exception as e:
            print(f"\nПомилка: {e}")
        continue

    try:
        response = chat.send_message(
            prompt,
            config=get_config()
        )
        print("\nGemini:")
        print(response.text)
    except Exception as e:
        print(f"\nПомилка: {e}")