import sys

import json
import subprocess
from google import genai
from google.genai import types
from multi_agent import load_api_key, MODEL


class SimpleMCPClient:
    def __init__(self, server_script: str):
        self.proc = subprocess.Popen(
            [sys.executable, server_script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        self._id = 0

    def send_rpc(self, method: str, params: dict = None) -> dict:
        self._id += 1
        msg = {"jsonrpc": "2.0", "id": self._id, "method": method, "params": params or {}}
        self.proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        raw = self.proc.stdout.readline()
        return json.loads(raw)["result"]

    def close(self):
        self.proc.terminate()


def main():
    mcp = SimpleMCPClient("mcp_server.py")

    init_info = mcp.send_rpc("initialize")
    print("[MCP Client] Підключено до:", init_info["serverInfo"])

    resources = mcp.send_rpc("resources/list")["resources"]
    resource_data = mcp.send_rpc("resources/read", {"uri": resources[0]["uri"]})["contents"][0]["text"]
    print("[MCP Client] Зчитано Resource:", resource_data)

    mcp_tools = mcp.send_rpc("tools/list")["tools"]
    print("[MCP Client] Знайдено MCP Tools:", [t["name"] for t in mcp_tools])

    tool_decl = types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name=t["name"],
                description=t["description"],
                parameters=t["inputSchema"],
            )
            for t in mcp_tools
        ]
    )

    client = genai.Client(api_key=load_api_key())
    user_query = (
        f"Контекст із MCP-ресурсу: {resource_data}\n"
        "Запит студента: Я склав тест за цими темами на 11 правильних із 13. "
        "Порахуй мій відсоток та оцінку через інструмент."
    )

    response = client.models.generate_content(
        model=MODEL,
        contents=user_query,
        config=types.GenerateContentConfig(temperature=0.1, tools=[tool_decl]),
    )

    for part in response.candidates[0].content.parts:
        if part.function_call:
            fc = part.function_call
            print(f"[LLM -> MCP Client] Запит на виклик: {fc.name}({dict(fc.args)})")
            tool_result = mcp.send_rpc("tools/call", {"name": fc.name, "arguments": dict(fc.args)})
            tool_text = tool_result["content"][0]["text"]
            print(f"[MCP Server -> MCP Client] Відповідь сервера: {tool_text}")

            final_resp = client.models.generate_content(
                model=MODEL,
                contents=[
                    types.Content(role="user", parts=[types.Part.from_text(text=user_query)]),
                    response.candidates[0].content,
                    types.Content(
                        role="user",
                        parts=[types.Part.from_function_response(name=fc.name, response={"result": tool_text})],
                    ),
                ],
                config=types.GenerateContentConfig(temperature=0.1),
            )
            print("\n[Фінальна відповідь LLM]:\n" + final_resp.text.strip())

    mcp.close()


if __name__ == "__main__":
    main()