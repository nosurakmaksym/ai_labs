import sys
import json


def handle_request(req: dict) -> dict:
    req_id = req.get("id")
    method = req.get("method")
    params = req.get("params", {})

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "edu-mcp-server", "version": "1.0.0"},
                "capabilities": {"tools": {}, "resources": {}},
            },
        }

    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "tools": [
                    {
                        "name": "calculate_test_grade",
                        "description": "Обчислює відсоток правильних відповідей та виставляє оцінку за 5-бальною шкалою.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "correct": {"type": "integer", "description": "Кількість правильних відповідей"},
                                "total": {"type": "integer", "description": "Загальна кількість запитань"},
                            },
                            "required": ["correct", "total"],
                        },
                    }
                ]
            },
        }

    if method == "resources/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "resources": [
                    {
                        "uri": "edu://syllabus/topics",
                        "name": "Перелік екзаменаційних тем курсу ШІ",
                        "mimeType": "text/plain",
                    }
                ]
            },
        }

    if method == "resources/read":
        uri = params.get("uri")
        if uri == "edu://syllabus/topics":
            text = (
                "Екзаменаційні теми: 1) Prompt Engineering; 2) RAG та векторні БД; "
                "3) Fine-tuning; 4) AI-агенти та Tool Calling; 5) Мультиагентні системи та MCP."
            )
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"contents": [{"uri": uri, "mimeType": "text/plain", "text": text}]},
            }

    if method == "tools/call":
        tool_name = params.get("name")
        args = params.get("arguments", {})
        if tool_name == "calculate_test_grade":
            correct = int(args.get("correct", 0))
            total = int(args.get("total", 1))
            percent = round((correct / max(1, total)) * 100, 2)
            grade = 5 if percent >= 90 else (4 if percent >= 75 else (3 if percent >= 60 else 2))
            text = f"MCP Server обчислив: {correct}/{total} ({percent}%), оцінка = {grade}."
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": text}]},
            }

    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": "Method not found"}}


def main():
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        request = json.loads(line)
        response = handle_request(request)
        sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()