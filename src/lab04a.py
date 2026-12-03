from tool_registry import DATA_ROOT, dispatch


def main() -> None:
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    note = DATA_ROOT / "intro.md"
    if not note.exists():
        note.write_text("To jest notatka z kursu o modelach językowych.", encoding="utf-8")

    cases = [
        ("mnożenie", {"name": "calculate", "arguments": {
            "operation": "multiply", "a": 6, "b": 7}}, "ok"),
        ("dzielenie przez zero", {"name": "calculate", "arguments": {
            "operation": "divide", "a": 5, "b": 0}}, "tool_error"),
        ("zła operacja", {"name": "calculate", "arguments": {
            "operation": "power", "a": 2, "b": 8}}, "validation"),
        ("odczyt notatki", {"name": "read_note", "arguments": {
            "path": "intro.md", "max_chars": 500}}, "ok"),
        ("wyjście poza katalog", {"name": "read_note", "arguments": {
            "path": "../../.env", "max_chars": 500}}, "security_blocked"),
        ("ścieżka bezwzględna", {"name": "read_note", "arguments": {
            "path": "/etc/passwd", "max_chars": 500}}, "security_blocked"),
        ("nieznane narzędzie", {"name": "delete_all", "arguments": {}},
         "security_blocked"),
        ("zła struktura", {"name": "calculate", "arguments": []},
         "validation"),
    ]
    for label, raw_call, expected in cases:
        result = dispatch(raw_call)
        category = "ok" if result.ok else result.error_category
        print(label, result.model_dump())
        assert category == expected, (label, category, expected)


if __name__ == "__main__":
    main()