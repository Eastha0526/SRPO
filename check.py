def count_lines(path="prompt.txt"):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return sum(1 for _ in f)
    except FileNotFoundError:
        print(f"파일을 찾을 수 없습니다: {path}")
        return None

if __name__ == "__main__":
    n = count_lines("prompts.txt")
    if n is not None:
        print(n)
