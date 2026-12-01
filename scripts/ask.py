"""Проверка сервиса из командной строки, без API:  python -m scripts.ask "How do I unpublish my site?" """
import asyncio
import sys

from app.config import get_settings
from app.rag import RAGService


async def main(question: str):
    rag = RAGService(get_settings())
    a = await rag.answer(question)
    print(a.answer)
    print("\nИСТОЧНИКИ:")
    for src in a.sources:
        print(f"  [{src['n']}] {src['title']} — {src['url']}")
    print("\nвремя, мс:", a.timings_ms)
    print("токены:", a.usage)


if __name__ == "__main__":
    asyncio.run(main(" ".join(sys.argv[1:]) or "How do I unpublish my site?"))
