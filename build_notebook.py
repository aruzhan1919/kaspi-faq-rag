"""Build a standalone Colab notebook from the tested module without execution outputs."""
from pathlib import Path
import json

root = Path(__file__).resolve().parent
cells = []


def cell(text, markdown=False):
    body = dict(cell_type="markdown" if markdown else "code", metadata={},
                source=text.strip().splitlines(keepends=True))
    if not markdown:
        body.update(execution_count=None, outputs=[])
    cells.append(body)


code = (root / "rag.py").read_text(encoding="utf-8")
cell("""# Kaspi FAQ Assistant · Поиск с источниками
Учебный проект, без связи с официальной поддержкой. Запусти все ячейки сверху вниз.
По умолчанию работает локальный поиск. В конце можно отдельно включить FAISS и Gemini.
Для базового режима нужны NumPy и scikit-learn. В Colab они обычно установлены.""", True)
cell("## 1. Проверяем структуру FAQ\nОдна строка — один документ. Сохраняем ссылку вместе с ответом.", True)
cell(code[:code.index("class Retriever")])
cell("docs = validate(" + (root / "faq.json").read_text(encoding="utf-8").strip() +
     ")\nprint(len(docs), docs[0])")
cell("""## 2. Индекс
Символьные фрагменты длиной от 3 до 5 помогают находить разные формы слова.
В гибридном режиме добавляем косинусную близость нормированных эмбеддингов. Чем выше балл, тем ближе текст.
В исходном IndexFlatL2 направление сравнения было обратным.""", True)
cell(code[code.index("class Retriever"):code.index("def gemini")])
cell('engine = Retriever(docs)\nquestion = "Как вернуть товар?"\nfor doc, score in engine.search(question):\n    print(round(score, 3), doc["question"])')
cell("""## 3. Ответ
Порог применяется к каждому из трёх кандидатов. Без модели показываем лучшую карточку.
С моделью проверяем, что ID источников есть в переданном контексте. Это не проверка фактов в каждой фразе.""", True)
cell(code[code.index("def gemini"):code.index("def main")])
cell('for query in [question, "Что такое IMEI?", "Можно изменить адрес доставки?"]:\n    print(query, ask_user(engine, query), sep="\\n")')
cell("## 4. Оценка\nСравни ранжирование с итогом после фильтра. Это небольшой набор для разработки.", True)
ev = (root / "evaluate.py").read_text(encoding="utf-8")
cell(ev[ev.index("CASES ="):ev.index("if __name__")] + "\nevaluate(engine)")
cell("""## 5. По желанию · FAISS и Gemini
Для гибридного поиска раскомментируй установку пакетов и следующие две строки. Первая загрузка модели требует интернета.
Для генерации отдельно установи google-genai и добавь GEMINI_API_KEY и GEMINI_MODEL в Colab Secrets.
Используй новый ключ. Внешнему API будут отправлены вопрос и отобранные карточки. Возможна оплата.
До публикации очисти выводы ячеек.""", True)
cell('''# %pip install -q faiss-cpu sentence-transformers
# engine = Retriever(docs, hybrid=True)
# evaluate(engine)''')
cell('''# %pip install -q google-genai
# from google.colab import userdata
# for name in ("GEMINI_API_KEY", "GEMINI_MODEL"):
#     os.environ[name] = userdata.get(name)
# print(ask_user(engine, question, generate=gemini))''')
notebook = dict(cells=cells, metadata={"kernelspec": {"display_name": "Python 3",
                "language": "python", "name": "python3"}}, nbformat=4, nbformat_minor=4)
(root / "kaspi_faq_rag.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
