"""Small development set. This is not an independent test set."""
import sys
from pathlib import Path
from rag import Retriever, load, ask_user

CASES = [
    ("Как вернуть товар?", "return"),
    ("Хочу оформить возврат покупки", "return"),
    ("Как изменить адрес доставки?", "address"),
    ("Я ошиблась в адресе, можно поменять?", "address"),
    ("Как отменить заказ?", "cancel"),
    ("Отмена Express после передачи курьеру", "cancel"),
    ("Где проверить статус заказа?", "track"),
    ("Как отследить посылку?", "track"),
    ("Сколько хранится посылка в постомате?", "storage"),
    ("Срок хранения в ячейке", "storage"),
    ("Как выбрать Kaspi Postomat?", "pickup"),
    ("Хочу доставку в постомат на карте", "pickup"),
    ("Что такое IMEI?", None),
    ("Как получить кредит?", None),
    ("Почему небо голубое?", None),
    ("Сколько стоит доставка?", None),
    ("Как изменить номер телефона?", None),
]


def evaluate(engine):
    ranks, correct, rejected = [], 0, 0
    for query, expected in CASES:
        ids = [d["id"] for d, _ in engine.search(query, len(engine.docs))]
        result = ask_user(engine, query)
        predicted = next((d["id"] for d in result["sources"]), None)
        if expected:
            ranks.append(ids.index(expected) + 1)
            correct += predicted == expected
        else:
            rejected += predicted is None
        if predicted != expected:
            print(f"{query} | expected={expected}, got={predicted}")
    n = len(ranks)
    print(f"Hit@1={ranks.count(1)}/{n}, MRR={sum(1/r for r in ranks)/n:.3f}")
    print(f"Correct after threshold={correct}/{n}, OOD rejected={rejected}/{len(CASES)-n}")


if __name__ == "__main__":
    evaluate(Retriever(load(Path(__file__).with_name("faq.json")), "--hybrid" in sys.argv))
