import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
from rag import load, validate, Retriever, ask_user


class RagTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = load(Path(__file__).with_name("faq.json"))
        cls.engine = Retriever(cls.docs)

    def test_all_cards(self):
        for doc in self.docs:
            self.assertEqual(ask_user(self.engine, doc["question"])["sources"], [doc])

    def test_no_match_no_call(self):
        model = Mock()
        for query in ("", "Что такое IMEI?", "Сколько стоит доставка?"):
            self.assertEqual(ask_user(self.engine, query, generate=model)["mode"], "abstain")
        model.assert_not_called()

    def test_valid_response(self):
        model = Mock(return_value=json.dumps({"answer": "Откройте заказ.", "ids": ["return"]}))
        result = ask_user(self.engine, "Как вернуть товар?", generate=model)
        self.assertEqual(result["sources"][0]["id"], "return")
        self.assertIn(self.docs[0]["answer"], model.call_args.args[0])

    def test_invalid_generation(self):
        for reply in ("{}", "bad", '{"answer":"ok","ids":["track"]}', "null"):
            result = ask_user(self.engine, "Как вернуть товар?", k=1, generate=lambda _: reply)
            self.assertFalse(result["sources"])

    def test_legacy(self):
        engine = Retriever([{"question": "Как вернуть товар?", "answer": "Через приложение"}])
        self.assertEqual(ask_user(engine, "Как вернуть товар?", generate=Mock())["mode"], "unverified")

    def test_bad_rows(self):
        for data in ([], [{}], [self.docs[0]] * 2):
            with self.assertRaises(ValueError):
                validate(data)

    def test_dense_reordering(self):
        engine = Retriever(self.docs[:2])
        engine.index = Mock()
        engine.encode = Mock(return_value=np.ones((1, 2)))
        engine.index.search.return_value = (np.array([[0.9, 0.1]]), np.array([[1, 0]]))
        hits = engine.search("xyz", k=10)
        self.assertEqual(hits[0][0]["id"], "address")
        self.assertAlmostEqual(hits[0][1], .54)
