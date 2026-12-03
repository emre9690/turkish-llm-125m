from importlib.util import find_spec
import math
import unittest
from unittest.mock import Mock

from benchmark_tr import (
    belebele_question,
    boun_sentences,
    score_choices,
    score_text,
    xcopa_question,
    xnli_question,
)


class BenchmarkInputTest(unittest.TestCase):
    def test_harness_belebele_prompt_and_one_based_label(self):
        item = belebele_question({
            "flores_passage": "Bir metin.",
            "question": " Soru nedir? ",
            **{f"mc_answer{i}": str(i) for i in range(1, 5)},
            "correct_answer_num": "4",
        })
        self.assertEqual(item.prompt, "P: Bir metin.\nQ: Soru nedir?\nA: 1\nB: 2\nC: 3\nD: 4\nAnswer:")
        self.assertEqual((item.num_choices, item.label), (4, 3))

    def test_turkish_choice_labels_and_boun_text(self):
        row = {"premise": "Yağmur yağdı.", "choice1": "Yer ıslandı.", "choice2": "Yer kurudu.", "label": 0}
        self.assertIn("sonucu", xcopa_question({**row, "question": "effect"}).prompt)
        self.assertIn("nedeni", xcopa_question({**row, "question": "cause"}).prompt)
        item = xnli_question({"premise": row["premise"], "hypothesis": row["choice1"], "label": 1})
        self.assertIn("\nB: Ne destekliyor ne de çelişiyor\n", item.prompt)
        self.assertEqual((item.num_choices, item.label), (3, 1))
        self.assertEqual(boun_sentences("# sent_id = 1\n# text = Iğdır.\n1\tIğdır\n"), ["Iğdır."])


@unittest.skipUnless(find_spec("lm_eval"), "install lm-eval to test the benchmark scorer")
class BenchmarkScoreTest(unittest.TestCase):
    def test_choice_scores_use_only_option_continuations(self):
        item = xnli_question({"premise": "Öncül", "hypothesis": "Hipotez", "label": 1})
        lm = Mock()
        lm.loglikelihood.return_value = [(-3.0, False), (-1.0, False), (-2.0, False)]
        self.assertEqual(score_choices(lm, [item]), {
            "correct": 1, "n": 1, "accuracy": 1.0, "chance": 1 / 3, "ties": 0,
        })
        requests = lm.loglikelihood.call_args.args[0]
        self.assertEqual([request.args for request in requests], [(item.prompt, f" {c}") for c in "ABC"])

    def test_bits_per_byte_is_weighted_by_utf8_bytes(self):
        lm = Mock()
        lm.tok_encode.side_effect = [[0], [1]]
        lm.tokenizer.decode.side_effect = ["İ", "ab"]
        lm.loglikelihood_rolling.return_value = [-math.log(2), -3 * math.log(2)]
        self.assertEqual(score_text(lm, ["İ", "ab"]), {
            "n": 2, "bytes": 4, "bits_per_byte": 1.0, "byte_perplexity": 2.0,
        })
