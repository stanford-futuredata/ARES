import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from ares import ues_idp
from ares.RAG_Automatic_Evaluation import Evaluation_Functions as scores
from ares.RAG_Automatic_Evaluation import LLMJudge_RAG_Compared_Scoring as rag


class JudgeScoresTest(unittest.TestCase):
    @patch.object(scores, "time")
    @patch.object(scores, "openai")
    def test_verdict_and_missing_replies(self, client, timer):
        create = client.chat.completions.create
        count = {"failed": 0}
        replies = [
            "[[Yes]]",
            "[[No]]",
            "[[yes]]",
            "[ NO ]",
            "[[YES]]",
            "no label",
            "[[Yes]] [[No]]",
            "",
            None,
        ]
        results = []
        for reply in replies:
            create.return_value.choices = [Mock(message=Mock(content=reply))]
            results.append(
                scores.few_shot_context_relevance_scoring(
                    "prompt", "query", "document", "gpt", "Query", False, 0, count
                )
            )
        self.assertEqual(results[:5], [1, 0, 1, 0, 1])
        self.assertTrue(np.isnan(results[5:]).all())
        self.assertEqual(create.call_count, len(replies))
        self.assertEqual(count["failed"], 4)

        create.side_effect = RuntimeError("unavailable")
        result = scores.few_shot_context_relevance_scoring(
            "prompt", "query", "document", "gpt", "Query", False, 0, count
        )
        self.assertTrue(np.isnan(result))
        self.assertEqual(create.call_count, len(replies) + 5)
        self.assertEqual(count["failed"], 5)

    @patch.dict(os.environ, TOGETHER_API_KEY="offline")
    @patch.object(scores, "time")
    @patch.object(scores, "Together")
    def test_verdict_across_stream_chunks(self, client, timer):
        client.return_value.chat.completions.create.return_value = [
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))])
            for text in ["[[Y", "e", "s]]", None]
        ]
        result = scores.few_shot_context_relevance_scoring_togetherai(
            "prompt", "query", "document", "model", "Query", False, 0
        )
        self.assertEqual(result, 1)

    def test_missing_judgments_are_excluded_per_metric(self):
        rows = pd.DataFrame({"Query": ["A", "B", "C"], "Document": ["d"] * 3, "Answer": ["a"] * 3})
        with patch.object(ues_idp, "validate_inputs", return_value=(rows, rows, 3)), patch.object(
            ues_idp, "few_shot_context_relevance_scoring", side_effect=[1, np.nan, 0]
        ), patch.object(
            ues_idp, "few_shot_answer_relevance_scoring", return_value=np.nan
        ) as relevance, patch.object(
            ues_idp, "few_shot_answer_faithfulness_scoring", return_value=1
        ):
            result = ues_idp.ues_idp_config(
                "idp",
                "ues",
                "context",
                "relevance",
                "faithfulness",
                False,
                3,
                "gpt",
                False,
                None,
                None,
                0,
            )
        self.assertEqual(relevance.call_count, 1)
        self.assertEqual(result["Context Relevance Scores"], 0.5)
        self.assertEqual(result["Answer Relevance Scores"], 0)
        self.assertEqual(result["Answer Faithfulness Scores"], 0.5)

    def test_ppi_drops_incomplete_pairs_and_keeps_prediction_rows(self):
        label = "Context_Relevance_Label"
        pred = "prediction"
        labeled = pd.DataFrame(
            {
                "Query": list("abcd"),
                "Document": ["d"] * 4,
                "Answer": ["a"] * 4,
                label: [1, np.nan, 1, 0],
            }
        )
        unlabeled = pd.DataFrame({pred: [0, np.nan, 1]})
        params = dict(
            test_set=unlabeled,
            Y_labeled_predictions=[],
            Y_labeled_dataset=labeled,
            Y_labeled_dataloader=None,
            Yhat_unlabeled_dataset=unlabeled,
            alpha=0.05,
            num_trials=1,
            model=None,
            device="cpu",
            model_choice="gpt",
            context_relevance_system_prompt="",
            answer_faithfulness_system_prompt="",
            answer_relevance_system_prompt="",
            few_shot_examples=labeled,
            metric=None,
            prediction_column=pred,
            label_column=label,
            test_set_selection="test",
            LLM_judge_ratio_predictions=[],
            validation_set_lengths=[],
            validation_set_ratios=[],
            ppi_confidence_intervals=[],
            accuracy_scores=[],
            results=None,
            checkpoint=None,
            llm_judge="gpt",
            vllm=False,
            host_url=None,
            request_delay=0,
            debug_mode=False,
            prediction_filepath="None",
            azure_openai_config=None,
        )
        with patch.object(
            rag, "few_shot_context_relevance_scoring", side_effect=[1, 0, np.nan, 1]
        ), patch.object(rag, "calculate_ppi", return_value=(np.array([0, 1]), None, None)) as ppi:
            result = rag.evaluate_and_scoring_data(params)
        y, labeled_predictions, unlabeled_predictions = ppi.call_args.args[:3]
        np.testing.assert_array_equal(y, [1, 0])
        np.testing.assert_array_equal(labeled_predictions, [1, 1])
        np.testing.assert_array_equal(unlabeled_predictions, [0, 1])
        self.assertEqual(len(unlabeled), 3)
        self.assertEqual(result["Number_of_Examples_in_Evaluation_Set"], 2)
        self.assertEqual(result["Annotated_Examples_used_for_PPI"], 2)

    def test_machine_labels_distinguish_missing_from_negative_context(self):
        label = "Answer_Relevance_Label"
        rows = pd.DataFrame(
            {"Query": ["A", "B", "C"], "Document": ["d"] * 3, "Answer": ["a"] * 3, label: np.nan}
        )
        with patch.object(
            rag, "few_shot_context_relevance_scoring", side_effect=[np.nan, 0, 1]
        ), patch.object(rag, "few_shot_answer_relevance_scoring", return_value=1) as score:
            rag.apply_labeling_functions(
                rows,
                rows["Query"],
                "gpt",
                "Query",
                False,
                None,
                False,
                0,
                {"failed": 0},
                rows,
                "prompt",
                label,
                None,
            )
        np.testing.assert_equal(rows[label].to_numpy(), [np.nan, 0, 1])
        self.assertEqual(score.call_count, 1)
