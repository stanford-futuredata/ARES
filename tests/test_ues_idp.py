import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ares import ARES
from ares import ues_idp


class UESProviderTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        data = Path(tmp.name) / "examples.tsv"
        data.write_text("Query\tDocument\tAnswer\nQ1\tD1\tA1\nQ2\tD2\tA2\n")
        self.config = {
            "in_domain_prompts_dataset": str(data),
            "unlabeled_evaluation_set": str(data),
        }

    def test_provider_selection(self):
        cases = [
            ({}, "", 2),
            ({"documents": None, "azure_openai_config": None, "host_url": None}, "", 2),
            ({"documents": 0, "host_url": "None"}, "", 2),
            ({"documents": 1, "azure_openai_config": {"deployment_name": "test"}}, "_azure", 1),
            ({"vllm": True, "host_url": "http://localhost:8000/v1"}, "_vllm", 2),
        ]
        for options, suffix, count in cases:
            with self.subTest(options=options):
                model = ARES(ues_idp={**self.config, **options})
                # A zero context score skips both answer scorers.
                with ExitStack() as stack:
                    scorers = {}
                    for provider in ("", "_azure", "_vllm"):
                        name = "few_shot_context_relevance_scoring" + provider
                        scorers[provider] = stack.enter_context(
                            patch.object(ues_idp, name, return_value=0)
                        )
                    model.ues_idp()
                for name, scorer in scorers.items():
                    self.assertEqual(scorer.call_count, count if name == suffix else 0)

    def test_invalid_azure_config_is_rejected(self):
        with self.assertRaisesRegex(TypeError, "azure_openai_config"):
            ARES(ues_idp={**self.config, "azure_openai_config": "None"})

    def test_host_url_requires_vllm_and_vice_versa(self):
        for options in [{"vllm": True}, {"host_url": "http://localhost:8000/v1"}]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                ARES(ues_idp={**self.config, **options}).ues_idp()

    def test_dataset_is_still_required(self):
        with self.assertRaisesRegex(ValueError, "unlabeled_evaluation_set"):
            ARES(ues_idp={"in_domain_prompts_dataset": "prompts.tsv"})
