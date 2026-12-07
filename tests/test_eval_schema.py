import json
import unittest

from evaluation.eval_ifeval import ifeval_sample


class IfevalSchemaTests(unittest.TestCase):
    def test_string_and_mapping_kwargs_preserve_original_sample(self):
        record = {
            'key': 13,
            'prompt': 'Write at least seven words.',
            'instruction_id_list': ['length_constraints:number_words'],
            'kwargs': [{'num_words': 7, 'relation': 'at least', 'unused': None}],
        }
        mapping = ifeval_sample(record)
        encoded = ifeval_sample({**record, 'kwargs': [json.dumps(record['kwargs'][0])]})
        self.assertEqual(mapping.id, encoded.id)
        self.assertEqual(mapping.input, encoded.input)
        self.assertEqual(mapping.metadata, encoded.metadata)
        self.assertEqual(mapping.metadata['kwargs'], {0: {'num_words': 7, 'relation': 'at least'}})
        self.assertIn('unused', record['kwargs'][0])


if __name__ == '__main__':
    unittest.main()
