import unittest
from dataclasses import replace
from experiment_meta_neural import rich_features,subset
from prices import candidates
from test_solution import dialogue


class NeuralMetaTest(unittest.TestCase):
    def test_feature_augmentation_is_label_independent(self):
        chat = dialogue("За 120?","Нет","Тогда 150",target="150")
        first = rich_features([candidates(chat)],[.2,.7],[.3,.8],[.4,.9])
        second = rich_features([candidates(replace(chat,target="NONE"))],[.2,.7],[.3,.8],[.4,.9])
        self.assertEqual(first[0],second[0])
        self.assertFalse((first[1]==second[1]).all())

    def test_group_subset_keeps_none_rows_and_empty_chats(self):
        groups = [[],candidates(dialogue("За 120?")),candidates(dialogue("За 150 или 170"))]
        data = rich_features(groups,[.1,.2,.3],[.2,.3,.4],[.3,.4,.5])
        selected,positions = subset(data,groups,[0,2])
        self.assertEqual(selected[2],[3])
        self.assertEqual(len(selected[0]),3)
        self.assertEqual(positions.tolist(),[2,3,4])


if __name__=="__main__":
    unittest.main()
