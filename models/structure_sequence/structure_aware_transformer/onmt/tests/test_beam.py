import unittest
from onmt.translate.beam import Beam, GNMTGlobalScorer

import torch


class GlobalScorerStub(object):
    def update_global_state(self, beam):
        pass

    def score(self, beam, scores):
        return scores


class TestBeam(unittest.TestCase):
    BLOCKED_SCORE = -10e20

    def test_advance_with_all_repeats_gets_blocked(self):

        beam_sz = 5
        n_words = 100
        repeat_idx = 47
        ngram_repeat = 3
        beam = Beam(beam_sz, 0, 1, 2, n_best=2,
                    exclusion_tokens=set(),
                    global_scorer=GlobalScorerStub(),
                    block_ngram_repeat=ngram_repeat)
        for i in range(ngram_repeat + 4):

            word_probs = torch.full((beam_sz, n_words), -float('inf'))
            word_probs[0, repeat_idx] = 0
            attns = torch.randn(beam_sz)
            beam.advance(word_probs, attns)
            if i <= ngram_repeat:
                self.assertTrue(
                    beam.scores.equal(
                        torch.tensor(
                            [0] + [-float('inf')] * (beam_sz - 1))))
            else:
                self.assertTrue(
                    beam.scores.equal(torch.tensor(
                        [self.BLOCKED_SCORE] * beam_sz)))

    def test_advance_with_some_repeats_gets_blocked(self):

        beam_sz = 5
        n_words = 100
        repeat_idx = 47
        ngram_repeat = 3
        beam = Beam(beam_sz, 0, 1, 2, n_best=2,
                    exclusion_tokens=set(),
                    global_scorer=GlobalScorerStub(),
                    block_ngram_repeat=ngram_repeat)
        for i in range(ngram_repeat + 4):

            word_probs = torch.full((beam_sz, n_words), -float('inf'))
            if i == 0:



                word_probs[0, repeat_idx] = -0.1
                word_probs[0, repeat_idx + i + 1] = -2.3
            else:

                word_probs[0, repeat_idx] = 0

                word_probs[1, repeat_idx + i + 1] = 0
            attns = torch.randn(beam_sz)
            beam.advance(word_probs, attns)
            if i <= ngram_repeat:
                self.assertFalse(beam.scores[0].eq(self.BLOCKED_SCORE))
                self.assertFalse(beam.scores[1].eq(self.BLOCKED_SCORE))
            else:

                self.assertFalse(beam.scores[0].eq(self.BLOCKED_SCORE))
                self.assertTrue(
                    beam.scores[1:].equal(torch.tensor(
                        [self.BLOCKED_SCORE] * (beam_sz - 1))))

    def test_repeating_excluded_index_does_not_die(self):

        beam_sz = 5
        n_words = 100
        repeat_idx = 47
        repeat_idx_ignored = 7
        ngram_repeat = 3
        beam = Beam(beam_sz, 0, 1, 2, n_best=2,
                    exclusion_tokens=set([repeat_idx_ignored]),
                    global_scorer=GlobalScorerStub(),
                    block_ngram_repeat=ngram_repeat)
        for i in range(ngram_repeat + 4):

            word_probs = torch.full((beam_sz, n_words), -float('inf'))
            if i == 0:
                word_probs[0, repeat_idx] = -0.1
                word_probs[0, repeat_idx + i + 1] = -2.3
                word_probs[0, repeat_idx_ignored] = -5.0
            else:

                word_probs[0, repeat_idx] = 0

                word_probs[1, repeat_idx + i + 1] = 0

                word_probs[2, repeat_idx_ignored] = 0
            attns = torch.randn(beam_sz)
            beam.advance(word_probs, attns)
            if i <= ngram_repeat:
                self.assertFalse(beam.scores[0].eq(self.BLOCKED_SCORE))
                self.assertFalse(beam.scores[1].eq(self.BLOCKED_SCORE))
                self.assertFalse(beam.scores[2].eq(self.BLOCKED_SCORE))
            else:


                self.assertFalse(beam.scores[0].eq(self.BLOCKED_SCORE))



                self.assertTrue(beam.scores[0].eq(-2.3))
                self.assertFalse(beam.scores[1].eq(self.BLOCKED_SCORE))
                self.assertTrue(beam.scores[1].eq(-5.0))
                self.assertTrue(
                    beam.scores[2:].equal(torch.tensor(
                        [self.BLOCKED_SCORE] * (beam_sz - 2))))

    def test_doesnt_predict_eos_if_shorter_than_min_len(self):




        beam_sz = 5
        n_words = 100
        _non_eos_idxs = [47, 51, 13, 88, 99]
        valid_score_dist = torch.log_softmax(torch.tensor(
            [6., 5., 4., 3., 2., 1.]), dim=0)
        min_length = 5
        eos_idx = 2
        beam = Beam(beam_sz, 0, 1, eos_idx, n_best=2,
                    exclusion_tokens=set(),
                    min_length=min_length,
                    global_scorer=GlobalScorerStub(),
                    block_ngram_repeat=0)
        for i in range(min_length + 4):

            word_probs = torch.full((beam_sz, n_words), -float('inf'))
            if i == 0:

                word_probs[0, eos_idx] = valid_score_dist[0]


                for j, score in zip(_non_eos_idxs, valid_score_dist[1:]):
                    word_probs[0, j] = score
            else:

                word_probs[0, eos_idx] = valid_score_dist[0]

                for k, (j, score) in enumerate(
                        zip(_non_eos_idxs, valid_score_dist[1:])):
                    beam_idx = min(beam_sz-1, k)
                    word_probs[beam_idx, j] = score

            attns = torch.randn(beam_sz)
            beam.advance(word_probs, attns)
            if i < min_length:
                expected_score_dist = (i+1) * valid_score_dist[1:]
                self.assertTrue(beam.scores.allclose(expected_score_dist))
            elif i == min_length:


                self.assertEqual(beam.finished[0][1], beam.min_length + 1)

                self.assertEqual(beam.finished[0][2], 0)
            else:


                pass

    def test_beam_is_done_when_n_best_beams_eos_using_min_length(self):


        beam_sz = 5
        n_words = 100
        _non_eos_idxs = [47, 51, 13, 88, 99]
        valid_score_dist = torch.log_softmax(torch.tensor(
            [6., 5., 4., 3., 2., 1.]), dim=0)
        min_length = 5
        eos_idx = 2
        beam = Beam(beam_sz, 0, 1, eos_idx, n_best=2,
                    exclusion_tokens=set(),
                    min_length=min_length,
                    global_scorer=GlobalScorerStub(),
                    block_ngram_repeat=0)
        for i in range(min_length + 4):

            word_probs = torch.full((beam_sz, n_words), -float('inf'))
            if i == 0:

                word_probs[0, eos_idx] = valid_score_dist[0]


                for j, score in zip(_non_eos_idxs, valid_score_dist[1:]):
                    word_probs[0, j] = score
            elif i <= min_length:

                word_probs[1, eos_idx] = valid_score_dist[0]

                for k, (j, score) in enumerate(
                        zip(_non_eos_idxs, valid_score_dist[1:])):
                    beam_idx = min(beam_sz-1, k)
                    word_probs[beam_idx, j] = score
            else:
                word_probs[0, eos_idx] = valid_score_dist[0]
                word_probs[1, eos_idx] = valid_score_dist[0]

                for k, (j, score) in enumerate(
                        zip(_non_eos_idxs, valid_score_dist[1:])):
                    beam_idx = min(beam_sz-1, k)
                    word_probs[beam_idx, j] = score

            attns = torch.randn(beam_sz)
            beam.advance(word_probs, attns)
            if i < min_length:
                self.assertFalse(beam.done)
            elif i == min_length:

                self.assertEqual(beam.finished[0][1], beam.min_length + 1)
                self.assertEqual(beam.finished[0][2], 1)
                self.assertFalse(beam.done)
            else:

                self.assertEqual(beam.finished[1][1], beam.min_length + 2)
                self.assertEqual(beam.finished[1][2], 0)
                self.assertTrue(beam.done)


class TestBeamAgainstReferenceCase(unittest.TestCase):
    BEAM_SZ = 5
    EOS_IDX = 2
    N_WORDS = 8
    N_BEST = 3
    DEAD_SCORE = -1e20
    INP_SEQ_LEN = 53

    def init_step(self, beam):

        init_scores = torch.log_softmax(torch.tensor(
            [[0, 0, 0, 4, 5, 3, 2, 1]], dtype=torch.float), dim=1)
        expected_beam_scores, expected_preds_0 = init_scores.topk(self.BEAM_SZ)
        beam.advance(init_scores, torch.randn(self.BEAM_SZ, self.INP_SEQ_LEN))
        self.assertTrue(beam.scores.allclose(expected_beam_scores))
        self.assertTrue(beam.next_ys[-1].equal(expected_preds_0[0]))
        self.assertFalse(beam.eos_top)
        self.assertFalse(beam.done)
        return expected_beam_scores

    def first_step(self, beam, expected_beam_scores, expected_len_pen):

        assert len(beam.finished) == 0
        scores_1 = torch.log_softmax(torch.tensor(
            [[0, 0,  0, .3,   0, .51, .2, 0],
             [0, 0, 1.5,  0,   0,   0,  0, 0],
             [0, 0,  0,  0, .49, .48,  0, 0],
             [0, 0, 0, .2, .2, .2, .2, .2],
             [0, 0, 0, .2, .2, .2, .2, .2]]
        ), dim=1)

        beam.advance(scores_1, torch.randn(self.BEAM_SZ, self.INP_SEQ_LEN))

        new_scores = scores_1 + expected_beam_scores.t()
        expected_beam_scores, unreduced_preds = new_scores.view(-1).topk(
            self.BEAM_SZ, 0, True, True)
        expected_bptr_1 = unreduced_preds / self.N_WORDS

        expected_preds_1 = unreduced_preds - expected_bptr_1 * self.N_WORDS

        self.assertTrue(beam.scores.allclose(expected_beam_scores))
        self.assertTrue(beam.next_ys[-1].equal(expected_preds_1))
        self.assertTrue(beam.prev_ks[-1].equal(expected_bptr_1))
        self.assertEqual(len(beam.finished), 1)
        self.assertEqual(beam.finished[0][2], 2)
        self.assertEqual(beam.finished[0][1], 2)
        self.assertEqual(beam.finished[0][0],
                         expected_beam_scores[2] / expected_len_pen)
        self.assertFalse(beam.eos_top)
        self.assertFalse(beam.done)
        return expected_beam_scores

    def second_step(self, beam, expected_beam_scores, expected_len_pen):

        scores_2 = torch.log_softmax(torch.tensor(
            [[0, 0,  0, .3,   0, .51, .2, 0],
             [0, 0, 0,  0,   0,   0,  0, 0],
             [0, 0,  0,  0, 5000, .48,  0, 0],
             [0, 0, 50, .2, .2, .2, .2, .2],
             [0, 0, 0, .2, .2, .2, .2, .2]]
        ), dim=1)

        beam.advance(scores_2, torch.randn(self.BEAM_SZ, self.INP_SEQ_LEN))

        new_scores = scores_2 + expected_beam_scores.unsqueeze(1)
        new_scores[2] = self.DEAD_SCORE
        expected_beam_scores, unreduced_preds = new_scores.view(-1).topk(
            self.BEAM_SZ, 0, True, True)
        expected_bptr_2 = unreduced_preds / self.N_WORDS

        expected_preds_2 = unreduced_preds - expected_bptr_2 * self.N_WORDS

        self.assertTrue(beam.scores.allclose(expected_beam_scores))
        self.assertTrue(beam.next_ys[-1].equal(expected_preds_2))
        self.assertTrue(beam.prev_ks[-1].equal(expected_bptr_2))
        self.assertEqual(len(beam.finished), 2)

        self.assertEqual(beam.finished[1][2], 0)

        self.assertEqual(expected_bptr_2[0], 3)
        self.assertEqual(beam.finished[1][1], 3)
        self.assertEqual(beam.finished[1][0],
                         expected_beam_scores[0] / expected_len_pen)
        self.assertTrue(beam.eos_top)
        self.assertFalse(beam.done)
        return expected_beam_scores

    def third_step(self, beam, expected_beam_scores, expected_len_pen):

        scores_3 = torch.log_softmax(torch.tensor(
            [[0, 0,  5000, 0,   5000, .51, .2, 0],
             [0, 0, 0,  0,   0,   0,  0, 0],
             [0, 0,  0,  0, 0, 5000,  0, 0],
             [0, 0, 0, .2, .2, .2, .2, .2],
             [0, 0, 50, 0, .2, .2, .2, .2]]
        ), dim=1)

        beam.advance(scores_3, torch.randn(self.BEAM_SZ, self.INP_SEQ_LEN))

        new_scores = scores_3 + expected_beam_scores.unsqueeze(1)
        new_scores[0] = self.DEAD_SCORE
        expected_beam_scores, unreduced_preds = new_scores.view(-1).topk(
            self.BEAM_SZ, 0, True, True)
        expected_bptr_3 = unreduced_preds / self.N_WORDS

        expected_preds_3 = unreduced_preds - expected_bptr_3 * self.N_WORDS
        self.assertTrue(beam.scores.allclose(expected_beam_scores))
        self.assertTrue(beam.next_ys[-1].equal(expected_preds_3))
        self.assertTrue(beam.prev_ks[-1].equal(expected_bptr_3))
        self.assertEqual(len(beam.finished), 3)

        self.assertEqual(beam.finished[2][2], 1)

        self.assertEqual(expected_bptr_3[1], 4)
        self.assertEqual(beam.finished[2][1], 4)
        self.assertEqual(beam.finished[2][0],
                         expected_beam_scores[1] / expected_len_pen)
        self.assertTrue(beam.eos_top)
        self.assertTrue(beam.done)
        return expected_beam_scores

    def test_beam_advance_against_known_reference(self):
        beam = Beam(self.BEAM_SZ, 0, 1, self.EOS_IDX, n_best=self.N_BEST,
                    exclusion_tokens=set(),
                    min_length=0,
                    global_scorer=GlobalScorerStub(),
                    block_ngram_repeat=0)

        expected_beam_scores = self.init_step(beam)
        expected_beam_scores = self.first_step(beam, expected_beam_scores, 1)
        expected_beam_scores = self.second_step(beam, expected_beam_scores, 1)
        self.third_step(beam, expected_beam_scores, 1)


class TestBeamWithLengthPenalty(TestBeamAgainstReferenceCase):



    def test_beam_advance_against_known_reference(self):
        scorer = GNMTGlobalScorer(0.7, 0., "avg", "none")
        beam = Beam(self.BEAM_SZ, 0, 1, self.EOS_IDX, n_best=self.N_BEST,
                    exclusion_tokens=set(),
                    min_length=0,
                    global_scorer=scorer,
                    block_ngram_repeat=0)
        expected_beam_scores = self.init_step(beam)
        expected_beam_scores = self.first_step(beam, expected_beam_scores, 3)
        expected_beam_scores = self.second_step(beam, expected_beam_scores, 4)
        self.third_step(beam, expected_beam_scores, 5)
