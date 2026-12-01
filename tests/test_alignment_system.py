"""端到端行为测试：交换解释、CTC 似然/伴随、字幕与训练凭据。"""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from alignment.automaton import EntryNfa, build_union
from alignment.exchange import (
    Entry,
    FrameView,
    MissingFramesError,
    SymbolTable,
    load_bundle,
)
from alignment.likelihood import (
    ChunkedCtc,
    Workspace,
    WorkspaceLimit,
    stable_log_softmax,
)
from alignment.subtitles import SubtitleService
from alignment.training import TrainingService

BUNDLE = Path(__file__).resolve().parents[1] / "inputs" / "exchange.json"
SYMBOLS = SymbolTable(("_", "到", "海", "站"), "_")


class ExchangeTests(unittest.TestCase):
    def test_frame_identity_and_full_symbol_rows(self):
        symbols, store, _book, _bundle = load_bundle(BUNDLE, "s1")
        self.assertEqual(store.total_frames, 7)
        self.assertEqual(store.frames_used(), tuple(range(7)))
        view = store.read_range(0, 7)
        self.assertEqual(view.frame_ids, tuple(range(7)))
        self.assertEqual(view.logits.shape, (7, len(symbols.symbols)))

    def test_missing_shard_version_is_lazy_and_explains_gap(self):
        _symbols, store, _book, _bundle = load_bundle(BUNDLE, "s0")
        self.assertEqual(store.missing_frames(), (2, 3))
        with self.assertRaises(MissingFramesError) as ctx:
            store.read_all()
        self.assertEqual(ctx.exception.missing, (2, 3))

    def test_resplit_keeps_frame_identities_and_values(self):
        _s1, base, _b1, _x = load_bundle(BUNDLE, "s1")
        _sr, resplit, _b2, _y = load_bundle(BUNDLE, "s1-resplit")
        self.assertEqual(base.frames_used(), resplit.frames_used())
        self.assertNotEqual(base.visible_shards, resplit.visible_shards)
        np.testing.assert_allclose(
            base.read_all().logits, resplit.read_all().logits
        )

    def test_blank_only_transcription(self):
        silent = Entry("silent", (), ())
        union = build_union([silent], SYMBOLS, 7)
        # 只有一个空白状态，任何非空白发射都不被许可。
        self.assertEqual(union.max_super_states(), 1)
        layer = union.layers[3]
        edges = next(iter(layer.values()))
        self.assertEqual({edge.symbol_id for edge in edges}, {SYMBOLS.blank_id})


class NfaTests(unittest.TestCase):
    def test_repeated_symbol_requires_blank_between(self):
        entry = Entry(
            "twice", ("到", "到"), ((0, 4), (4, 7))
        )
        nfa = EntryNfa(entry, SYMBOLS)
        # 字位态 1 不能直接跳到字位态 3（同符号），必须经过空白态 2。
        targets_from_label_one = {
            edge.target for edge in nfa.outgoing(0) if edge.target in (1, 2, 3)
        }
        self.assertNotIn(3, targets_from_label_one)
        self.assertIn(2, targets_from_label_one)

    def test_different_symbols_may_skip_blank(self):
        entry = Entry("mix", ("到", "海"), ((0, 7), (0, 7)))
        nfa = EntryNfa(entry, SYMBOLS)
        # 字位态 1 可跳过空白态 2 直达字位态 3（符号不同，且窗口允许）。
        targets = {edge.target for edge in nfa.outgoing(0)}
        self.assertIn(3, targets)

    def test_duplicate_annotations_share_identity(self):
        a = Entry("a", ("到", "海", "站"), ((0, 3), (2, 6), (4, 7)))
        b = Entry("b", ("到", "海", "站"), ((0, 3), (2, 6), (4, 7)))
        self.assertEqual(
            build_union([a, b], SYMBOLS, 7).fingerprint(),
            build_union([a], SYMBOLS, 7).fingerprint(),
        )

    def test_window_change_changes_fingerprint(self):
        a = Entry("a", ("到", "海", "站"), ((0, 3), (2, 6), (4, 7)))
        tight = Entry("a", ("到", "海", "站"), ((0, 2), (2, 6), (4, 7)))
        self.assertNotEqual(
            build_union([a], SYMBOLS, 7).fingerprint(),
            build_union([tight], SYMBOLS, 7).fingerprint(),
        )

    def test_coverage_direction(self):
        strict = Entry("s", ("到", "海", "站"), ((0, 2), (2, 4), (4, 7)))
        loose = Entry("l", ("到", "海", "站"), (None, None, None))
        loose_union = build_union([loose], SYMBOLS, 7)
        strict_union = build_union([strict], SYMBOLS, 7)
        self.assertTrue(loose_union.covers_entry_nfa(EntryNfa(strict, SYMBOLS)))
        self.assertFalse(strict_union.covers_entry_nfa(EntryNfa(loose, SYMBOLS)))


class LikelihoodTests(unittest.TestCase):
    def setUp(self):
        self.symbols, self.store, self.book, self.bundle = load_bundle(BUNDLE, "s1")

    def _union(self, version="v0"):
        return build_union(
            self.book.version(version), self.symbols, self.store.total_frames
        )

    def test_log_softmax_normalizes_full_symbol_table(self):
        view = self.store.read_all()
        log_probs = stable_log_softmax(view.logits)
        np.testing.assert_allclose(
            np.exp(log_probs).sum(axis=1), np.ones(7), atol=1e-12
        )

    def test_adjoints_match_finite_difference(self):
        union = self._union()
        base = self.store.read_all().logits.copy()

        def run(logits, width=3):
            original = self.store.read_range

            def fake_read(start, end):
                view = original(start, end)
                return FrameView(
                    start=view.start,
                    frame_ids=view.frame_ids,
                    logits=logits[start:end],
                )

            self.store.read_range = fake_read
            try:
                result = ChunkedCtc(
                    union, self.store, self.symbols, Workspace(10_000), width
                ).run_forward_backward()
            finally:
                self.store.read_range = original
            return result

        analytic = run(base)
        eps = 1e-6
        worst = 0.0
        rng = np.random.default_rng(0)
        for t, v in rng.integers(0, [7, 4], size=(12, 2)):
            up = base.copy()
            up[t, v] += eps
            down = base.copy()
            down[t, v] -= eps
            fd = (run(up).log_mass - run(down).log_mass) / (2 * eps)
            worst = max(worst, abs(fd - analytic.log_adjoints[t, v]))
        self.assertLess(worst, 1e-7)

    def test_adjoint_rows_conserve_softmax_jacobian(self):
        result = ChunkedCtc(
            self._union(), self.store, self.symbols, Workspace(10_000), 2
        ).run_forward_backward()
        np.testing.assert_allclose(
            result.log_adjoints.sum(axis=1), np.zeros(7), atol=1e-10
        )

    def test_chunking_rereads_and_respects_budget(self):
        engine = ChunkedCtc(
            self._union(),
            self.store,
            self.symbols,
            Workspace(self.bundle["limits"]["workspace_cells"]),
            chunk_width=1,
        )
        result = engine.run_forward_backward()
        # 前向与后向各回读 7 个单帧块。
        self.assertEqual(result.read_count, 14)
        self.assertLessEqual(
            result.peak_cells, self.bundle["limits"]["workspace_cells"]
        )

    def test_workspace_limit_rejects_impossible_budget(self):
        with self.assertRaises(WorkspaceLimit):
            ChunkedCtc(self._union(), self.store, self.symbols, Workspace(1))


class SubtitleTests(unittest.TestCase):
    def setUp(self):
        self.symbols, self.store, self.book, self.bundle = load_bundle(BUNDLE, "s1")
        self.service = SubtitleService(
            self.symbols, self.store, self.book, self.bundle
        )

    def test_longest_prefix_meets_mass_threshold(self):
        result = self.service.query("v0")
        self.assertTrue(result.meets_threshold)
        self.assertEqual(result.prefix_symbols, ("到",))
        self.assertGreaterEqual(result.prefix_mass, 0.72)

    def test_trustworthy_text_may_withhold_time_commitment(self):
        result = self.service.query("v0")
        (position,) = result.positions
        self.assertEqual(position.symbol, "到")
        # 达 time_mass 的最短区间宽 120ms，超过 100ms 上限，故不承诺。
        self.assertFalse(position.committed)
        self.assertEqual(position.interval_frames, (0, 3))
        self.assertEqual(position.interval_ms, (0, 120))

    def test_published_ledger_keeps_historical_scope(self):
        self.service.publish("pub", "v0")
        record = self.service.lookup_published("pub")
        self.assertEqual(record["annotation_version"], "v0")
        self.assertEqual(record["frames_used"], list(range(7)))
        self.assertTrue(
            any(item["id"] == "twice" for item in record["annotation_definitions"])
        )
        current = self.service.query("v3")
        self.assertEqual(current.annotation_version, "v3")

    def test_missing_frames_explains_no_commitment(self):
        _symbols, sparse, book, bundle = load_bundle(BUNDLE, "s0")
        service = SubtitleService(_symbols, sparse, book, bundle)
        result = service.query("v0")
        self.assertEqual(result.missing_frames, (2, 3))
        self.assertFalse(result.meets_threshold)
        self.assertIn("缺帧", result.reason)


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.symbols, self.store, self.book, self.bundle = load_bundle(BUNDLE, "s1")
        self.service = TrainingService(
            self.symbols,
            self.store,
            self.book,
            self.bundle["limits"]["workspace_cells"],
            self.bundle["limits"]["log_tolerance"],
        )

    def test_claim_returns_loss_gradient_and_identity(self):
        claim = self.service.claim("one-line", ["到"], "v0", chunk_width=2)
        self.assertEqual(claim.status, "ok")
        self.assertEqual(claim.adjoints.shape, (7, 4))
        self.assertGreater(claim.log_loss, 0.0)
        self.assertTrue(claim.fingerprint)
        # 四条转写都以「到」开头，都是该前缀的支持标注。
        self.assertEqual(
            claim.supporting_entry_ids,
            ("twice", "twice-alt", "sea", "sea-editor"),
        )

    def test_window_edit_invalidates_even_when_text_still_passes(self):
        self.service.claim("twice-only", ["到", "到", "站"], "v0")
        self.assertEqual(
            self.service.revalidate("twice-only", "v0")["status"], "equivalent"
        )
        self.assertEqual(
            self.service.revalidate("twice-only", "v1")["status"], "invalid"
        )

    def test_resplit_keeps_credential_identity(self):
        first = self.service.claim("c", ["到"], "v0")
        _symbols, resplit, book, bundle = load_bundle(BUNDLE, "s1-resplit")
        other = TrainingService(
            _symbols, resplit, book, bundle["limits"]["workspace_cells"]
        )
        second = other.claim("c", ["到"], "v0")
        self.assertEqual(first.fingerprint, second.fingerprint)
        self.assertNotEqual(first.shard_version, second.shard_version)

    def test_missing_frames_is_undecidable(self):
        _symbols, sparse, book, bundle = load_bundle(BUNDLE, "s0")
        service = TrainingService(
            _symbols, sparse, book, bundle["limits"]["workspace_cells"]
        )
        claim = service.claim("x", ["到"], "v0")
        self.assertEqual(claim.status, "undecidable")
        self.assertEqual(claim.missing_frames, (2, 3))
        self.assertIn("缺帧", claim.reason)

    def test_dependencies_are_queryable(self):
        self.service.claim("one-line", ["到"], "v0")
        deps = self.service.dependencies("one-line")
        self.assertEqual(deps["frames_used"], list(range(7)))
        self.assertEqual(deps["annotation_version"], "v0")
        self.assertTrue(deps["annotation_definitions"])


if __name__ == "__main__":
    unittest.main()
