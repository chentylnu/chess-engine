import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import neural


class CacheTrainingTests(unittest.TestCase):
    def test_resume_from_weights_then_optimizer_state(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "games.pgn"
            source.write_text('[Event "test"]\n\n1. e4 e5 2. Nf3 *\n', encoding="utf-8")
            for cache in ("train.npz", "validation.npz"):
                neural.build_cache([source], root / cache, chunk_size=2)
            previous = None
            for epoch in (1, 2, 3):
                output = root / str(epoch)
                neural.train_from_cache(
                    root / "train.npz", output / "last_checkpoint.pt",
                    epochs=epoch, batch_size=2, validation_cache_path=root / "validation.npz",
                    metrics_path=output / "metrics.csv", best_model_path=output / "best_model.pt",
                    resume_dir=previous, save_training_state=epoch > 1,
                )
                self.assertEqual(len((output / "metrics.csv").read_text().splitlines()), epoch + 1)
                if epoch > 1:
                    state = neural.torch.load(output / "training_state.pt", weights_only=True)
                    self.assertEqual(state["epoch"], epoch)
                    step = next(iter(state["optimizer"]["state"].values()))["step"]
                    self.assertEqual(step.item(), 2 * (epoch - 1))
                previous = output

    def test_cache_reduces_workers_after_memory_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "games.pgn"
            source.write_text('[Event "test"]\n\n1. e4 e5 *\n', encoding="utf-8")
            cpu = neural.pgn_cache
            error = cpu.subprocess.CalledProcessError(75, "cache")
            with mock.patch.object(cpu.subprocess, "run", side_effect=[error, MemoryError()]):
                total = neural.build_cache([source], root / "cache.npz", workers=4)
            self.assertEqual(total, 2)

    def test_parallel_cache_reuses_parts_after_interrupted_merge(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = [root / "first.pgn", root / "second.pgn"]
            for path, moves in zip(files, ("1. e4 e5", "1. d4 d5")):
                path.write_text(f'[Event "test"]\n\n{moves} *\n', encoding="utf-8")
            output = root / "parallel.npz"
            with mock.patch.object(neural.pgn_cache, "_assemble_cache", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    neural.build_cache(files, output, chunk_size=3, workers=2)
            self.assertFalse(output.exists())
            with mock.patch.object(neural.pgn_cache, "_encode_block", side_effect=AssertionError):
                neural.build_cache(files, output, chunk_size=3, workers=1)
            reference = root / "serial.npz"
            neural.build_cache(files, reference, chunk_size=3, workers=1)
            with neural.np.load(reference) as expected, neural.np.load(output) as actual:
                self.assertEqual(expected.files, actual.files)
                for key in expected.files:
                    neural.np.testing.assert_array_equal(expected[key], actual[key])

    def test_cache_resumes_at_game_boundaries_and_preserves_chunk_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "games.pgn"
            source.write_text(
                '[Event "a"]\n\n1. e4 e5 2. Nf3 *\n\n'
                '[Event "b"]\n\n1. d4 d5 2. c4 *\n\n'
                '[Event "c"]\n\n1. c4 e5 2. Nc3 *\n', encoding="utf-8",
            )
            reference = root / "reference.npz"
            output = root / "resumed.npz"
            neural.build_cache([source], reference, chunk_size=4, max_positions=8, workers=1)
            cpu = neural.pgn_cache
            encode = cpu._encode_block

            def interrupt(block, limit):
                if block.offset:
                    raise KeyboardInterrupt
                return encode(block, limit)

            with mock.patch.object(cpu, "_BLOCK_GAMES", 1):
                with mock.patch.object(cpu, "_encode_block", side_effect=interrupt):
                    with self.assertRaises(KeyboardInterrupt):
                        neural.build_cache([source], output, 4, 8, workers=1)
                self.assertFalse(output.exists())
                with self.assertRaisesRegex(ValueError, "inputs changed"):
                    neural.build_cache([source], output, 4, 7, workers=1)
                with mock.patch.object(cpu, "_encode_block", wraps=encode) as worker:
                    neural.build_cache([source], output, 4, 8, workers=1)
                    self.assertEqual(worker.call_count, 2)
            self.assertFalse(output.with_suffix(".npz.parts").exists())
            with neural.np.load(reference) as expected, neural.np.load(output) as actual:
                self.assertEqual(expected.files, actual.files)
                for key in expected.files:
                    neural.np.testing.assert_array_equal(expected[key], actual[key])

    def test_device_collation_matches_numpy_for_shuffled_and_partial_batches(self) -> None:
        np, torch = neural.np, neural.torch
        rng = np.random.default_rng(42)
        counts = np.array([5, 3, 1], dtype=np.uint16)
        boards = rng.integers(0, 2, (3, neural.BOARD_FEATURES), dtype=np.uint8)
        chunk = neural._CacheChunk(
            np.packbits(boards, axis=1),
            *(rng.integers(0, high, 9, dtype=np.uint8) for high in (64, 64, 5, 7, 7)),
            counts,
            np.array([4, 1, 0], dtype=np.uint16),
            np.array([0, 5, 8, 9], dtype=np.int64),
        )
        # The shortest row is last in storage and needs four padding slots.
        batches = [np.array([2, 0]), np.array([1])]
        expected = neural._chunk_batches(chunk, iter(batches), torch.device("cpu"))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        actual = neural._device_batches(chunk, batches, device)
        for (inputs, targets, mask), (ref_inputs, ref_targets, ref_mask) in zip(
            actual, expected, strict=True
        ):
            for value, reference in zip(
                (*inputs, targets, mask), (*ref_inputs, ref_targets, ref_mask), strict=True
            ):
                torch.testing.assert_close(value.cpu(), reference, rtol=0, atol=0)

    def test_metrics_weight_uneven_batches_by_position(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pgn = root / "games.pgn"
            pgn.write_text('[Event "test"]\n\n1. e4 e5 2. Nf3 *\n', encoding="utf-8")
            cache = root / "games.npz"
            neural.build_cache([pgn], cache)
            metrics = root / "metrics.csv"
            losses = []
            cross_entropy = neural.F.cross_entropy

            def record_loss(scores, targets):
                loss = cross_entropy(scores, targets)
                losses.append((loss.detach().item(), len(targets)))
                return loss

            with mock.patch.object(neural.F, "cross_entropy", side_effect=record_loss):
                model = neural.train_from_cache(
                    cache, root / "model.pt", epochs=1, batch_size=2, metrics_path=metrics
                )
            with metrics.open(newline="") as stream:
                row = next(neural.csv.DictReader(stream))
            expected = sum(loss * size for loss, size in losses) / 3
            self.assertAlmostEqual(float(row["train_batch_loss"]), expected, places=6)
            loss, accuracy = neural.evaluate_cache(cache, model, 2)
            full_loss, full_accuracy = neural.evaluate_cache(cache, model, 3)
            self.assertAlmostEqual(loss, full_loss, places=5)
            self.assertEqual(accuracy, full_accuracy)

    def test_unbucketed_batches_follow_random_permutation(self) -> None:
        np = neural.np
        batches = list(neural._training_batches(
            np.arange(1, 20), 8, np.random.default_rng(42), bucket=False
        ))
        self.assertEqual(list(map(len, batches)), [8, 8, 3])
        np.testing.assert_array_equal(
            np.concatenate(batches), np.random.default_rng(42).permutation(19)
        )

    def test_training_batches_cover_each_position_once(self) -> None:
        np = neural.np
        for size in (0, 1, 7, 8, 19, 64):
            with self.subTest(size=size):
                counts = np.arange(1, size + 1, dtype=np.uint8)
                batches = list(neural._training_batches(counts, 8, np.random.default_rng(42)))
                self.assertEqual(len(batches), (size + 7) // 8)
                self.assertTrue(all(0 < len(batch) <= 8 for batch in batches))
                indices = [i for batch in batches for i in batch]
                self.assertEqual(sorted(indices), list(range(size)))

    def test_training_batches_reshuffle_and_reduce_padding(self) -> None:
        np = neural.np
        counts = np.tile([5, 25, 45, 65], 32)
        rng = np.random.default_rng(42)
        first = list(neural._training_batches(counts, 8, rng))
        second = list(neural._training_batches(counts, 8, rng))
        replay = list(neural._training_batches(counts, 8, np.random.default_rng(42)))
        np.testing.assert_array_equal(first, replay)
        self.assertNotEqual([counts[b[0]] for b in first], [counts[b[0]] for b in second])
        self.assertNotEqual({frozenset(b) for b in first}, {frozenset(b) for b in second})
        for batches in (first, second):
            slots = sum(len(b) * int(counts[b].max()) for b in batches)
            self.assertEqual(slots, counts.sum())

    def test_cache_builder_stops_at_max_positions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            pgn_path = Path(directory) / "games.pgn"
            cache_path = Path(directory) / "games-cache.npz"
            pgn_path.write_text(
                '[Event "test"]\n\n1. e4 e5 2. Nf3 *\n',
                encoding="utf-8",
            )

            positions = neural.build_cache(
                [pgn_path],
                cache_path,
                max_positions=2,
            )

            self.assertEqual(positions, 2)
            with neural.np.load(cache_path, allow_pickle=False) as cache:
                self.assertEqual(int(cache["metadata"][2]), 2)

    def test_move_batch_collation_preserves_order_and_padding(self) -> None:
        counts = neural.np.array([2, 1, 3], dtype=neural.np.uint16)
        offsets = neural.np.array([0, 2, 3, 6], dtype=neural.np.int64)
        froms = neural.np.array([1, 2, 3, 4, 5, 6], dtype=neural.np.uint8)
        tos = neural.np.array([11, 12, 13, 14, 15, 16], dtype=neural.np.uint8)
        promos = neural.np.array([0, 1, 2, 3, 4, 0], dtype=neural.np.uint8)
        moving_pieces = neural.np.array([1, 2, 3, 4, 5, 6], dtype=neural.np.uint8)
        captured_pieces = neural.np.array([0, 1, 0, 2, 3, 0], dtype=neural.np.uint8)

        (
            batch_counts,
            batch_froms,
            batch_tos,
            batch_promos,
            batch_moving_pieces,
            batch_captured_pieces,
        ) = (
            neural._collate_move_batch(
                neural.np.array([2, 0]),
                counts,
                offsets,
                froms,
                tos,
                promos,
                moving_pieces,
                captured_pieces,
            )
        )

        neural.np.testing.assert_array_equal(batch_counts, [3, 2])
        neural.np.testing.assert_array_equal(batch_froms, [[4, 5, 6], [1, 2, 0]])
        neural.np.testing.assert_array_equal(batch_tos, [[14, 15, 16], [11, 12, 0]])
        neural.np.testing.assert_array_equal(batch_promos, [[3, 4, 0], [0, 1, 0]])
        neural.np.testing.assert_array_equal(batch_moving_pieces, [[4, 5, 6], [1, 2, 0]])
        neural.np.testing.assert_array_equal(batch_captured_pieces, [[2, 3, 0], [0, 1, 0]])

    def test_board_numpy_encoding_matches_tensor_encoding(self) -> None:
        board = neural.chess.Board()
        tensor_features = neural.encode_board(board).numpy().astype(neural.np.uint8)
        numpy_features = neural.encode_board_np(board)
        neural.np.testing.assert_array_equal(tensor_features, numpy_features)

    def test_board_encoding_is_canonical_for_side_to_move(self) -> None:
        board = neural.chess.Board()
        board.push_san("e4")
        canonical_board = board.mirror()

        self.assertEqual(canonical_board.turn, neural.chess.WHITE)
        neural.np.testing.assert_array_equal(
            neural.encode_board_np(board)[: neural.PIECE_FEATURE_OFFSET],
            neural.encode_board_np(canonical_board)[: neural.PIECE_FEATURE_OFFSET],
        )
        neural.np.testing.assert_array_equal(
            neural.encode_board_np(board)[neural.EN_PASSANT_FEATURE_OFFSET :],
            neural.encode_board_np(canonical_board)[neural.EN_PASSANT_FEATURE_OFFSET :],
        )
        neural.np.testing.assert_array_equal(
            neural.encode_board_np(board)[
                neural.PIECE_FEATURE_OFFSET : neural.EN_PASSANT_FEATURE_OFFSET
            ],
            [1, 1, 1, 1],
        )

    def test_black_castling_preserves_files(self) -> None:
        board = neural.chess.Board(
            "r3k2r/8/8/8/8/8/8/R3K2R b Qk - 0 1"
        )
        features = neural.encode_board_np(board)

        neural.np.testing.assert_array_equal(
            features[
                neural.PIECE_FEATURE_OFFSET : neural.EN_PASSANT_FEATURE_OFFSET
            ],
            [1, 0, 0, 1],
        )
        self.assertEqual(
            neural._encode_move(board, board.parse_san("O-O"))[:2],
            (neural.chess.E1, neural.chess.G1),
        )

    def test_move_features_encode_captures_including_en_passant(self) -> None:
        board = neural.chess.Board()
        board.push_san("e4")
        board.push_san("d5")
        capture = neural.chess.Move.from_uci("e4d5")
        self.assertEqual(
            neural._encode_move(board, capture)[3:],
            (neural.chess.PAWN, neural.chess.PAWN),
        )

        black_board = neural.chess.Board()
        black_board.push_san("e4")
        black_move = neural.chess.Move.from_uci("e7e5")
        self.assertEqual(
            neural._encode_move(black_board, black_move),
            (
                neural.chess.E2,
                neural.chess.E4,
                0,
                neural.chess.PAWN,
                0,
            ),
        )

        ep_board = neural.chess.Board()
        for san in ("e4", "a6", "e5", "d5"):
            ep_board.push_san(san)
        en_passant = neural.chess.Move.from_uci("e5d6")
        self.assertTrue(ep_board.is_en_passant(en_passant))
        self.assertEqual(
            neural._encode_move(ep_board, en_passant)[3:],
            (neural.chess.PAWN, neural.chess.PAWN),
        )

    def test_chunked_cache_trains_and_predicts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            pgn_path = Path(directory) / "games.pgn"
            cache_path = Path(directory) / "games-cache.npz"
            model_path = Path(directory) / "model.pt"
            pgn_path.write_text(
                '[Event "test"]\n\n1. e4 e5 2. Nf3 *\n',
                encoding="utf-8",
            )

            positions = neural.build_cache([pgn_path], cache_path, chunk_size=2)
            self.assertEqual(positions, 3)

            neural.train_from_cache(
                cache_path,
                model_path,
                epochs=1,
                batch_size=2,
            )

            loaded_model = neural.load_model(model_path)
            self.assertIsInstance(loaded_model.board_encoder[0], neural.nn.Conv2d)
            board = neural.chess.Board()
            self.assertIn(neural.predict_move(board, loaded_model), board.legal_moves)

            continued_model_path = Path(directory) / "continued-model.pt"
            neural.train_from_cache(
                cache_path,
                continued_model_path,
                epochs=1,
                batch_size=2,
                init_model_path=model_path,
                dropout=0.1,
            )
            self.assertTrue(neural.load_model(continued_model_path))

    def test_training_reports_per_epoch_validation_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            train_pgn = Path(directory) / "train.pgn"
            validation_pgn = Path(directory) / "validation.pgn"
            train_cache = Path(directory) / "train-cache.npz"
            validation_cache = Path(directory) / "validation-cache.npz"
            model_path = Path(directory) / "model.pt"
            train_pgn.write_text(
                '[Event "train"]\n\n1. e4 e5 2. Nf3 *\n',
                encoding="utf-8",
            )
            validation_pgn.write_text(
                '[Event "validation"]\n\n1. d4 d5 2. c4 *\n',
                encoding="utf-8",
            )
            neural.build_cache([train_pgn], train_cache)
            neural.build_cache([validation_pgn], validation_cache)

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                neural.train_from_cache(
                    train_cache,
                    model_path,
                    epochs=2,
                    batch_size=2,
                    validation_cache_path=validation_cache,
                )

            self.assertEqual(output.getvalue().count("validation_top1="), 2)

    def test_early_stopping_keeps_best_checkpoint_and_records_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            train_pgn = Path(directory) / "train.pgn"
            validation_pgn = Path(directory) / "validation.pgn"
            train_cache = Path(directory) / "train-cache.npz"
            validation_cache = Path(directory) / "validation-cache.npz"
            model_path = Path(directory) / "latest.pt"
            best_model_path = Path(directory) / "best.pt"
            metrics_path = Path(directory) / "metrics.csv"
            train_pgn.write_text(
                '[Event "train"]\n\n1. e4 e5 2. Nf3 *\n',
                encoding="utf-8",
            )
            validation_pgn.write_text(
                '[Event "validation"]\n\n1. d4 d5 2. c4 *\n',
                encoding="utf-8",
            )
            neural.build_cache([train_pgn], train_cache)
            neural.build_cache([validation_pgn], validation_cache)
            output = io.StringIO()
            with (
                mock.patch.object(
                    neural,
                    "evaluate_cache",
                    side_effect=[
                        (2.0, 0.20),
                        (1.8, 0.25),
                        (1.9, 0.24),
                        (2.0, 0.23),
                    ],
                ),
                contextlib.redirect_stdout(output),
            ):
                neural.train_from_cache(
                    train_cache,
                    model_path,
                    epochs=5,
                    batch_size=2,
                    validation_cache_path=validation_cache,
                    early_stopping_patience=2,
                    best_model_path=best_model_path,
                    metrics_path=metrics_path,
                )

            self.assertTrue(model_path.is_file())
            self.assertTrue(best_model_path.is_file())
            self.assertEqual(len(metrics_path.read_text(encoding="utf-8").splitlines()), 5)
            self.assertIn("Early stopping after epoch 4", output.getvalue())
            self.assertIn("Best validation top-1: 25.00% at epoch 2", output.getvalue())

    def test_cached_training_saves_on_interrupt(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            pgn_path = Path(directory) / "games.pgn"
            cache_path = Path(directory) / "games-cache.npz"
            model_path = Path(directory) / "model.pt"
            pgn_path.write_text(
                '[Event "test"]\n\n1. e4 e5 2. Nf3 *\n',
                encoding="utf-8",
            )
            neural.build_cache([pgn_path], cache_path, chunk_size=3)
            original_forward = neural.MoveRanker.forward
            calls = 0

            def interrupt_after_one_batch(model, *args):
                nonlocal calls
                if calls == 1:
                    raise KeyboardInterrupt
                calls += 1
                return original_forward(model, *args)

            with mock.patch.object(
                neural.MoveRanker,
                "forward",
                new=interrupt_after_one_batch,
            ):
                neural.train_from_cache(
                    cache_path,
                    model_path,
                    epochs=1,
                    batch_size=1,
                )

            self.assertTrue(model_path.is_file())
            loaded_model = neural.load_model(model_path)
            self.assertFalse(loaded_model.training)

    def test_load_model_reports_incompatible_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "legacy-model.pt"
            rotated = neural.MoveRanker().state_dict()
            del rotated["encoding_version"]
            neural.torch.save(rotated, model_path)
            with self.assertRaisesRegex(ValueError, "board encoding"):
                neural.load_model(model_path)

            neural.torch.save(
                {"layers.0.weight": neural.torch.zeros((1, 1))},
                model_path,
            )

            with self.assertRaisesRegex(ValueError, "incompatible with the current"):
                neural.load_model(model_path)


if __name__ == "__main__":
    unittest.main()
