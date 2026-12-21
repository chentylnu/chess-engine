# Chess Engine

This project trains a convolutional neural network (CNN) to rank legal chess moves using games from the Lichess Elite dataset.
Originally, this project began as my introduction to neural networks. There were many ideas to choose from, but I wanted to draw upon my background as a chess teacher, so I decided on a chess-playing neural network. I wanted to investigate how effectively a neural network could play through chess, a game notoriously theory-based, without relying on search algorithms or evaluation functions to perform the theory.

I started with a feed-forward neural network, and later moved on to a convolutional neural network because CNNs work better with spatial structures (and in this scenario, the chessboard is a spatial structure). Throughout development, I also explored feature representations, regularization techniques and computational optimizations. Particular attention was given to improving training efficiency while working within consumer hardware limitations, as I was training the model on my laptop.

The final implementation uses a convolutional neural network trained on approximately 313.8 million positions extracted from 3.82 million chess games. The network evaluates legal moves through a single forward pass, selecting moves based on learned positional patterns. The final model achieved a top-1 validation accuracy of 41.47%, improving upon the earlier feed-forward network's 34.84% accuracy without relying on explicit search algorithms.

The project also investigates the limitations of imitation learning, particularly the relationship between move prediction accuracy and practical chess-playing ability.

## Results

| Model | Training positions | Best top-1 validation accuracy |
|---|---:|---:|
| [MLP V2](data/experiments/pilot_1m_mlp_v2/metrics.csv) | 1M | 34.84% |
| [CNN V2](data/experiments/pilot_1m_cnn_v2/metrics.csv) | 1M | 37.03% |
| [CNN V3](data/experiments/5m_cnn_v3/run_gz2c2h9q/metrics.csv) | 5M | 40.24% |
| **[CNN V3](data/experiments/full_cnn_v3/run_kwwzf1n2/metrics.csv)** | **313.8M** | **41.47%** |

Top-1 accuracy measures how often the model's highest-ranked move matched the move played in the 43,878 validation positions from December 2014.

## Progress report

<details>
<summary>Read the full progress report (35 sections)</summary>

### 01. Terminal chessboard

Created standard bot play with a visual board in the terminal

### 02. One-ply evaluation

Built evaluation system for bot to use(bot only looks one branch ahead for now)

### 03. Project goal

THE GOAL: SEARCHLESS NEURAL NETWORK THAT PLAYS CHESS KIND OF WELL

### 04. First neural network

Built standard neural network

Based on training data, observes games and identifies strong moves by determining which moves are played by strong players the most often in certain positions.

### 05. Board and move encoding

The model stores board input in 837 numbers, represented by piece type planes, castling flags, turns, and en-passant squares 

The model stores move input in 133 numbers by giving one-hot from square, one-hot to square, one-hot promotion piece

### 06. Move scoring and learning

The model scores moves by combining board and move input and inserting into MLP to generate 1 number score per candidate move

Cross entropy converts this score to probability and loss

Over time, this should assign weights to patterns regarding openings, tactics, etc 

### 07. Initial training speed

First version took 5 hours to get through 7/79 of the PGNs, far too slow(at this speed, it would take ~83 hours for the first epoch, and ~52 days for 15)

### 08. Building a training cache

Added a cache builder(so that lookup and matrix math don’t have to perform PGN parsing plus per-move tensor building every time)

Added a model that encodes the board once per position, which replaces one-hot move vectors with embeddings

A training loop for the cache

### 09. First cache results

This change improved throughput from 1,000 positions/sec to 1,300 positions/sec

This small improvement was less(?) than expected, and that’s because the old streaming path was running with the new model, so parsing still happens inside every epoch.

In other words, this doesn’t really help me with my problem, as there are hundreds of millions of positions to calculate from, which only thins the processing time from 24+ hours to around 21

### 10. Saving training progress

Also added save function outside of the epoch loop in case I need to shut down the learning process to fix the pipeline.

### 11. Removing PGN parsing from training

The fix I implemented removes python-chess from the training loop. PGN files are now parsed once into a cache, and every epoch trains from that cache. The fix also integrated the available GPU into the process, moving all training math responsibilities(forward pass, loss, backward pass, optimizer step) onto the GPU. The cache is written in 20,000-position chunks and read back one chunk at a time, so corpus size is limited by disk rather than RAM. The one-time cache build remains relatively slow, because it is still single-core Python (PGN parsing, legal-move generation, and board encoding), running at roughly 1,000-3,000 positions/sec. This cost is paid once per PGN set rather than once per epoch. Training itself now runs at 73,700 positions/sec on CPU/GPU, compared with ~1,300 positions/sec before the change. The training loop now supports CUDA: the model and each batch are moved to the GPU when one is available, and it falls back to CPU otherwise. Batch assembly still happens on the CPU, so GPU utilization is limited, and moving batch construction onto the device is a planned next step. 

### 12. Four-PGN benchmark

I benchmarked a four-PGN pilot (83,584 positions), five epochs, batch size 1,024:

| Metric | Result |
| --- | --- |
| Cache build | 9.21 sec; 9,079 positions/sec |
| Training | ~73,700 positions/sec averaged across epochs |
| Epoch times | 1.58, 0.90, 0.99, 1.07, 1.13 sec |
| Trainer CPU use | ~6.8% of all logical CPUs during caching; ~5.3% during training |
| Process RAM peak | ~530 MiB caching; ~1,142 MiB training |
| PyTorch VRAM peak | 164 MiB allocated; 418 MiB reserved |
| Sampled GPU use | 24% average, 53% peak during training |

### 13. CUDA batch preparation

Progress: Optimized the CUDA training pipeline in neural.py by vectorizing legal-move batch preparation without changing training behavior. This removes a major bottleneck and collation time fell from 0.311s to 0.082s (3.8× faster).

### 14. Validation and overfitting

Held-out top-1 accuracy on December 2014 (43,878 positions) rose from 19.33% to 20.02% to 20.31% as training data grew from 64k to 92k positions. The trend is consistent with data scaling, but the differences are small, from single runs, and confounded with optimizer step count. Seed-repeated and step-matched runs are planned. 

With 91,963 training positions (Jul–Nov 2014) and 43,878 held-out positions (Dec 2014), validation loss reached its minimum at epoch 2 (2.8457) and top-1 accuracy peaked at epoch 4 (21.03%), after which both degraded while training loss continued to fall, reaching 18.89% top-1 by epoch 50. This indicates the model is data-limited at this scale. Next steps are best-checkpoint selection with early stopping, regularization, and scaling the training set to the millions of positions. 

![Training and validation curves for the July–November 2014 pilot](data/experiments/validation_curve_jul-nov_2014.svg)

[View all 50 epochs (CSV)](data/experiments/validation_curve_jul-nov_2014.csv)

### 15. Regularization

Regularization (1M-position cache). To reduce overfitting, I compared weight decay and dropout against the unregularized baseline (default AdamW weight decay 0.01, no dropout; 30.43% top-1 at epoch 14). All runs used the same 1M training cache and the same December 2014 validation set (43,878 positions). Weight decay 0.05 gave the best result, about 0.6 points above baseline. Dropout did not help: 0.1 was slightly below baseline, and 0.2 was clearly worse, which suggests the model is capacity-limited rather than overfit at this scale. The weight-decay checkpoint was saved as best_model.pt, then reloaded and reproduced its validation score, confirming the saved weights are intact. It was used as the starting point for the 5M-position run.

![Validation results for the 1M-position weight decay and dropout experiments](data/experiments/regularization_comparison.svg)

[Compare regularization settings (CSV)](data/experiments/regularization_comparison_summary.csv)

### 16. Comparing the MLP and CNN

Architectural exploration: transitioning from a feed-forward network to a CNN. After establishing the training pipeline, benchmarking performance, and evaluating regularization, I began investigating whether the feed-forward architecture is the best fit for chess position representations. The current model processes the chessboard as a flattened 837-feature vector, requiring the network to learn spatial relationships between squares through fully connected layers. However, chess positions contain inherent spatial structure, including piece configurations, pawn formations, and attacking relationships. I plan to explore a convolutional neural network (CNN) to preserve the board's 8×8 spatial structure and use shared convolutional filters to learn reusable positional patterns. The existing PGN preprocessing pipeline, training cache, CUDA support, and move-scoring objective can largely be retained, with modifications to the model's board encoder. The next step is to compare the CNN against the existing feed-forward baseline using identical training and validation datasets, evaluating top-k accuracy, validation loss, generalization, and training performance.

At 1M training positions with identical settings (weight decay 0.05, seed 42), the revised encoding alone raised the MLP's validation top-1 from 31.01% to 34.84% (loss 2.244). Replacing the MLP board encoder with a CNN raised it further to 37.03% (loss 2.123), at about 1.7x the training time per epoch. Single runs; seed repeats are planned. 

[1M MLP metrics](data/experiments/pilot_1m_mlp_v2/metrics.csv) · [1M CNN metrics](data/experiments/pilot_1m_cnn_v2/metrics.csv) · [1M CNN validation curve](data/experiments/pilot_1m_cnn_v2/validation_curve.svg)

### 17. Randomized move-count bucketing

Note: the cache system is very useful for testing different approaches, like randomized move count bucketing as I can use the same cache for tests over and over.

A controlled experiment was conducted using one million training positions to evaluate the effectiveness of randomized move-count bucketing. Both models used identical architectures, input encodings, datasets and hyperparameters. Move-count bucketing increased training throughput by 19.94%, reduced training time per epoch by 16.63% and improved peak validation accuracy from 37.60% to 37.94%. The optimized model also reached its best checkpoint three epochs earlier, reducing training time to peak accuracy by 31.66%.These results demonstrate that reducing unnecessary padding can substantially improve computational efficiency while preserving predictive performance. Move-count bucketing was therefore retained as the default training strategy.

[Random batch results](data/experiments/bucketing_1m_v3/run_jo14dyc6/random/metrics.csv) · [Bucketed batch results](data/experiments/bucketing_1m_v3/run_jo14dyc6/bucketed/metrics.csv)

### 18. Asynchronous metric accumulation

Implemented asynchronous metric accumulation to reduce unnecessary synchronization between the CPU and GPU during neural network training. Previously, retrieving the loss after every batch forced the CPU to wait for GPU computation to complete, limiting opportunities for concurrent execution.The updated implementation accumulates training loss and validation metrics directly on the GPU, transferring results to the CPU only when required for progress reporting and epoch evaluation. Non-blocking data transfers were also introduced to further reduce CPU waiting time.For a training dataset of one million positions, this modification reduces training loss readbacks from 1,000 to six per epoch, representing a 99.4% reduction. The optimization preserves the existing learning algorithm and model architecture while improving opportunities for computational parallelism.

### 19. GPU-resident chunk collation

Implemented GPU-resident chunk collation to reduce CPU preprocessing overhead and repeated data transfers between system memory and GPU memory. Previously, each training batch required the CPU to decompress board representations, gather legal move features, construct padded tensors and transfer the resulting data to the GPU.The optimized implementation transfers compressed chunks of 20,000 positions directly into GPU memory, where board decompression, feature gathering and move padding are performed using parallel tensor operations. Randomized move-count bucketing is preserved, and chunk-based processing maintains scalability for datasets exceeding available GPU memory.Preliminary benchmarking demonstrated an 18.3% increase in training throughput and a 37.0% reduction in validation time. Tensor comparison tests confirmed equivalent input representations, and validation metrics remained identical during benchmarking. These improvements were achieved without modifying the neural network architecture, input encoding or learning algorithm.

### 20. Parallel and resumable caching

For now, cache creation is the main bottleneck

Implemented multiprocessing and resumable cache generation to improve the scalability and reliability of dataset preprocessing. Previously, PGN files were processed sequentially, limiting CPU utilization and requiring the entire caching process to restart following an interruption.The optimized implementation divides PGN datasets into groups of 512 games and distributes them across independent CPU worker processes. Each worker generates a compressed intermediate checkpoint, which is subsequently assembled into the final cache while preserving the original position ordering.A checkpoint recovery mechanism was introduced to retain completed preprocessing work during interruptions, allowing subsequent executions to resume automatically. Benchmarking on 137,814 positions demonstrated an increase in preprocessing throughput from 5,464 to 14,933 positions per second, representing a 2.73-fold speedup and a 63.4% reduction in generation time. This is very good.

The original implementation processed approximately 19.1 million positions over five hours, achieving a throughput of 1,061 positions per second. Following the introduction of persistent dataset caching, multiprocessing, randomized move-count bucketing, asynchronous metric accumulation and GPU-resident collation, training throughput increased to approximately 98,000 positions per second.This represents an approximately 92-fold improvement in training throughput relative to the original end-to-end pipeline, despite transitioning from an MLP to a more computationally intensive CNN architecture.

[PGN encoding and cache assembly](pgn_cache.py)

### 21. Training on the full dataset

Now, I’m training the model on the full dataset, approximately 316 million positions across 78 PGN files, representing a 63.2-fold increase in training data compared with the previous 5-million-position experiment. With the optimized training pipeline achieving approximately 98,000 positions per second, each epoch is projected to take around 54 minutes, compared with an estimated 82.75 hours using the original implementation. This represents an approximately 92-fold improvement in throughput, excluding the one-time preprocessing cost(this could be fixed, but it is moreso a save of effort to not address this). 

[Full training script](train_cnn.py) · [Timestamped experiment log](data/experiments/full_cnn_v3/timeline.csv)

### 22. First game against V3

Human play against 5Million position model V3:

```pgn
1. e4 e6 2. Nf3 d5 3. exd5 exd5 4. d4 c5 5. Nc3 Nf6 6. Bb5+ Nc6 7. O-O Bd6 8. Be3 O-O 9. dxc5 Bc7 10. Bg5 d4 11. Bxf6 Qxf6 12. Ne2 Bg4 13. Nexd4 Nxd4 14. Qxd4 Bxf3 15. Qxf6 gxf6 16. gxf3 Bf4 17. Rad1 a6 18. Ba4 Rac8 19. b4 Rfd8 20. c3 Bg5 21. Rfe1 Rxd1 22. Rxd1 Kg7 23. Rd7 b5 24. Bb3 a5 25. Rxf7+ Kg6 26. Rb7 a4 27. Be6 Re8 28. Bg4 Re1+ 29. Kg2 h5 30. Bh3 Rc1 31. Rxb5 Rxc3 32. Ra5 a3 33. Be6 Rc1 34. Rxa3 h4 35. Ra6 h3+ 36. Kg3 Rg1+ 37. Kxh3 Rh1 38. b5 Rxh2+ 39. Kxh2 Bf4+ 40. Kg2 Kg5 41. b6 f5 42. b7 Bb8 43. Ra8 f4 44. Rxb8 Kf6 45. Re8 Ke5 46. b8=Q+ Kf6 47. Qc7 Kg5 48. Qg7+ Kh4 49. Rh8# 1-0
```

[Download the 5M V3 game (PGN)](data/human%20testing/human_vs_cnn_5m_v3_001.pgn) · [5M V3 training metrics](data/experiments/5m_cnn_v3/run_gz2c2h9q/metrics.csv)

### 23. Gameplay evaluation

To evaluate the practical playing ability of the neural network, an interactive chess game was conducted against the 5-million-position V3 model, which achieved a peak validation accuracy of 40.2366%. The model played as Black, using temperature-based sampling of 0.7 for the first ten half-moves, followed by deterministic move selection.

### 24. Opening play

The model demonstrated surprisingly coherent opening play, entering the Exchange Variation of the French Defence and displaying recognisable chess principles, including central control, piece development and king safety. These behaviours emerged entirely through supervised learning, without explicitly programmed opening knowledge, search algorithms or handcrafted evaluation functions.

### 25. Material preservation

However, the model demonstrated progressively weaker material preservation throughout the middlegame and endgame. By move 16, it was two pawns behind, with this disadvantage increasing to five pawns by move 37.

### 26. The rook sacrifice

A particularly significant error occurred on move 38, when the model played 38...Rxh2+, sacrificing its rook for a pawn without sufficient compensation. Analysis of the network's output revealed that this move received a predicted probability of 39.3%, compared with 9.5% for its second-highest-ranked alternative.

### 27. Game result

The game concluded with checkmate on move 49, resulting in a loss for the neural network.

### 28. Overnight training results

While that full corpus run through V3 seemed promising, checking back on it after it ran overnight revealed that the best epoch quickly showed itself at epoch 2, while epoch 6 was just finishing up. So we have to consider speed(cache + 6 epochs took nearly 7 hours), and accuracy(leveled out at 41% relatively quickly, which is still a gain, however marginal).

[Full V3 results by epoch](data/experiments/full_cnn_v3/run_kwwzf1n2/metrics.csv)

### 29. Tragedy(and an insight)

Playing against V3 316Million(the long anticipated "superior" version to V3 5Million) immediately killed all excitement on move 10: it hung its queen. This is expected given the design, but I didn't expect a queen hang so early. The model only sees piece placement, has no attack or hanging-piece features, and does no search. It is trained to imitate elite moves, not to avoid losing material, so nothing in training penalizes a blunder as long as the move resembles what players do.

It's like a child who copies how people eat with a fork and spoon without knowing why those utensils work (a hand is just as plausible a utensil to them). The model reproduces the surface pattern of strong play without the reasons behind it.

[Full V3 game (PGN)](data/human%20testing/human_vs_cnn_full_v3_001.pgn) · [Position after 10. Ba3 (FEN)](data/human%20testing/positions/full_v3_001_after_10_Ba3.fen)

### 30. Stopping point

For now, this is a good place to stop! At this point, the model can play semi-adequately, but adding in more data isn’t the fix. The real fix is with the CNN, but that increases complexity beyond what I’m aiming for right now. For now, I have a network that can play chess accurately, and I have clear goals for the future.

### 31. Project reflection

Overall, this project evolved from just an introduction to a simple neural network quickly snowballed into experiments involving parallel processing, memory management, data engineering, machine learning, and much more. I would say that I’m satisfied for now.

### 32. Final performance

The final implementation achieved a peak validation accuracy of 41.47%, having trained on approximately 313.8 million positions extracted from 3.82 million chess games. The most important takeaway was that 62x’ing the data input didn’t 62x the accuracy(that would also be impossible), it 1.025x’d it. However, I was thoroughly impressed with how the model replicated opening principle, positional awareness, and tactical patterns without having to search once.

[Best full V3 checkpoint](data/experiments/full_cnn_v3/run_kwwzf1n2/best_model.pt) · [Interactive game code](main.py)

### 33. Limits of imitation learning

However, if I want the model to become “better”, I’ll have to step outside of imitation learning. The model displayed the ability to produce convincing moves, but it doesn’t recognize threats or opportunities. While it sometimes can produce an attack, that’s more so a product of it observing humans noticing a tactical opening. 

### 34. Future experiments

Should I revisit this project in the future, I would like to investigate the following:

- Implementing residual convolutional neural networks.
- Introducing piece-specific attack and defence representations.
- Experimenting with multi-task learning and auxiliary prediction objectives.
- Developing a learned position evaluation through a value head.
- Investigating reinforcement learning through self-play.
- Measuring competitive playing strength and tactical accuracy.
- Adding in some sort of visual replacement for the current playing board because the current CLI approach may be difficult to use for someone less chess inclined(for example, one may need to look up how to type in "Pawn e4" to the console).

### 35. Closing thoughts

Overall, though, this project was a good dip into neural networks, figuring out how they learn, and the overall machinery behind the code. I feel like taking that one class about the mathematical foundations of AI actually did help me understand what was being done behind the scenes. There is a clear path in the future though, once my knowledge increases.
This leads back to the main question:
How much of chess can a neural network genuinely learn to understand without ever explicitly calculating a future position? 

</details>

## Setup

Install the dependencies in a Python virtual environment.

```sh
python -m pip install -r requirements.txt
```

Place the PGN files in `data/train/`. The trainer reserves `lichess_elite_2014-12.pgn` for validation.

## External validation and testing

`prepare_holdouts.py` maps validation to `D:/Pgn2017/Pgn2017` and testing to
`D:/Pgn2018/Pgn2018`. Both archives contain games also present in training.
The script samples games at random byte offsets, which can bias the sample by
game length. It excludes player pairings seen with the same colors in the
training PGNs and keeps the two samples separate. The samples cover a wider
range of ratings than the elite training data.

The 1,000-game samples are already prepared locally. On a fresh checkout,
run `python prepare_holdouts.py` once with the SSD connected.
For a new training run, append `--external-validation` to either command below.
This keeps the original training cache and saves results in a separate folder.

After choosing a final checkpoint, evaluate it once on the test sample.

```sh
python neural.py evaluate data/test/external_1000.pgn --model path/to/best_model.pt
```

## Training

Run the 5-million-position pilot.

```sh
python train_cnn.py 5m
```

For the full dataset, check that `FULL_CACHE` in `train_cnn.py` points to a drive with enough free space. It defaults to the D drive(as I used my external drive, but)

```sh
python train_cnn.py full
```

Both commands build or reuse the position cache and save model checkpoints and metrics under `data/experiments/`.

## Credits and Acknowledgements

### Personal Contribution

I set out to see how well a neural network could play chess by learning from human games without searching ahead. I compared the MLP and CNN models, tested how training on more games affected accuracy, and played against both V3 models. I chose the position after 10. Ba3 as a test case for whether future versions can spot a threat to their queen.

### Datasets

- [Lichess Elite Database](https://database.nikonoel.fr/) provided the expert games I used for supervised training and validation.
- [Lichess Open Database](https://database.lichess.org/) provided the games I sampled for external validation and testing.

### Libraries and Frameworks

- [PyTorch](https://pytorch.org/) for building and training the neural network on the GPU.
- [python-chess](https://python-chess.readthedocs.io/) for representing board positions, generating legal moves and parsing PGN files.
- [NumPy](https://numpy.org/) for encoding positions and storing training data in compact arrays.

### Development Assistance with Artificial Intelligence

I used OpenAI Codex and Github Copilot to help implement and debug the training pipeline, explore network architectures, benchmark performance and document the experiments.
