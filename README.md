# Multi-Rule Game AI Engine

> Reinforcement learning agents for traditional board and card games — supporting 8+ Mahjong variants, Guandan, Dou Di Zhu, and more.

## Overview

This project builds AI agents for traditional games using deep reinforcement learning. Unlike standard game AI benchmarks (Chess, Go, Poker), these games feature:

- **Imperfect information** — hidden opponent hands
- **Multi-agent cooperation** — 2v2 team dynamics (Guandan, some Mahjong variants)
- **Dynamic rule sets** — wild cards change every round, 200+ regional Mahjong rule variants
- **Massive action spaces** — up to 10,000+ legal moves per turn

## Supported Games

| Game | Players | Type | Status |
|------|---------|------|--------|
| Mahjong (Changsha) | 4 | Imperfect info, competitive | ✅ Trained |
| Mahjong (Sichuan Bloody) | 4 | Imperfect info, competitive | ✅ Trained |
| Mahjong (Guangdong) | 4 | Imperfect info, competitive | ✅ Trained |
| Mahjong (Japanese Riichi) | 4 | Imperfect info, competitive | ✅ Trained |
| Guandan (掼蛋) | 4 (2v2) | Imperfect info, cooperative | ✅ Trained |
| Dou Di Zhu (斗地主) | 3 | Imperfect info, asymmetric | ✅ Trained |
| Chinese Poker | 2-4 | Imperfect info | 🔄 In progress |
| Go (Weiqi) | 2 | Perfect info | 🔄 In progress |

## Architecture

```
┌─────────────────────────────────────────┐
│            Multi-Game AI Engine          │
├─────────────┬───────────┬───────────────┤
│  Shared     │  Rule     │  Difficulty   │
│  Base Model │  Adapter  │  Controller   │
│  (LSTM+MLP) │  Layers   │  (5 levels)  │
├─────────────┴───────────┴───────────────┤
│         Game Environment Layer           │
│  (Mahjong | Guandan | DDZ | ...)        │
└─────────────────────────────────────────┘
```

### Key Design Decisions

1. **Two-stage action selection** — First classify action type, then select specific cards. Reduces branching factor by ~50x.

2. **LSTM history encoder** — Captures implicit signals from play history. Critical for cooperative games where partners communicate through card choices.

3. **Rule-conditioned training** — Shared parameters across game variants with rule-specific adapter layers. Enables transfer learning between similar rulesets.

4. **DMC (Deep Monte Carlo) training** — Self-play with ~500M games per variant. Distributed across multiple GPUs.

## Performance

### Guandan (vs rule-based baseline)

| Metric | Our Agent | Baseline |
|--------|-----------|----------|
| Win rate | 72.3% | 50.0% |
| Avg rank-up/game | 1.8 | 1.1 |
| Bomb timing accuracy | 68% | 41% |
| Partner coordination | 0.73 | 0.52 |

### Mahjong (Changsha rules, vs amateur human players)

| Metric | AI | Human Avg |
|--------|-----|----------|
| Win rate (4-player) | 31.2% | 25.0% |
| Avg points/round | +12.4 | +0.0 |
| Defensive discard accuracy | 89% | 71% |

## Interesting Findings

- **Cooperation emerges from self-play.** Agents develop partner-signaling conventions without explicit programming. Different training runs produce different "dialects."

- **The hardest skill is restraint.** Knowing when NOT to play a bomb or when to deliberately lose a trick took 3x more training to converge vs offensive play.

- **Cross-variant transfer works.** An agent pre-trained on Sichuan Mahjong learns Changsha rules in 40% fewer iterations than training from scratch.

## API

```python
from game_ai import GameEngine

engine = GameEngine()

# Load a specific game + ruleset
game = engine.load("mahjong", variant="changsha")

# Get AI recommendation
state = game.get_state(player_id=0)
action = engine.predict(state, difficulty=3)  # 1-5 difficulty scale

# Get explanation
explanation = engine.explain(state, action)
# → "Discard 7-wan: you're one tile away from a flush, 
#    and 7-wan has the lowest remaining count (2 unseen)."
```

## Research References

- Zha et al., "DouZero: Mastering DouDiZhu with Self-Play Deep RL" (ICML 2021)
- Li et al., "Suphx: Mastering Mahjong with Deep RL" (Nature MI 2020)
- Brown & Sandholm, "Superhuman AI for multiplayer poker" (Science 2019)

## Contributing

Interested in adding a new game variant or improving the training pipeline? See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Apache 2.0
