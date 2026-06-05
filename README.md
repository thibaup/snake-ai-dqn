# Snake AI DQN

A small reinforcement-learning project for training a dueling DQN agent to play Snake, plus a playable viewer for a trained Keras model.

## Install

```powershell
python -m pip install -r requirements.txt
```

## Train

```powershell
python train.py --episodes 700 --batch-size 256 --model-out dqn_snake_model.keras
```

For a quick smoke run:

```powershell
python train.py --episodes 1 --batch-size 1 --speed 120 --model-out dqn_snake_model.keras
```

## Play With A Trained Model

```powershell
python play.py --model dqn_snake_model.keras
```

The trained model is intentionally not committed. Generate it with `train.py`, or add a release asset if you want to publish a pretrained model later.

## License

MIT License. See [LICENSE](LICENSE).
