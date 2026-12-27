# Rehearsal

**A robot arm that practises its fix in a digital twin before trying it for real.**

When a pick goes wrong, most robots stop or repeat the same mistake. This SO-101 arm notices the failure, asks a vision-language model what probably went wrong, and practises several fixes in digital twins. Then it does the one that worked most often, or asks a person if none did.

![Twenty-four digital twins practising four fixes](docs/img/rehearse.jpg)

- **Watch it:** open `docs/index.html` through a web server (see below) for an interactive 3D replay.
- **Results:** [see the comparison](#results), including where rehearsal does *not* help.

## How it works

| Step | What happens | Code |
|---|---|---|
| Act | An overhead camera finds the items and the arm picks and places one. | `perception.py`, `robot.py` |
| Notice | A 26 KB network reads only motor signals, 50 times a second, and stops the arm when the grip fails. The camera checks the result. | `reflex.py` |
| Understand | A vision-language model sees before and after pictures plus the motor report. It names a cause and suggests four fixes. | `vlm.py` |
| Rehearse | The twin first checks whether the named cause can *recreate* the failure. If not, it considers other causes too. Every fix is then practised in the same six imagined worlds, each with different guesses about friction, balance and strength. If none is convincing, the twin tries variations of its own. | `twin.py` |
| Correct | The robot does the best fix. If even that worked in fewer than 3 of 10 rehearsals, it asks a person. | `agent.py` |

Five failures are injected: a **slipping grip**, an **unbalanced item** that swings loose, an item that **moved** after the picture was taken, a **blocked bin**, and the **wrong item** in the bin.

## Run it

Needs Python 3.11 or newer.

```bash
pip install -r requirements.txt
```

Watch the recorded runs in your browser at http://localhost:8000:

```bash
python -m http.server 8000 --directory docs
```

Run one failure from start to finish. Choose `slippery`, `unbalanced`, `moved`, `blocked` or `wrong_item`:

```bash
python scripts/demo.py slippery
```

On a Linux machine without a screen, put `MUJOCO_GL=egl` in front.

### Choose the vision model

The default is a model hosted by Cyberwave (Gemini Robotics ER). Set `CYBERWAVE_API_KEY` first; it needs an active Cyberwave plan with AI credit.

To run without the cloud, start [llama.cpp](https://github.com/ggml-org/llama.cpp) with [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF) and add `--backend local`:

```bash
llama-server -m Qwen3VL-4B-Instruct-Q4_K_M.gguf --mmproj mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf --port 8091 -c 4096 -np 1
```

### Connect it to Cyberwave

Create the matching environment in your workspace, once:

```bash
python scripts/demo.py --setup YOUR-WORKSPACE-SLUG
```

Then run with the arm mirrored live on its Cyberwave twin. A failure raises an alert there, which is resolved when the robot recovers:

```bash
python scripts/demo.py slippery --mirror
```

![The matching arm and items in Cyberwave, reaching for the red cube](docs/img/cyberwave.jpg)

Cyberwave can export that environment to MuJoCo. `python scripts/demo.py --compare` checks that its arm is the same as the one simulated here: over 200 random poses the two differ by 0.54 mm on average and 1.48 mm at most.

## Results

The comparison is still running. Numbers will appear here when it finishes.

## What is real and what is not

- **No physical robot was used.** The "real" robot is a second MuJoCo simulation. Its friction, balance point and item strength are hidden from the twin, which sees only camera detections and motor signals. Real hardware would add errors this does not model.
- The twin's guesses are drawn from broad ranges that include the values used in the "real" world. A real workcell could fall outside them.
- Contact is simulated at the finger pads only. The rest of the arm passes through objects.
- Rehearsals run in MuJoCo on this computer, not in Cyberwave's cloud simulator. Cyberwave provides the environment, the live twin, the alerts, the arm check and (optionally) the hosted vision model.
- The reflex caught 17 of 19 lost grips with no false alarms in 41 good ones, on 60 held-out episodes. It takes about 16 microseconds per check on a cloud server CPU. It was not timed on an edge device.
- "Damaged" means the squeeze went above a hidden limit. Nothing visibly breaks.

## Repeat the experiments

```bash
python -m pytest tests
python scripts/train_reflex.py 240
python scripts/benchmark.py run --per-cause 15 --backend local --out results/mine.jsonl
python scripts/benchmark.py table results/mine.jsonl
```

The benchmark can be stopped and restarted; it skips finished runs. Rebuild the web page with `npm install && npm run build` in `web/`.

## Credits

SO-101 model from [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (Apache 2.0). Physics by [MuJoCo](https://mujoco.org). Typeface: Familjen Grotesk (SIL OFL). Built for the Cyberwave Builders Program with the help of Claude Code.
