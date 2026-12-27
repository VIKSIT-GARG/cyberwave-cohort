# Rehearsal

**A robot arm that practises its fix in a digital twin before trying it for real.**

When a pick goes wrong, most robots stop or repeat the same mistake. This SO-101 arm notices the failure, asks a vision-language model what probably went wrong, and practises several fixes in digital twins. Then it does the one that worked most often, or asks a person if none did.

![Twenty-four digital twins practising four fixes](docs/img/rehearse.jpg)

- **Demo video (2 min 36 s):** [docs/demo.mp4](docs/demo.mp4)
- **Interactive 3D replay:** open `docs/index.html` through a web server ([how](#run-it)), or on GitHub Pages if it is turned on.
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

Watch the recorded runs in your browser. Start this, then open http://localhost:8000:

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

**Rehearsing nearly halves the wrong moves on the real robot (15 instead of 27), while recovering about as often as the best alternatives.**

Every method faced the same 75 failures (15 of each kind) and could try up to two fixes. "Failed fixes" counts fixes done on the robot that did not solve the problem.

| Method | Recovered | 95% interval | slippery | unbalanced | moved | blocked | wrong_item | Failed fixes on the robot | Items damaged | Asked a person |
|---|---|---|---|---|---|---|---|---|---|---|
| Give up | 0/75 (0%) | 0% to 5% | 0/15 | 0/15 | 0/15 | 0/15 | 0/15 | 0 | 0 | 0 |
| Look again and retry | 23/75 (31%) | 21% to 42% | 0/15 | 4/15 | 14/15 | 5/15 | 0/15 | 104 | 0 | 0 |
| Do what the vision model says | 46/75 (61%) | 50% to 72% | 9/15 | 15/15 | 14/15 | 8/15 | 0/15 | 55 | 7 | 0 |
| The same, plus a clean-up rule | 61/75 (81%) | 71% to 89% | 9/15 | 15/15 | 14/15 | 8/15 | 15/15 | 27 | 6 | 0 |
| Rehearse random fixes | 64/75 (85%) | 76% to 92% | 11/15 | 15/15 | 13/15 | 12/15 | 13/15 | 24 | 5 | 1 |
| **Rehearse the model's fixes** | 63/75 (84%) | 74% to 91% | 9/15 | 14/15 | 14/15 | 11/15 | 15/15 | 15 | 2 | 6 |

The clean-up rule is: if a wrong item is in the bin, take it out first. The rehearsing robot already has that rule, so the row that includes it is the fair comparison.

What we learned:

- **Checking beats repeating.** Retrying recovered 23 of 75. Rehearsing recovered 63.
- **Rehearsing did not recover more often than the model with the clean-up rule** (63 against 61, a tie). It did make fewer mistakes: 15 failed fixes against 27, and 2 damaged items against 6. In 7 failures the model's approach did a bad fix and rehearsal did not; the reverse never happened (sign test, p = 0.016). We chose this measure after seeing the results, and asking a person 6 times also avoids some failed fixes, so it should be confirmed on new runs.
- **The vision model's ideas were no better than random ones, once rehearsed** (63 against 64). Rehearsal does most of the work.
- **The diagnosis was right in 50 of 75 cases.** All 15 unbalanced items were misjudged, and 14 of them were still fixed.
- **Slippery items remain hard:** 9 of 15.
- Rehearsing takes about 36 seconds per round on one CPU core that was shared with the vision model.

The vision model was Qwen3-VL-4B (4-bit), running on a CPU. A stronger model may give better ideas. The first attempt had to fail, and the camera had to notice, for a case to count: see `results/local.selection.json`. In 5 blocked-bin cases the camera wrongly reported success, and those were left out. Raw results: `results/local.jsonl`.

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

The benchmark can be stopped and restarted; it skips finished runs. Rebuild the web page with `npm install && npm run build` in `web/`. `web/film.mjs` renders the video.

## Credits

SO-101 model from [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (Apache 2.0). Physics by [MuJoCo](https://mujoco.org). Typeface: Familjen Grotesk (SIL OFL). Built for the Cyberwave Builders Program with the help of Claude Code.
