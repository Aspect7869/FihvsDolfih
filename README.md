# Fih vs Dolfih — Co-Evolutionary Neuroevolution Ocean

A browser-playable predator–prey simulation where both a school of fish (**Fih**) and a hunting dolphin (**Dolfih**) co-evolve from scratch using pure **NumPy** neuroevolution—no PyTorch, TensorFlow, or backpropagation—and run at 60 FPS in vanilla **HTML5 Canvas + JavaScript**.
PS : This is a load project, i.e., it solves no real problem and was built by me purely because I was bored. The js and html was generated using antigravity, meanwhile the python script was built completely by me.

**[Play Live on GitHub Pages](https://aspect7869.github.io/FitvsDolfih/)**

---

## Game Modes & Controls

* **Play as Dolfih:** Hunt a school of 26 evolved AI fish before the 45-second timer runs out.
* **Play as Fih:** Swim alongside AI schoolmates, dodge the evolved AI dolphin, and collect glowing food pellets (only visible in Fih mode).
* **Menu Attract Mode:** Watch the evolved AI dolphin hunt the evolved school live behind the main menu.

| Key | Action |
| :--- | :--- |
| `A` / `D` or `←` / `→` | Steer left / right |
| `W` or `↑` | Sprint (max thrust) |
| `S` or `↓` | Slow cruise |
| `ESC` | Return to main menu |

---

## How It Works

### 1. Pure-NumPy Co-Evolution (`train.py` → `weights.json`)
Both species share an identical **`7 → 14 → 2`** Multi-Layer Perceptron (`tanh` hidden layer, `tanh` steering output, `sigmoid` thrust output) trained headless for **200 generations**:

* **7 Discontinuity-Free Inputs:** $[\sin(\Delta\theta),\ \cos(\Delta\theta),\ \text{proximity},\ x_{\text{norm}},\ y_{\text{norm}},\ \cos(\theta),\ \sin(\theta)]$, avoiding angle wrap-around jumps directly behind an agent.
* **Equal Agility, Tight Speed Margin:** Both species share the exact same turn rate (`0.085 rad/frame`) with a narrow speed gap (Fih `1.6–3.4` vs. Dolfih `1.7–3.65`), forcing genuine evasion and pursuit instead of turn-rate exploits.
* **Vectorized Evaluation & Anti-Forgetting:**
  * **32 Fih** evolve in parallel 1v1 chases against a baseline hunter, the current champion dolphin, and a Hall of Fame of past champions.
  * **24 Dolfih** evolve in parallel 12-fish tanks using Common Random Numbers (identical spawn layouts per generation) to eliminate spawn luck.
  * Uses elitism, uniform crossover, annealed Gaussian mutation, and fresh random immigrants each generation.
* Once training finishes, the champion weights for both species are exported to `weights.json` (~2.5 KB) for zero-dependency inference in JavaScript.

### 2. Procedural Animation & Hybrid Schooling (`game.js`)
* **Spine Kinematics:** Rather than rotating rigid shapes, the dolphin (10 joints) and fish (6 joints) use distance- and bend-angle-constrained spine chains layered with a speed-scaled traveling sine wave for natural tail propulsion and banking fins.
* **Smooth Wall Gliding:** A 62 px soft boundary field curves trajectories cleanly along tank edges without abrupt reflections.
* **Boids + Neural Network Blending:** Fish combine their evolved neural network evasion with **Reynolds Boids** (separation, alignment, cohesion). When the dolphin closes in, separation stays strong while alignment/cohesion yield to the neural network, creating a natural fountain-split around the predator.
* **Optional Sprites:** Drop transparent right-facing `dolphin.png` and `fish.png` files into `assets/` to override the procedural renderer automatically.

### 3. More about this:
* I'll probably create a 3D version of this game later when I am not feeling lazy enough.
---

## Project Structure

```text
FishSchool/
├── train.py        # Headless vectorized NumPy co-evolution -> exports weights.json
├── weights.json    # Evolved champion weights for both Fih and Dolfih
├── index.html      # Main menu, HUD, overlays, and Canvas stage
├── game.js         # JS neural network forward pass, spine kinematics, Boids, and gameplay
└── assets/         # Optional: custom dolphin.png & fish.png sprites


