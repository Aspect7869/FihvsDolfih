import json
import math
import random
import time
import numpy as np

# --- Shared Physics Constants (must match game.js) ---
WIDTH = 960.0
HEIGHT = 600.0
WALL_PAD = 18.0
WALL_BUFFER = 62.0
SENSE_RANGE = 450.0
TURN_RATE = 0.085

FISH_MIN_SPEED = 1.6
FISH_MAX_SPEED = 3.4
DOLPHIN_MIN_SPEED = 1.7
DOLPHIN_MAX_SPEED = 3.65
EAT_RADIUS = 18.0

# --- Evolution Hyperparameters ---
GENERATIONS = 200
INPUT_SIZE = 7
HIDDEN_SIZE = 14
OUTPUT_SIZE = 2

NUM_FISH = 32
NUM_DOLPHINS = 24
FISH_ELITES = 6
DOLPHIN_ELITES = 5
FISH_EVAL_FRAMES = 420
DOLPHIN_EVAL_FRAMES = 420
EVAL_PREY_COUNT = 12
HOF_SIZE = 8


def wrap_angle_np(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def smooth_step_np(x, y, angle, turn, thrust, min_spd, max_spd):
    """Vectorized movement + smooth wall-gliding boundary (zero instant flips)."""
    angle = wrap_angle_np(angle + np.clip(turn, -1.0, 1.0) * TURN_RATE)
    speed = min_spd + np.clip(thrust, 0.0, 1.0) * (max_spd - min_spd)

    x = x + np.cos(angle) * speed
    y = y + np.sin(angle) * speed

    span = WALL_BUFFER - WALL_PAD
    push_x = np.zeros_like(x)
    push_y = np.zeros_like(y)

    left_t = np.clip((WALL_BUFFER - x) / span, 0.0, 1.0)
    right_t = np.clip((x - (WIDTH - WALL_BUFFER)) / span, 0.0, 1.0)
    top_t = np.clip((WALL_BUFFER - y) / span, 0.0, 1.0)
    bot_t = np.clip((y - (HEIGHT - WALL_BUFFER)) / span, 0.0, 1.0)

    push_x += (left_t * left_t - right_t * right_t) * 0.95
    push_y += (top_t * top_t - bot_t * bot_t) * 0.95

    near = (push_x != 0.0) | (push_y != 0.0)
    if np.any(near):
        vx = np.cos(angle[near])
        vy = np.sin(angle[near])
        px = push_x[near]
        py = push_y[near]
        yn = y[near]
        xn = x[near]

        # If heading almost straight into a wall, bank smoothly toward tank center
        head_on_x = (px != 0.0) & (vx * px < 0.0) & (np.abs(vy) < 0.35)
        vy = np.where(head_on_x, vy + np.where(yn < HEIGHT * 0.5, 0.45, -0.45) * np.minimum(1.0, np.abs(px)), vy)

        head_on_y = (py != 0.0) & (vy * py < 0.0) & (np.abs(vx) < 0.35)
        vx = np.where(head_on_y, vx + np.where(xn < WIDTH * 0.5, 0.45, -0.45) * np.minimum(1.0, np.abs(py)), vx)

        desired = np.arctan2(vy + py, vx + px)
        diff = wrap_angle_np(desired - angle[near])
        angle[near] = wrap_angle_np(angle[near] + np.clip(diff, -0.16, 0.16))

    x = np.clip(x, WALL_PAD, WIDTH - WALL_PAD)
    y = np.clip(y, WALL_PAD, HEIGHT - WALL_PAD)
    return x, y, angle


def build_inputs_np(x, y, angle, tx, ty):
    """7 smooth, discontinuity-free inputs: [sin(rel), cos(rel), prox, x_norm, y_norm, cos(a), sin(a)]."""
    dx = tx - x
    dy = ty - y
    dist = np.hypot(dx, dy)
    rel = wrap_angle_np(np.arctan2(dy, dx) - angle)
    prox = 1.0 - np.minimum(dist, SENSE_RANGE) / SENSE_RANGE
    return np.stack(
        [
            np.sin(rel),
            np.cos(rel),
            prox,
            (2.0 * x) / WIDTH - 1.0,
            (2.0 * y) / HEIGHT - 1.0,
            np.cos(angle),
            np.sin(angle),
        ],
        axis=-1,
    )


class Brain:
    def __init__(self):
        self.w1 = np.random.randn(HIDDEN_SIZE, INPUT_SIZE) * 0.65
        self.b1 = np.zeros(HIDDEN_SIZE)
        self.w2 = np.random.randn(OUTPUT_SIZE, HIDDEN_SIZE) * 0.65
        self.b2 = np.zeros(OUTPUT_SIZE)

    def forward_batch(self, x):
        # x shape: (..., 7) -> turns (...), thrusts (...)
        a1 = np.tanh(x @ self.w1.T + self.b1)
        z2 = a1 @ self.w2.T + self.b2
        turns = np.tanh(z2[..., 0])
        thrusts = 1.0 / (1.0 + np.exp(-np.clip(z2[..., 1], -20.0, 20.0)))
        return turns, thrusts

    def copy(self):
        clone = Brain.__new__(Brain)
        clone.w1 = self.w1.copy()
        clone.b1 = self.b1.copy()
        clone.w2 = self.w2.copy()
        clone.b2 = self.b2.copy()
        return clone

    def mutate(self, rate=0.18, strength=0.35):
        for param in (self.w1, self.b1, self.w2, self.b2):
            mask = np.random.rand(*param.shape) < rate
            param += mask * np.random.randn(*param.shape) * strength

    def to_dict(self):
        return {
            "w1": np.round(self.w1, 5).tolist(),
            "b1": np.round(self.b1, 5).tolist(),
            "w2": np.round(self.w2, 5).tolist(),
            "b2": np.round(self.b2, 5).tolist(),
        }


def crossover(pa, pb):
    child = Brain.__new__(Brain)
    for attr in ("w1", "b1", "w2", "b2"):
        a = getattr(pa, attr)
        b = getattr(pb, attr)
        mask = np.random.rand(*a.shape) < 0.5
        setattr(child, attr, np.where(mask, a, b).copy())
    return child


def eval_fish_1v1(fish_brains, dolphin_brain, seed):
    """Evaluates all N fish brains simultaneously in identical 1v1 chases (zero spawn luck)."""
    rng = np.random.default_rng(seed)
    n = len(fish_brains)

    # Identical initial geometry for all N fish so comparison is 100% fair
    d0_x = rng.uniform(220.0, WIDTH - 220.0)
    d0_y = rng.uniform(160.0, HEIGHT - 160.0)
    d0_a = rng.uniform(-np.pi, np.pi)

    offset_ang = rng.uniform(-np.pi, np.pi)
    offset_dist = rng.uniform(135.0, 210.0)
    f0_x = float(np.clip(d0_x + math.cos(offset_ang) * offset_dist, 90.0, WIDTH - 90.0))
    f0_y = float(np.clip(d0_y + math.sin(offset_ang) * offset_dist, 90.0, HEIGHT - 90.0))
    f0_a = rng.uniform(-np.pi, np.pi)

    fx = np.full(n, f0_x, dtype=np.float64)
    fy = np.full(n, f0_y, dtype=np.float64)
    fa = np.full(n, f0_a, dtype=np.float64)
    dx = np.full(n, d0_x, dtype=np.float64)
    dy = np.full(n, d0_y, dtype=np.float64)
    da = np.full(n, d0_a, dtype=np.float64)

    alive = np.ones(n, dtype=bool)
    fitness = np.zeros(n, dtype=np.float64)
    surv_frames = np.zeros(n, dtype=np.float64)

    w1_f = np.stack([b.w1 for b in fish_brains])
    b1_f = np.stack([b.b1 for b in fish_brains])
    w2_f = np.stack([b.w2 for b in fish_brains])
    b2_f = np.stack([b.b2 for b in fish_brains])

    prev_dist = np.hypot(fx - dx, fy - dy)

    for _ in range(FISH_EVAL_FRAMES):
        if not np.any(alive):
            break

        # 1. Batched fish brain forward pass
        x_f = build_inputs_np(fx, fy, fa, dx, dy)
        a1 = np.tanh(np.einsum("nij,nj->ni", w1_f, x_f) + b1_f)
        z2 = np.einsum("noj,nj->no", w2_f, a1) + b2_f
        f_turns = np.tanh(z2[:, 0])
        f_thrusts = 1.0 / (1.0 + np.exp(-np.clip(z2[:, 1], -20.0, 20.0)))

        # 2. Dedicated predator step (None = sharp baseline pursuer)
        if dolphin_brain is None:
            rel_d = wrap_angle_np(np.arctan2(fy - dy, fx - dx) - da)
            d_turns = np.clip(rel_d / TURN_RATE, -1.0, 1.0)
            # Slow down slightly on sharp turns to tighten turning radius
            d_thrusts = np.where(np.abs(rel_d) > 0.85, 0.35, 1.0)
        else:
            x_d = build_inputs_np(dx, dy, da, fx, fy)
            d_turns, d_thrusts = dolphin_brain.forward_batch(x_d)

        fx, fy, fa = smooth_step_np(fx, fy, fa, f_turns, f_thrusts, FISH_MIN_SPEED, FISH_MAX_SPEED)
        dx, dy, da = smooth_step_np(dx, dy, da, d_turns, d_thrusts, DOLPHIN_MIN_SPEED, DOLPHIN_MAX_SPEED)

        dist = np.hypot(fx - dx, fy - dy)
        caught = alive & (dist < EAT_RADIUS)
        alive[caught] = False

        # Rewards: survive + actively widen gap + keep distance + stay off walls
        delta_d = dist - prev_dist
        near_threat = dist < 320.0
        wall_pen = (
            (fx < 48.0) | (fx > WIDTH - 48.0) | (fy < 48.0) | (fy > HEIGHT - 48.0)
        )

        step_reward = (
            1.0
            + 0.45 * (np.minimum(dist, 300.0) / 300.0)
            + np.where(near_threat, 0.65 * delta_d, 0.0)
            - np.where(wall_pen, 0.4, 0.0)
        )
        fitness += np.where(alive, step_reward, 0.0)
        surv_frames += alive
        prev_dist = dist

    return fitness, surv_frames


def eval_dolphins_batch(dolphin_brains, prey_brain, seed):
    """Evaluates all D dolphins simultaneously in identical 12-fish tanks."""
    rng = np.random.default_rng(seed)
    d_cnt = len(dolphin_brains)
    m = EVAL_PREY_COUNT

    d0_x = rng.uniform(220.0, WIDTH - 220.0)
    d0_y = rng.uniform(160.0, HEIGHT - 160.0)
    d0_a = rng.uniform(-np.pi, np.pi)

    f0_x = np.empty(m, dtype=np.float64)
    f0_y = np.empty(m, dtype=np.float64)
    for j in range(m):
        for _ in range(25):
            cx = rng.uniform(70.0, WIDTH - 70.0)
            cy = rng.uniform(70.0, HEIGHT - 70.0)
            if math.hypot(cx - d0_x, cy - d0_y) > 150.0:
                break
        f0_x[j] = cx
        f0_y[j] = cy
    f0_a = rng.uniform(-np.pi, np.pi, size=m)

    dx = np.full(d_cnt, d0_x, dtype=np.float64)
    dy = np.full(d_cnt, d0_y, dtype=np.float64)
    da = np.full(d_cnt, d0_a, dtype=np.float64)

    fx = np.broadcast_to(f0_x, (d_cnt, m)).copy()
    fy = np.broadcast_to(f0_y, (d_cnt, m)).copy()
    fa = np.broadcast_to(f0_a, (d_cnt, m)).copy()
    alive = np.ones((d_cnt, m), dtype=bool)

    fitness = np.zeros(d_cnt, dtype=np.float64)
    kills = np.zeros(d_cnt, dtype=np.float64)
    cleared = np.zeros(d_cnt, dtype=bool)

    w1_d = np.stack([b.w1 for b in dolphin_brains])
    b1_d = np.stack([b.b1 for b in dolphin_brains])
    w2_d = np.stack([b.w2 for b in dolphin_brains])
    b2_d = np.stack([b.b2 for b in dolphin_brains])

    arange_d = np.arange(d_cnt)
    prev_target = np.full(d_cnt, -1, dtype=np.int64)
    prev_min_dist = np.full(d_cnt, SENSE_RANGE, dtype=np.float64)

    for frame in range(DOLPHIN_EVAL_FRAMES):
        has_prey = np.any(alive, axis=1)
        if not np.any(has_prey):
            break

        # 1. Prey step (None = actively fleeing baseline fish)
        if prey_brain is None:
            away_ang = np.arctan2(fy - dy[:, None], fx - dx[:, None])
            rel_away = wrap_angle_np(away_ang - fa)
            f_turns = np.clip(rel_away / TURN_RATE, -1.0, 1.0)
            f_thrusts = np.ones((d_cnt, m), dtype=np.float64)
        else:
            x_f = build_inputs_np(fx, fy, fa, dx[:, None], dy[:, None])
            f_turns, f_thrusts = prey_brain.forward_batch(x_f)

        fx, fy, fa = smooth_step_np(fx, fy, fa, f_turns, f_thrusts, FISH_MIN_SPEED, FISH_MAX_SPEED)

        # 2. Nearest alive target per dolphin
        dists = np.hypot(fx - dx[:, None], fy - dy[:, None])
        masked = np.where(alive, dists, 1e9)
        nearest_idx = np.argmin(masked, axis=1)
        tx = fx[arange_d, nearest_idx]
        ty = fy[arange_d, nearest_idx]

        # 3. Dolphin batched forward pass
        x_d = build_inputs_np(dx, dy, da, tx, ty)
        a1 = np.tanh(np.einsum("dij,dj->di", w1_d, x_d) + b1_d)
        z2 = np.einsum("doj,dj->do", w2_d, a1) + b2_d
        d_turns = np.tanh(z2[:, 0])
        d_thrusts = 1.0 / (1.0 + np.exp(-np.clip(z2[:, 1], -20.0, 20.0)))

        dx, dy, da = smooth_step_np(dx, dy, da, d_turns, d_thrusts, DOLPHIN_MIN_SPEED, DOLPHIN_MAX_SPEED)

        # 4. Post-step distances & rewards
        post_dists = np.hypot(fx - dx[:, None], fy - dy[:, None])
        post_target_dist = post_dists[arange_d, nearest_idx]
        rel_ang = wrap_angle_np(np.arctan2(ty - dy, tx - dx) - da)

        same_target = has_prey & (nearest_idx == prev_target)
        closing = np.where(same_target, prev_min_dist - post_target_dist, 0.0)

        fitness += np.where(
            has_prey,
            0.9 * closing
            + 0.35 * (1.0 - np.minimum(post_target_dist, SENSE_RANGE) / SENSE_RANGE)
            + 0.25 * np.maximum(0.0, np.cos(rel_ang)),
            0.0,
        )

        # 5. Strike collisions
        eaten = alive & (post_dists < EAT_RADIUS)
        kills_now = eaten.sum(axis=1)
        alive[eaten] = False
        kills += kills_now
        fitness += kills_now * 180.0

        # Early tank-clear bonus
        just_cleared = (~cleared) & (~np.any(alive, axis=1))
        if np.any(just_cleared):
            fitness[just_cleared] += (DOLPHIN_EVAL_FRAMES - frame) * 1.2
            cleared[just_cleared] = True

        prev_target = np.where(kills_now > 0, -1, nearest_idx)
        prev_min_dist = post_target_dist

    return fitness, kills


def evolve_population(brains, scores, elite_count, target_size, rate, strength):
    order = np.argsort(scores)[::-1]
    elites = [brains[i] for i in order[:elite_count]]

    # Preserve top 2 untouched
    next_gen = [elites[0].copy(), elites[1].copy()]
    while len(next_gen) < target_size - 2:
        if random.random() < 0.55:
            p1, p2 = random.sample(elites, 2)
            child = crossover(p1, p2)
        else:
            child = random.choice(elites).copy()
        child.mutate(rate=rate, strength=strength)
        next_gen.append(child)

    # Fresh immigrants for sustained genetic diversity
    while len(next_gen) < target_size:
        next_gen.append(Brain())

    return next_gen, elites[0].copy()


def main():
    t0 = time.time()
    fish_brains = [Brain() for _ in range(NUM_FISH)]
    dolphin_brains = [Brain() for _ in range(NUM_DOLPHINS)]

    best_fish = fish_brains[0].copy()
    best_dolphin = dolphin_brains[0].copy()
    fish_hof = [best_fish.copy()]
    dolphin_hof = [best_dolphin.copy()]

    print(
        f"Co-evolving {NUM_FISH} Fih (1v1 chases) vs {NUM_DOLPHINS} Dolfih "
        f"(12-fish tanks) for {GENERATIONS} generations..."
    )

    for gen in range(1, GENERATIONS + 1):
        progress = gen / GENERATIONS
        mut_rate = 0.24 - 0.14 * progress
        mut_strength = 0.45 - 0.30 * progress

        # --- Pass 1: Evaluate Fish in 4 parallel 1v1 trials ---
        # Always include 2 trials vs sharp baseline hunter + evolved & HOF dolphins
        fish_opponents = [None, None, best_dolphin, random.choice(dolphin_hof)]
        fish_scores = np.zeros(NUM_FISH, dtype=np.float64)
        fish_surv = np.zeros(NUM_FISH, dtype=np.float64)

        for t, opp in enumerate(fish_opponents):
            sc, sv = eval_fish_1v1(fish_brains, opp, seed=gen * 100 + t)
            fish_scores += sc / len(fish_opponents)
            fish_surv += sv / len(fish_opponents)

        best_f_idx = int(np.argmax(fish_scores))
        fish_brains, best_fish = evolve_population(
            fish_brains, fish_scores, FISH_ELITES, NUM_FISH, mut_rate, mut_strength
        )

        # --- Pass 2: Evaluate Dolphins across 3 tank trials ---
        prey_opponents = [None, best_fish, random.choice(fish_hof)]
        dolphin_scores = np.zeros(NUM_DOLPHINS, dtype=np.float64)
        dolphin_kills = np.zeros(NUM_DOLPHINS, dtype=np.float64)

        for t, prey_b in enumerate(prey_opponents):
            sc, kl = eval_dolphins_batch(dolphin_brains, prey_b, seed=gen * 1000 + t)
            dolphin_scores += sc / len(prey_opponents)
            dolphin_kills += kl / len(prey_opponents)

        best_d_idx = int(np.argmax(dolphin_scores))
        dolphin_brains, best_dolphin = evolve_population(
            dolphin_brains, dolphin_scores, DOLPHIN_ELITES, NUM_DOLPHINS, mut_rate, mut_strength
        )

        if gen % 10 == 0:
            fish_hof.append(best_fish.copy())
            dolphin_hof.append(best_dolphin.copy())
            if len(fish_hof) > HOF_SIZE:
                fish_hof.pop(0)
            if len(dolphin_hof) > HOF_SIZE:
                dolphin_hof.pop(0)

        if gen == 1 or gen % 20 == 0 or gen == GENERATIONS:
            print(
                f"Gen {gen:3d}/{GENERATIONS} | "
                f"Best Fih 1v1 Surv: {fish_surv[best_f_idx]:5.1f}/{FISH_EVAL_FRAMES}f "
                f"(Fit: {fish_scores[best_f_idx]:5.1f}) | "
                f"Best Dolfih Kills: {dolphin_kills[best_d_idx]:4.1f}/{EVAL_PREY_COUNT} "
                f"(Fit: {dolphin_scores[best_d_idx]:6.1f})"
            )

    payload = {
        "meta": {
            "generations": GENERATIONS,
            "architecture": [INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE],
            "turn_rate": TURN_RATE,
            "fish_speed": [FISH_MIN_SPEED, FISH_MAX_SPEED],
            "dolphin_speed": [DOLPHIN_MIN_SPEED, DOLPHIN_MAX_SPEED],
        },
        "fish": best_fish.to_dict(),
        "dolphin": best_dolphin.to_dict(),
    }

    with open("weights.json", "w", encoding="utf-8") as f:
        json.dump(payload, f)

    print(f"\nDone in {time.time() - t0:.1f}s -> Saved evolved brains to weights.json")


if __name__ == "__main__":
    main()