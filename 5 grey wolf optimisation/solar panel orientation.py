import random

# Set random seed for reproducibility of the wolf movements
random.seed(42)

# ==========================================================
# OBJECTIVE FUNCTION (The Prey)
# This function acts as the 'prey' (target) the pack is hunting.
# The goal is to maximize solar panel power output (which means
# minimizing power loss due to tilt/azimuth misalignment).
# ==========================================================
def solar_panel_loss(angles):
    tilt, azimuth = angles
    ideal_tilt = 28.0
    ideal_azimuth = 180.0
    max_power = 500.0
    # Calculate loss based on distance from the ideal 'prey' position
    misalignment_loss = (
        0.08 * (tilt - ideal_tilt) ** 2 + 0.03 * (azimuth - ideal_azimuth) ** 2
    )
    # GWO natively minimizes, so we return negative power (to minimize loss and maximize power)
    return -(max_power - misalignment_loss)

# ==========================================================
# GREY WOLF OPTIMIZATION (GWO) ALGORITHM
# ==========================================================
def gwo_concise(obj_func, bounds, num_wolves=15, max_iter=30):
    dim = len(bounds)

    # --- INITIALIZATION ---
    # Scatter the pack of wolves (candidate solutions) randomly across the search space
    positions = [
        [random.uniform(bounds[j][0], bounds[j][1]) for j in range(dim)]
        for _ in range(num_wolves)
    ]

    # --- THE SOCIAL HIERARCHY ---
    # Initialize the leaders of the pack (Alpha, Beta, Delta)
    # Their positions represent the best solutions found so far.
    alpha_pos, alpha_score = [0.0] * dim, float("inf")  # Alpha (α): Main Leader
    beta_pos, beta_score = [0.0] * dim, float("inf")    # Beta (β): Second-in-command
    delta_pos, delta_score = [0.0] * dim, float("inf")  # Delta (δ): Third-in-command

    # --- MAIN HUNTING LOOP ---
    for t in range(max_iter):
        for i in range(num_wolves):
            # Ensure the wolves stay within the boundaries of the hunting grounds
            for j in range(dim):
                positions[i][j] = max(
                    bounds[j][0], min(bounds[j][1], positions[i][j])
                )

            # Evaluate how close this wolf is to the prey (fitness/energy level)
            fitness = obj_func(positions[i])

            # --- UPDATE SOCIAL RANKINGS ---
            # If a wolf finds a better position than the current Alpha:
            if fitness < alpha_score:
                delta_score, delta_pos = beta_score, list(beta_pos) # Demote Beta to Delta
                beta_score, beta_pos = alpha_score, list(alpha_pos)   # Demote Alpha to Beta
                alpha_score, alpha_pos = fitness, list(positions[i])   # Appoint new Alpha
            # If it's not better than Alpha, but better than Beta:
            elif fitness < beta_score:
                delta_score, delta_pos = beta_score, list(beta_pos) # Demote Beta to Delta
                beta_score, beta_pos = fitness, list(positions[i])   # Appoint new Beta
            # If it's only better than Delta:
            elif fitness < delta_score:
                delta_score, delta_pos = fitness, list(positions[i]) # Appoint new Delta

        # --- EXPLORATION VS EXPLOITATION REGULATOR ---
        # 'a' linearly decreases from 2 to 0. This controls the transition from
        # exploring (searching for prey) to exploiting (attacking/converging on the prey).
        a = 2.0 - t * (2.0 / max_iter)
        phase = (
            "Exploration (Searching)" if a > 1.0 else "Exploitation (Attacking)"
        )

        # --- MONITOR THE PACK SPREAD ---
        # Print progress at the Start (1), Midpoint (15), and End (30) of the hunt
        if t in [0, 14, 29]:
            spread_tilt = max(p[0] for p in positions) - min(
                p[0] for p in positions
            )
            spread_az = max(p[1] for p in positions) - min(
                p[1] for p in positions
            )
            print(f"=== ITERATION {t+1:02d} | a = {a:.2f} | Phase: {phase} ===")
            print(
                f"  Alpha (α) [Leader] : Tilt={alpha_pos[0]:6.2f}°, Azimuth={alpha_pos[1]:6.2f}° -> Power={-alpha_score:7.3f} W"
            )
            print(
                f"  Beta  (β) [2nd]    : Tilt={beta_pos[0]:6.2f}°, Azimuth={beta_pos[1]:6.2f}° -> Power={-beta_score:7.3f} W"
            )
            print(
                f"  Delta (δ) [3rd]    : Tilt={delta_pos[0]:6.2f}°, Azimuth={delta_pos[1]:6.2f}° -> Power={-delta_score:7.3f} W"
            )
            print(
                f"  Omega (ω) Pack Spread: Tilt Δ={spread_tilt:5.2f}°, Azimuth Δ={spread_az:6.2f}°\n"
            )

        # --- UPDATE POSITIONS OF THE PACK (OMEGAS) ---
        # Each omega wolf updates its position based on the guidance of Alpha, Beta, and Delta
        for i in range(num_wolves):
            for j in range(dim):
                # 1. Update position relative to Alpha (Leader)
                r1, r2 = random.random(), random.random()
                A1 = 2 * a * r1 - a # Coefficient pulling towards or pushing away
                C1 = 2 * r2         # Random obstacle coefficient
                D_alpha = abs(C1 * alpha_pos[j] - positions[i][j]) # Distance to Alpha
                X1 = alpha_pos[j] - A1 * D_alpha                   # Step guided by Alpha

                # 2. Update position relative to Beta (Second-in-command)
                r1, r2 = random.random(), random.random()
                A2 = 2 * a * r1 - a
                C2 = 2 * r2
                D_beta = abs(C2 * beta_pos[j] - positions[i][j])   # Distance to Beta
                X2 = beta_pos[j] - A2 * D_beta                     # Step guided by Beta

                # 3. Update position relative to Delta (Third-in-command)
                r1, r2 = random.random(), random.random()
                A3 = 2 * a * r1 - a
                C3 = 2 * r2
                D_delta = abs(C3 * delta_pos[j] - positions[i][j]) # Distance to Delta
                X3 = delta_pos[j] - A3 * D_delta                   # Step guided by Delta

                # 4. Combine the guidance of the three leaders (Average coordinate adjustment)
                positions[i][j] = (X1 + X2 + X3) / 3.0

    # --- HUNT COMPLETED ---
    print("==========================================================")
    print("FINAL PREY CAPTURED (Optimal Solution by Alpha Wolf)")
    print(f"  Optimal Tilt    : {alpha_pos[0]:.4f}° (Target: 28.0000°)")
    print(f"  Optimal Azimuth : {alpha_pos[1]:.4f}° (Target: 180.0000°)")
    print(f"  Max Power Output: {-alpha_score:.4f} W (Target: 500.0000 W)")
    print("==========================================================")

# Execute GWO with Tilt search space [0, 90] and Azimuth search space [0, 360]
gwo_concise(solar_panel_loss, [(0.0, 90.0), (0.0, 360.0)])