import numpy as np


def utility(c, sigma):
    c = np.maximum(c, 1e-8)
    if sigma == 1:
        return np.log(c)
    return (c ** (1 - sigma)) / (1 - sigma)


def autocorr(x):
    x = np.asarray(x)
    if len(x) < 2 or np.std(x) == 0:
        return 0
    return np.corrcoef(x[:-1], x[1:])[0, 1]


def solve_model1_vfi(beta, r, sigma, y_low, y_high, p00, p11, a_min, a_max, n_a, tol):
    a_grid = np.linspace(a_min, a_max, n_a)
    y_grid = np.array([y_low, y_high])
    P = np.array([[p00, 1 - p00], [1 - p11, p11]])

    V = np.zeros((n_a, 2))
    policy_c = np.zeros((n_a, 2))
    policy_a_idx = np.zeros((n_a, 2), dtype=int)

    diff = 1

    while diff > tol:
        V_new = np.zeros_like(V)

        for i, a in enumerate(a_grid):
            for s in range(2):
                resources = (1 + r) * a + y_grid[s]
                c_choices = resources - a_grid
                u = utility(c_choices, sigma)
                u[c_choices <= 0] = -1e10

                EV = P[s] @ V.T
                value = u + beta * EV

                best = np.argmax(value)
                V_new[i, s] = value[best]
                policy_c[i, s] = c_choices[best]
                policy_a_idx[i, s] = best

        diff = np.max(np.abs(V_new - V))
        V = V_new

    return {
        "a_grid": a_grid,
        "y_grid": y_grid,
        "P": P,
        "V": V,
        "policy_c": policy_c,
        "policy_a_idx": policy_a_idx,
    }


def simulate_model1(sol, T, a0, s0, seed):
    np.random.seed(seed)

    a_grid = sol["a_grid"]
    y_grid = sol["y_grid"]
    P = sol["P"]

    a = np.zeros(T)
    y = np.zeros(T)
    c = np.zeros(T)
    s = np.zeros(T, dtype=int)

    a_idx = np.argmin(np.abs(a_grid - a0))
    state = s0

    for t in range(T):
        a[t] = a_grid[a_idx]
        y[t] = y_grid[state]
        c[t] = sol["policy_c"][a_idx, state]
        s[t] = state

        a_idx = sol["policy_a_idx"][a_idx, state]
        state = np.random.choice([0, 1], p=P[state])

    return {"a": a, "y": y, "c": c, "s": s}


def moments_model1(sim):
    c = sim["c"]
    y = sim["y"]

    return {
        "c": {
            "mean": np.mean(c),
            "var": np.var(c),
            "ac1": autocorr(c),
        },
        "corr_c_y": np.corrcoef(c, y)[0, 1],
    }


def forecast_model1(sol, a0, s0, shocks):
    a_grid = sol["a_grid"]
    y_grid = sol["y_grid"]

    T = len(shocks)

    a = np.zeros(T)
    y = np.zeros(T)
    c = np.zeros(T)

    a_idx = np.argmin(np.abs(a_grid - a0))
    state = s0

    for t in range(T):
        state = int(shocks[t])
        a[t] = a_grid[a_idx]
        y[t] = y_grid[state]
        c[t] = sol["policy_c"][a_idx, state]
        a_idx = sol["policy_a_idx"][a_idx, state]

    return {"Assets": a, "Income": y, "Consumption": c}


def solve_model2_vfi(beta, sigma, alpha, delta, z_low, z_high, p00, p11, k_min, k_max, n_k, tol):
    k_grid = np.linspace(k_min, k_max, n_k)
    z_grid = np.array([z_low, z_high])
    P = np.array([[p00, 1 - p00], [1 - p11, p11]])

    V = np.zeros((n_k, 2))
    policy_k_next_idx = np.zeros((n_k, 2), dtype=int)
    policy_c = np.zeros((n_k, 2))

    diff = 1

    while diff > tol:
        V_new = np.zeros_like(V)

        for i, k in enumerate(k_grid):
            for s in range(2):
                output = z_grid[s] * (k ** alpha)
                resources = output + (1 - delta) * k
                c_choices = resources - k_grid
                u = utility(c_choices, sigma)
                u[c_choices <= 0] = -1e10

                EV = P[s] @ V.T
                value = u + beta * EV

                best = np.argmax(value)
                V_new[i, s] = value[best]
                policy_k_next_idx[i, s] = best
                policy_c[i, s] = c_choices[best]

        diff = np.max(np.abs(V_new - V))
        V = V_new

    return {
        "k_grid": k_grid,
        "z_grid": z_grid,
        "P": P,
        "V": V,
        "policy_k_next_idx": policy_k_next_idx,
        "policy_c": policy_c,
    }


def simulate_model2(sol, T, k0, s0, seed):
    np.random.seed(seed)

    k_grid = sol["k_grid"]
    z_grid = sol["z_grid"]
    P = sol["P"]

    k = np.zeros(T)
    z = np.zeros(T)
    y = np.zeros(T)
    c = np.zeros(T)
    s = np.zeros(T, dtype=int)

    k_idx = np.argmin(np.abs(k_grid - k0))
    state = s0

    for t in range(T):
        k[t] = k_grid[k_idx]
        z[t] = z_grid[state]
        y[t] = z[t] * (k[t] ** 0.33)
        c[t] = sol["policy_c"][k_idx, state]
        s[t] = state

        k_idx = sol["policy_k_next_idx"][k_idx, state]
        state = np.random.choice([0, 1], p=P[state])

    return {"k": k, "z": z, "y": y, "c": c, "s": s}


def moments_model2(sim):
    y = sim["y"]
    c = sim["c"]
    k = sim["k"]

    return {
        "y": {
            "mean": np.mean(y),
            "var": np.var(y),
            "ac1": autocorr(y),
        },
        "k": {
            "mean": np.mean(k),
            "var": np.var(k),
            "ac1": autocorr(k),
        },
        "corr_c_y": np.corrcoef(c, y)[0, 1],
    }


def forecast_model2(sol, k0, shocks):
    k_grid = sol["k_grid"]
    z_grid = sol["z_grid"]

    T = len(shocks)

    k = np.zeros(T)
    z = np.zeros(T)
    y = np.zeros(T)
    c = np.zeros(T)

    k_idx = np.argmin(np.abs(k_grid - k0))

    for t in range(T):
        state = int(shocks[t])
        k[t] = k_grid[k_idx]
        z[t] = z_grid[state]
        y[t] = z[t] * (k[t] ** 0.33)
        c[t] = sol["policy_c"][k_idx, state]
        k_idx = sol["policy_k_next_idx"][k_idx, state]

    return {"Capital": k, "Productivity": z, "Output": y, "Consumption": c}


def solve_model3_vfi(beta, r, sigma, phi, eta, w_low, w_high, p00, p11, a_min, a_max, n_a, n_l, tol):
    a_grid = np.linspace(a_min, a_max, n_a)
    l_grid = np.linspace(0, 1, n_l)
    w_grid = np.array([w_low, w_high])
    P = np.array([[p00, 1 - p00], [1 - p11, p11]])

    V = np.zeros((n_a, 2))
    policy_a_idx = np.zeros((n_a, 2), dtype=int)
    policy_l_idx = np.zeros((n_a, 2), dtype=int)
    policy_c = np.zeros((n_a, 2))

    diff = 1

    while diff > tol:
        V_new = np.zeros_like(V)

        for i, a in enumerate(a_grid):
            for s in range(2):
                best_val = -1e12

                for li, labor in enumerate(l_grid):
                    resources = (1 + r) * a + w_grid[s] * labor
                    c_choices = resources - a_grid
                    u_c = utility(c_choices, sigma)
                    u_l = phi * ((labor ** (1 + eta)) / (1 + eta))
                    u = u_c - u_l
                    u[c_choices <= 0] = -1e10

                    EV = P[s] @ V.T
                    value = u + beta * EV

                    best = np.argmax(value)

                    if value[best] > best_val:
                        best_val = value[best]
                        V_new[i, s] = value[best]
                        policy_a_idx[i, s] = best
                        policy_l_idx[i, s] = li
                        policy_c[i, s] = c_choices[best]

        diff = np.max(np.abs(V_new - V))
        V = V_new

    return {
        "a_grid": a_grid,
        "l_grid": l_grid,
        "w_grid": w_grid,
        "P": P,
        "V": V,
        "policy_a_idx": policy_a_idx,
        "policy_l_idx": policy_l_idx,
        "policy_c": policy_c,
    }


def simulate_model3(sol, T, a0, s0, seed):
    np.random.seed(seed)

    a_grid = sol["a_grid"]
    l_grid = sol["l_grid"]
    w_grid = sol["w_grid"]
    P = sol["P"]

    a = np.zeros(T)
    w = np.zeros(T)
    l = np.zeros(T)
    c = np.zeros(T)
    labor_income = np.zeros(T)
    s = np.zeros(T, dtype=int)

    a_idx = np.argmin(np.abs(a_grid - a0))
    state = s0

    for t in range(T):
        labor = l_grid[sol["policy_l_idx"][a_idx, state]]

        a[t] = a_grid[a_idx]
        w[t] = w_grid[state]
        l[t] = labor
        c[t] = sol["policy_c"][a_idx, state]
        labor_income[t] = w[t] * labor
        s[t] = state

        a_idx = sol["policy_a_idx"][a_idx, state]
        state = np.random.choice([0, 1], p=P[state])

    return {"a": a, "w": w, "l": l, "c": c, "labor_income": labor_income, "s": s}


def moments_model3(sim):
    l = sim["l"]
    labor_income = sim["labor_income"]

    return {
        "l": {
            "mean": np.mean(l),
            "var": np.var(l),
            "ac1": autocorr(l),
        },
        "corr_l_income": np.corrcoef(l, labor_income)[0, 1],
    }


def forecast_model3(sol, a0, shocks):
    a_grid = sol["a_grid"]
    l_grid = sol["l_grid"]
    w_grid = sol["w_grid"]

    T = len(shocks)

    a = np.zeros(T)
    w = np.zeros(T)
    l = np.zeros(T)
    c = np.zeros(T)
    labor_income = np.zeros(T)

    a_idx = np.argmin(np.abs(a_grid - a0))

    for t in range(T):
        state = int(shocks[t])
        labor = l_grid[sol["policy_l_idx"][a_idx, state]]

        a[t] = a_grid[a_idx]
        w[t] = w_grid[state]
        l[t] = labor
        c[t] = sol["policy_c"][a_idx, state]
        labor_income[t] = w[t] * labor

        a_idx = sol["policy_a_idx"][a_idx, state]

    return {
        "Assets": a,
        "Wage": w,
        "Labor": l,
        "Consumption": c,
        "Labor Income": labor_income,
    }