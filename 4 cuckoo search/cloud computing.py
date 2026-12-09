import numpy as np
import scipy.special as special

np.random.seed(42)

NUM_VMS = 30
NUM_HOSTS = 10

vm_cpu = np.random.randint(1, 8, size=NUM_VMS)
vm_mem = np.random.randint(2, 16, size=NUM_VMS)

host_cpu_cap = np.ones(NUM_HOSTS) * 32
host_mem_cap = np.ones(NUM_HOSTS) * 64

host_base_cost = 100.0

def fitness_function(nest):

    host_cpu_used = np.zeros(NUM_HOSTS)
    host_mem_used = np.zeros(NUM_HOSTS)

    for vm_idx, host_idx in enumerate(nest):
        host_cpu_used[host_idx] += vm_cpu[vm_idx]
        host_mem_used[host_idx] += vm_mem[vm_idx]

    penalty = 0
    active_hosts = 0
    resource_wastage = 0

    for h in range(NUM_HOSTS):
        if host_cpu_used[h] > host_cpu_cap[h]:
            penalty += (host_cpu_used[h] - host_cpu_cap[h]) * 1000
        if host_mem_used[h] > host_mem_cap[h]:
            penalty += (host_mem_used[h] - host_mem_cap[h]) * 1000

        if host_cpu_used[h] > 0 or host_mem_used[h] > 0:
            active_hosts += 1
            cpu_waste = host_cpu_cap[h] - host_cpu_used[h]
            mem_waste = host_mem_cap[h] - host_mem_used[h]
            resource_wastage += (cpu_waste + mem_waste)

    total_cost = (active_hosts * host_base_cost) + resource_wastage + penalty
    return total_cost

class CuckooSearch:
    def __init__(self, num_nests=25, pa=0.25, beta=1.5, max_iter=100):
        self.num_nests = num_nests
        self.pa = pa
        self.beta = beta
        self.max_iter = max_iter

        self.nests = np.random.randint(0, NUM_HOSTS, size=(self.num_nests, NUM_VMS))
        self.fitness = np.array([fitness_function(nest) for nest in self.nests])

        best_idx = np.argmin(self.fitness)
        self.best_nest = self.nests[best_idx].copy()
        self.best_fitness = self.fitness[best_idx]

    def levy_flight(self, step_size=1.0):

        num = special.gamma(1 + self.beta) * np.sin(np.pi * self.beta / 2)
        den = special.gamma((1 + self.beta) / 2) * self.beta * (2**((self.beta - 1) / 2))
        sigma = (num / den)**(1 / self.beta)

        u = np.random.normal(0, sigma, size=NUM_VMS)
        v = np.random.normal(0, 1, size=NUM_VMS)
        step = u / (np.abs(v)**(1 / self.beta))
        return step_size * step

    def optimize(self):
        history = []

        for generation in range(self.max_iter):
            i = np.random.randint(0, self.num_nests)
            step = self.levy_flight()

            new_nest = np.round(self.nests[i] + step).astype(int)
            new_nest = np.clip(new_nest, 0, NUM_HOSTS - 1)

            new_fit = fitness_function(new_nest)

            j = np.random.randint(0, self.num_nests)
            if new_fit < self.fitness[j]:
                self.nests[j] = new_nest
                self.fitness[j] = new_fit

            for k in range(self.num_nests):
                if np.random.rand() < self.pa:
                    self.nests[k] = np.random.randint(0, NUM_HOSTS, size=NUM_VMS)
                    self.fitness[k] = fitness_function(self.nests[k])

            best_gen_idx = np.argmin(self.fitness)
            if self.fitness[best_gen_idx] < self.best_fitness:
                self.best_fitness = self.fitness[best_gen_idx]
                self.best_nest = self.nests[best_gen_idx].copy()

            history.append(self.best_fitness)

        return self.best_nest, self.best_fitness, history

cs = CuckooSearch(num_nests=30, pa=0.25, max_iter=200)
best_alloc, best_cost, cost_history = cs.optimize()

print(f"Optimization complete!")
print(f"Best Allocation (VM -> Host mapping):\n{best_alloc}")
print(f"Best Achieved Fitness Cost: {best_cost:.2f}")

host_cpu_used = np.zeros(NUM_HOSTS)
host_mem_used = np.zeros(NUM_HOSTS)
for vm_idx, host_idx in enumerate(best_alloc):
    host_cpu_used[host_idx] += vm_cpu[vm_idx]
    host_mem_used[host_idx] += vm_mem[vm_idx]

print("\nHost Allocation Summary:")
for h in range(NUM_HOSTS):
    print(f"Host {h}: CPU {host_cpu_used[h]}/{host_cpu_cap[h]} cores | Memory {host_mem_used[h]}/{host_mem_cap[h]} GB")