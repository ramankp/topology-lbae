'''
from fenics import *
import matplotlib.pyplot as plt
import numpy as np
import os

# === SIMP Parameters (your original) ===
niternp = 20
niter = 80
pmax = 4
exponent_update_frequency = 4
tol_mass = 1e-4
thetamin = 0.001
thetamoy = 0.4

E = Constant(1)
nu = Constant(0.3)
lamda = E * nu / ((1 + nu) * (1 - 2 * nu))
mu = E / (2 * (1 + nu))
f = Constant((0, -1))

# Mesh (your original)
mesh = RectangleMesh(Point(-2, 0), Point(2, 1), 50, 30, "crossed")
num_cells = mesh.num_cells()  # Should be 3000

# Boundaries
def left(x, on_boundary):
    return near(x[0], -2) and on_boundary

def load(x, on_boundary):
    return near(x[0], 2) and near(x[1], 0.5, 0.05)

facets = MeshFunction("size_t", mesh, 1)
AutoSubDomain(load).mark(facets, 1)
ds = Measure("ds", subdomain_data=facets)

# Function spaces
V0 = FunctionSpace(mesh, "DG", 0)
V2 = VectorFunctionSpace(mesh, "CG", 2)
bc = DirichletBC(V2, Constant((0, 0)), left)

# Initialize fields
p = Constant(1)
lagrange = Constant(1)
thetaold = Function(V0, name="Density")
thetaold.interpolate(Constant(thetamoy))
theta = Function(V0)

volume = assemble(Constant(1.0) * dx(domain=mesh))
avg_density_0 = assemble(thetaold * dx) / volume

def coeff():
    return thetaold ** p

def eps(v):
    return sym(grad(v))

def sigma(v):
    return coeff() * (lamda * div(v) * Identity(2) + 2 * mu * eps(v))

def energy_density(u, v):
    return inner(sigma(u), eps(v))

u_ = TestFunction(V2)
du = TrialFunction(V2)
a = inner(sigma(u_), eps(du)) * dx
L = dot(f, u_) * ds(1)

def local_project(v, V):
    dv = TrialFunction(V)
    v_ = TestFunction(V)
    a_proj = inner(dv, v_) * dx
    b_proj = inner(v, v_) * dx
    solver = LocalSolver(a_proj, b_proj)
    solver.factorize()
    u = Function(V)
    solver.solve_local_rhs(u)
    return u

def update_theta():
    theta.assign(local_project((p * coeff() * energy_density(u, u) / lagrange) ** (1 / (p + 1)), V0))
    thetav = theta.vector().get_local()
    theta.vector().set_local(np.clip(thetav, thetamin, 1.0))
    theta.vector().apply("insert")
    return assemble(theta * dx) / volume

def update_lagrange_multiplier(avg_density):
    avg_density1 = avg_density
    if avg_density1 < avg_density_0:
        lagmin = float(lagrange)
        while avg_density < avg_density_0:
            lagrange.assign(Constant(lagrange / 2))
            avg_density = update_theta()
        lagmax = float(lagrange)
    elif avg_density1 > avg_density_0:
        lagmax = float(lagrange)
        while avg_density > avg_density_0:
            lagrange.assign(Constant(lagrange * 2))
            avg_density = update_theta()
        lagmin = float(lagrange)
    else:
        lagmin = lagmax = float(lagrange)

    inddico = 0
    while abs(1.0 - avg_density / avg_density_0) > tol_mass:
        lagrange.assign(Constant((lagmin + lagmax) / 2))
        avg_density = update_theta()
        inddico += 1
        if avg_density < avg_density_0:
            lagmin = float(lagrange)
        else:
            lagmax = float(lagrange)
    print("   Dichotomy iterations:", inddico)

def update_exponent(exponent_counter, i, compliance, old_compliance, compliance_history):
    exponent_counter += 1
    if i < niternp:
        p.assign(Constant(1))
    elif i >= niternp:
        if i == niternp:
            print("\nStarting penalized iterations\n")
        if (abs(compliance - old_compliance) < 0.01 * compliance_history[0]) and (exponent_counter > exponent_update_frequency):
            gray_level = assemble((theta - thetamin) * (1.0 - theta) * dx) * 4 / volume
            p.assign(Constant(min(float(p) * (1 + 0.3 ** (1.0 + gray_level / 2)), pmax)))
            exponent_counter = 0
            print("   Updated SIMP exponent p =", float(p))
    return exponent_counter

# === Run Optimization ===
u = Function(V2, name="Displacement")
old_compliance = 1e30
compliance_history = []
exponent_counter = 0

print("\nStarting Optimization...\n")
for i in range(niter):
    print(f"\n--- Iteration {i + 1} ---")
    solve(a == L, u, bc, solver_parameters={"linear_solver": "cg", "preconditioner": "hypre_amg"})

    compliance = assemble(action(L, u))
    compliance_history.append(compliance)
    print(f"Compliance: {compliance:.6f}")

    avg_density = update_theta()
    print(f"Average Density: {avg_density:.6f}")
    print(f"Lagrange Multiplier: {float(lagrange):.6f}")

    update_lagrange_multiplier(avg_density)
    exponent_counter = update_exponent(exponent_counter, i, compliance, old_compliance, compliance_history)
    print(f"SIMP Exponent (p): {float(p):.6f}")

    thetaold.assign(theta)
    old_compliance = compliance

# === Extract Final Density Using Your Reshape ===
final_raw = thetaold.vector().get_local()  # Should be 3000
print(f"Raw vector size: {len(final_raw)}")

# Apply your exact reshape logic
final_density_30x50 = final_raw.reshape((1500, 4)).mean(axis=1).reshape((30, 50))

# === Metadata ===
metadata = {
    "mesh_nx": 50,
    "mesh_ny": 30,
    "raw_vector_size": len(final_raw),
    "thetamoy": thetamoy,
    "final_avg_density": float(avg_density),
    "final_compliance": float(compliance),
    "final_p": float(p),
    "support": "left edge (x=-2)",
    "load": "right edge near y=0.5",
    "problem_type": "cantilever_compliance"
}

# === Save Only Final Design + Metadata ===
output_file = "simp_final_design_one.npz"
np.savez_compressed(
    output_file,
    density_30x50=final_density_30x50,
    metadata=metadata
)

# === Visualize Final Design ===
plt.figure(figsize=(8, 3))
plt.imshow(final_density_30x50, cmap="gray_r", origin="lower", extent=[-2, 2, 0, 1])
plt.colorbar(label="Density")
plt.title("Final Density (30×50)")
plt.xlabel("x")
plt.ylabel("y")
plt.tight_layout()
plt.show()

print(f"\n✅ Saved final design to '{output_file}'")
print("Shape:", final_density_30x50.shape)



from fenics import *
import matplotlib.pyplot as plt
import numpy as np
import os
from random import random

# === Output File for Final Density ===
final_output_file = "final_density.npz"

# Algorithmic parameters
niternp = 20
niter = 80
pmax = 4
exponent_update_frequency = 4
tol_mass = 1e-4
thetamin = 0.001

# Problem parameters
thetamoy = 0.4
E = Constant(1)
nu = Constant(0.3)
lamda = E * nu / ((1 + nu) * (1 - 2 * nu))
mu = E / (2 * (1 + nu))
f = Constant((0, -1))

# Mesh
mesh = RectangleMesh(Point(-2, 0), Point(2, 1), 50, 30, "crossed")

# Boundaries
def left(x, on_boundary):
    return near(x[0], -2) and on_boundary
def load(x, on_boundary):
    return near(x[0], 2) and near(x[1], 0.5, 0.05)
facets = MeshFunction("size_t", mesh, 1)
AutoSubDomain(load).mark(facets, 1)
ds = Measure("ds", subdomain_data=facets)

# Function spaces
V0 = FunctionSpace(mesh, "DG", 0)
V2 = VectorFunctionSpace(mesh, "CG", 2)
bc = DirichletBC(V2, Constant((0, 0)), left)

# Variables
p = Constant(1)
exponent_counter = 0
lagrange = Constant(1)

thetaold = Function(V0, name="Density")
random_density = np.clip(
    np.random.normal(loc=thetamoy, scale=0.05, size=thetaold.vector().size()),
    thetamin, 1.0
)
thetaold.vector()[:] = random_density

def coeff():
    return thetaold ** p
theta = Function(V0)

volume = assemble(Constant(1.)*dx(domain=mesh))
avg_density_0 = assemble(thetaold*dx)/volume
num_elements = mesh.num_cells()

def eps(v):
    return sym(grad(v))
def sigma(v):
    return coeff()*(lamda*div(v)*Identity(2)+2*mu*eps(v))
def energy_density(u, v):
    return inner(sigma(u), eps(v))

# Variational problem
u_ = TestFunction(V2)
du = TrialFunction(V2)
a = inner(sigma(u_), eps(du))*dx
L = dot(f, u_)*ds(1)

# Output file
ffile = XDMFFile("topology_optimization.xdmf")
ffile.parameters["flush_output"] = True
ffile.parameters["functions_share_mesh"] = True

def local_project(v, V):
    dv = TrialFunction(V)
    v_ = TestFunction(V)
    a_proj = inner(dv, v_)*dx
    b_proj = inner(v, v_)*dx
    solver = LocalSolver(a_proj, b_proj)
    solver.factorize()
    u = Function(V)
    solver.solve_local_rhs(u)
    return u

def update_theta():
    theta.assign(local_project((p*coeff()*energy_density(u, u)/lagrange)**(1/(p+1)), V0))
    thetav = theta.vector().get_local()
    theta.vector().set_local(np.maximum(np.minimum(1, thetav), thetamin))
    theta.vector().apply("insert")
    avg_density = assemble(theta*dx)/volume
    return avg_density

def update_lagrange_multiplier(avg_density):
    avg_density1 = avg_density
    if avg_density1 < avg_density_0:
        lagmin = float(lagrange)
        while avg_density < avg_density_0:
            lagrange.assign(Constant(lagrange/2))
            avg_density = update_theta()
        lagmax = float(lagrange)
    elif avg_density1 > avg_density_0:
        lagmax = float(lagrange)
        while avg_density > avg_density_0:
            lagrange.assign(Constant(lagrange*2))
            avg_density = update_theta()
        lagmin = float(lagrange)
    else:
        lagmin = float(lagrange)
        lagmax = float(lagrange)

    inddico = 0
    while abs(1. - avg_density/avg_density_0) > tol_mass:
        lagrange.assign(Constant((lagmax + lagmin)/2))
        avg_density = update_theta()
        inddico += 1
        if avg_density < avg_density_0:
            lagmin = float(lagrange)
        else:
            lagmax = float(lagrange)
    print("   Dichotomy iterations:", inddico)

def update_exponent(exponent_counter):
    exponent_counter += 1
    if i < niternp:
        p.assign(Constant(1))
    elif i >= niternp:
        if i == niternp:
            print("\n Starting penalized iterations\n")
        if abs(compliance-old_compliance) < 0.01*compliance_history[0] and exponent_counter > exponent_update_frequency:
            gray_level = assemble((theta-thetamin)*(1.-theta)*dx)*4/volume
            p.assign(Constant(min(float(p)*(1+0.3**(1.+gray_level/2)), pmax)))
            exponent_counter = 0
            print("   Updated SIMP exponent p =", float(p))
    return exponent_counter

# Optimization loop
u = Function(V2, name="Displacement")
old_compliance = 1e30
compliance_history = []

print("\nStarting Optimization Process...\n")

for i in range(niter):
    print(f"\n--- Iteration {i + 1} ---")
    solve(a == L, u, bc, solver_parameters={"linear_solver": "cg", "preconditioner": "hypre_amg"})
    ffile.write(thetaold, i)
    ffile.write(u, i)

    compliance = assemble(action(L, u))
    compliance_history.append(compliance)
    print(f"Compliance: {compliance:.6f}")

    avg_density = update_theta()
    print(f"Average Density: {avg_density:.6f}")
    print(f"Lagrange Multiplier: {float(lagrange):.6f}")

    update_lagrange_multiplier(avg_density)

    exponent_counter = update_exponent(exponent_counter)
    print(f"SIMP Exponent (p): {float(p):.6f}")

    # Update theta field
    thetaold.assign(theta)
    old_compliance = compliance
    plot(theta, cmap="bone_r")
    plt.title("Density Evolution")
    #plt.show()

# Final visualization
plot(thetaold, cmap="bone_r")
plt.title("Final Density Distribution")
plt.show()

# === Save final density to new file ===
final_density_array = thetaold.vector().get_local()
np.savez_compressed(final_output_file, final_density=final_density_array)
print(f"\nFinal density saved to '{final_output_file}'")



from fenics import *
import matplotlib.pyplot as plt
import numpy as np
import os
import random
from tqdm import tqdm

# === CONFIG ===
N_PROBLEMS = 100
OUTPUT_FILE = "diverse_simp_dataset.npz"
SAVE_EVERY = 20  # Save incrementally

# Fixed SIMP params
niternp = 20
niter = 80
pmax = 4
exponent_update_frequency = 4
tol_mass = 1e-4
thetamin = 0.001

E = Constant(1)
nu = Constant(0.3)
lamda = E * nu / ((1 + nu) * (1 - 2 * nu))
mu = E / (2 * (1 + nu))

# Fixed mesh
mesh = RectangleMesh(Point(-2, 0), Point(2, 1), 50, 30, "crossed")
V0 = FunctionSpace(mesh, "DG", 0)
V2 = VectorFunctionSpace(mesh, "CG", 2)
volume = assemble(Constant(1.0) * dx(domain=mesh))

def local_project(v, V):
    dv = TrialFunction(V)
    v_ = TestFunction(V)
    a_proj = inner(dv, v_) * dx
    b_proj = inner(v, v_) * dx
    solver = LocalSolver(a_proj, b_proj)
    solver.factorize()
    u = Function(V)
    solver.solve_local_rhs(u)
    return u

def run_one_problem(problem_id):
    # === 1. Random volume fraction ===
    thetamoy = random.uniform(0.12, 0.5)

    # === 2. Random boundary conditions ===
    edges = ["left", "right", "bottom", "top"]
    support_edge = random.choice(edges)
    load_edges = [e for e in edges if e != support_edge]
    load_edge = random.choice(load_edges)
    load_pos = random.uniform(0.2, 0.8)  # along edge

    # Define BCs
    def get_support_bc(edge):
        if edge == "left":   return lambda x, on: near(x[0], -2) and on
        if edge == "right":  return lambda x, on: near(x[0], 2) and on
        if edge == "bottom": return lambda x, on: near(x[1], 0) and on
        if edge == "top":    return lambda x, on: near(x[1], 1) and on

    def get_load_bc(edge, pos):
        if edge == "left":   return lambda x, on: near(x[0], -2) and near(x[1], pos, 0.05) and on
        if edge == "right":  return lambda x, on: near(x[0], 2) and near(x[1], pos, 0.05) and on
        if edge == "bottom": return lambda x, on: near(x[1], 0) and near(x[0], pos * 4 - 2, 0.2) and on
        if edge == "top":    return lambda x, on: near(x[1], 1) and near(x[0], pos * 4 - 2, 0.2) and on

    support_bc = get_support_bc(support_edge)
    load_bc = get_load_bc(load_edge, load_pos)

    # === 3. Set up problem ===
    facets = MeshFunction("size_t", mesh, 1)
    facets.set_all(0)
    AutoSubDomain(load_bc).mark(facets, 1)
    ds = Measure("ds", subdomain_data=facets)
    bc = DirichletBC(V2, Constant((0, 0)), support_bc)

    # Initialize
    thetaold = Function(V0)
    thetaold.interpolate(Constant(thetamoy))
    theta = Function(V0)
    p = Constant(1)
    lagrange = Constant(1)
    avg_density_0 = assemble(thetaold * dx) / volume
    u = Function(V2)
    f = Constant((0, -1))

    def coeff(): return thetaold ** p
    def eps(v): return sym(grad(v))
    def sigma(v): return coeff() * (lamda * div(v) * Identity(2) + 2 * mu * eps(v))
    def energy_density(u, v): return inner(sigma(u), eps(v))

    u_ = TestFunction(V2)
    du = TrialFunction(V2)
    a = inner(sigma(u_), eps(du)) * dx
    L = dot(f, u_) * ds(1)

    def update_theta():
        theta.assign(local_project((p * coeff() * energy_density(u, u) / lagrange) ** (1 / (p + 1)), V0))
        thetav = theta.vector().get_local()
        theta.vector().set_local(np.clip(thetav, thetamin, 1.0))
        theta.vector().apply("insert")
        return assemble(theta * dx) / volume

    def update_lagrange_multiplier(avg_density):
        avg_density1 = avg_density
        lagmin, lagmax = float(lagrange), float(lagrange)
        if avg_density1 < avg_density_0:
            while avg_density < avg_density_0:
                lagrange.assign(Constant(lagrange / 2))
                avg_density = update_theta()
            lagmax = float(lagrange)
        elif avg_density1 > avg_density_0:
            while avg_density > avg_density_0:
                lagrange.assign(Constant(lagrange * 2))
                avg_density = update_theta()
            lagmin = float(lagrange)
        inddico = 0
        while abs(1 - avg_density / avg_density_0) > tol_mass:
            lagrange.assign(Constant((lagmin + lagmax) / 2))
            avg_density = update_theta()
            inddico += 1
            if avg_density < avg_density_0:
                lagmin = float(lagrange)
            else:
                lagmax = float(lagrange)

    # === 4. Run SIMP ===
    old_compliance = 1e30
    compliance_history = []
    for i in range(niter):
        solve(a == L, u, bc, solver_parameters={"linear_solver": "cg", "preconditioner": "hypre_amg"})
        compliance = assemble(action(L, u))
        compliance_history.append(compliance)
        avg_density = update_theta()
        update_lagrange_multiplier(avg_density)
        thetaold.assign(theta)
        old_compliance = compliance

        # Update p (penalization)
        if i >= niternp:
            if (abs(compliance - old_compliance) < 0.01 * compliance_history[0] and 
                (i - niternp) % exponent_update_frequency == 0):
                gray_level = assemble((theta - thetamin) * (1.0 - theta) * dx) * 4 / volume
                p.assign(Constant(min(float(p) * (1 + 0.3 ** (1.0 + gray_level / 2)), pmax)))

    # === 5. Return final density + metadata ===
    final_density_raw = thetaold.vector().get_local()  # (3000,)
    metadata = {
        "problem_id": problem_id,
        "thetamoy": float(thetamoy),
        "support_edge": support_edge,
        "load_edge": load_edge,
        "load_position": float(load_pos),
        "final_compliance": float(compliance),
        "final_p": float(p),
    }
    # Apply your reshape: (1500, 4) → mean → (30, 50)

    return final_density_raw, metadata

# === MAIN LOOP ===
all_densities = []
all_metadata = []

for i in tqdm(range(N_PROBLEMS), desc="Generating diverse SIMP problems"):
    try:
        density, meta = run_one_problem(i)
        all_densities.append(density)
        all_metadata.append(meta)
    except Exception as e:
        print(f"\n❗ Problem {i} failed: {e}")
        continue

    # Save incrementally
    if (i + 1) % SAVE_EVERY == 0:
        np.savez_compressed(
            OUTPUT_FILE,
            densities=np.array(all_densities),
            metadata=np.array(all_metadata, dtype=object)
        )
        print(f"   Saved {len(all_densities)} designs so far.")

# Final save
np.savez_compressed(
    OUTPUT_FILE,
    densities=np.array(all_densities),
    metadata=np.array(all_metadata, dtype=object)
)
print(f"\n✅ Dataset saved to '{OUTPUT_FILE}' with {len(all_densities)} designs.")
'''

from fenics import *
import matplotlib.pyplot as plt
import numpy as np
import os
import random
from tqdm import tqdm

# === CONFIG ===
N_NEW_PROBLEMS = 100          # How many NEW designs to generate
OUTPUT_FILE = "diverse_simp_dataset.npz"
SAVE_EVERY = 20               # Save incrementally during generation

# Fixed SIMP params (same as before)
niternp = 20
niter = 80
pmax = 4
exponent_update_frequency = 4
tol_mass = 1e-4
thetamin = 0.001

E = Constant(1)
nu = Constant(0.3)
lamda = E * nu / ((1 + nu) * (1 - 2 * nu))
mu = E / (2 * (1 + nu))

# Fixed mesh
mesh = RectangleMesh(Point(-2, 0), Point(2, 1), 50, 30, "crossed")
V0 = FunctionSpace(mesh, "DG", 0)
V2 = VectorFunctionSpace(mesh, "CG", 2)
volume = assemble(Constant(1.0) * dx(domain=mesh))

def local_project(v, V):
    dv = TrialFunction(V)
    v_ = TestFunction(V)
    a_proj = inner(dv, v_) * dx
    b_proj = inner(v, v_) * dx
    solver = LocalSolver(a_proj, b_proj)
    solver.factorize()
    u = Function(V)
    solver.solve_local_rhs(u)
    return u

def run_one_problem(problem_id):
    # === 1. Random volume fraction ===
    thetamoy = random.uniform(0.12, 0.5)

    # === 2. Random boundary conditions ===
    edges = ["left", "right", "bottom", "top"]
    support_edge = random.choice(edges)
    load_edges = [e for e in edges if e != support_edge]
    load_edge = random.choice(load_edges)
    load_pos = random.uniform(0.2, 0.8)

    def get_support_bc(edge):
        if edge == "left":   return lambda x, on: near(x[0], -2) and on
        if edge == "right":  return lambda x, on: near(x[0], 2) and on
        if edge == "bottom": return lambda x, on: near(x[1], 0) and on
        if edge == "top":    return lambda x, on: near(x[1], 1) and on

    def get_load_bc(edge, pos):
        if edge == "left":   return lambda x, on: near(x[0], -2) and near(x[1], pos, 0.05) and on
        if edge == "right":  return lambda x, on: near(x[0], 2) and near(x[1], pos, 0.05) and on
        if edge == "bottom": return lambda x, on: near(x[1], 0) and near(x[0], pos * 4 - 2, 0.2) and on
        if edge == "top":    return lambda x, on: near(x[1], 1) and near(x[0], pos * 4 - 2, 0.2) and on

    support_bc = get_support_bc(support_edge)
    load_bc = get_load_bc(load_edge, load_pos)

    # === 3. Set up problem ===
    facets = MeshFunction("size_t", mesh, 1)
    facets.set_all(0)
    AutoSubDomain(load_bc).mark(facets, 1)
    ds = Measure("ds", subdomain_data=facets)
    bc = DirichletBC(V2, Constant((0, 0)), support_bc)

    thetaold = Function(V0)
    thetaold.interpolate(Constant(thetamoy))
    theta = Function(V0)
    p = Constant(1)
    lagrange = Constant(1)
    avg_density_0 = assemble(thetaold * dx) / volume
    u = Function(V2)
    f = Constant((0, -1))

    def coeff(): return thetaold ** p
    def eps(v): return sym(grad(v))
    def sigma(v): return coeff() * (lamda * div(v) * Identity(2) + 2 * mu * eps(v))
    def energy_density(u, v): return inner(sigma(u), eps(v))

    u_ = TestFunction(V2)
    du = TrialFunction(V2)
    a = inner(sigma(u_), eps(du)) * dx
    L = dot(f, u_) * ds(1)

    def update_theta():
        theta.assign(local_project((p * coeff() * energy_density(u, u) / lagrange) ** (1 / (p + 1)), V0))
        thetav = theta.vector().get_local()
        theta.vector().set_local(np.clip(thetav, thetamin, 1.0))
        theta.vector().apply("insert")
        return assemble(theta * dx) / volume

    def update_lagrange_multiplier(avg_density):
        avg_density1 = avg_density
        lagmin, lagmax = float(lagrange), float(lagrange)
        if avg_density1 < avg_density_0:
            while avg_density < avg_density_0:
                lagrange.assign(Constant(lagrange / 2))
                avg_density = update_theta()
            lagmax = float(lagrange)
        elif avg_density1 > avg_density_0:
            while avg_density > avg_density_0:
                lagrange.assign(Constant(lagrange * 2))
                avg_density = update_theta()
            lagmin = float(lagrange)
        inddico = 0
        while abs(1 - avg_density / avg_density_0) > tol_mass:
            lagrange.assign(Constant((lagmin + lagmax) / 2))
            avg_density = update_theta()
            inddico += 1
            if avg_density < avg_density_0:
                lagmin = float(lagrange)
            else:
                lagmax = float(lagrange)

    # === 4. Run SIMP ===
    old_compliance = 1e30
    compliance_history = []
    for i in range(niter):
        solve(a == L, u, bc, solver_parameters={"linear_solver": "cg", "preconditioner": "hypre_amg"})
        compliance = assemble(action(L, u))
        compliance_history.append(compliance)
        avg_density = update_theta()
        update_lagrange_multiplier(avg_density)
        thetaold.assign(theta)
        old_compliance = compliance

        if i >= niternp:
            if (abs(compliance - old_compliance) < 0.01 * compliance_history[0] and 
                (i - niternp) % exponent_update_frequency == 0):
                gray_level = assemble((theta - thetamin) * (1.0 - theta) * dx) * 4 / volume
                p.assign(Constant(min(float(p) * (1 + 0.3 ** (1.0 + gray_level / 2)), pmax)))

    final_density_raw = thetaold.vector().get_local()  # (3000,)
    metadata = {
        "problem_id": problem_id,
        "thetamoy": float(thetamoy),
        "support_edge": support_edge,
        "load_edge": load_edge,
        "load_position": float(load_pos),
        "final_compliance": float(compliance),
        "final_p": float(p),
    }
    return final_density_raw, metadata

# === MAIN: Append new problems to existing dataset ===
def main():
    # Load existing data if file exists
    if os.path.exists(OUTPUT_FILE):
        print(f"📁 Loading existing dataset from '{OUTPUT_FILE}'...")
        existing = np.load(OUTPUT_FILE, allow_pickle=True)
        all_densities = list(existing["densities"])
        all_metadata = list(existing["metadata"])
        start_id = len(all_densities)
        print(f"   Found {start_id} existing designs. New IDs will start from {start_id}.")
    else:
        print("🆕 No existing dataset found. Starting fresh.")
        all_densities = []
        all_metadata = []
        start_id = 0

    # Generate new problems
    print(f"⚙️ Generating {N_NEW_PROBLEMS} new SIMP designs (IDs {start_id} to {start_id + N_NEW_PROBLEMS - 1})...")
    for i in tqdm(range(N_NEW_PROBLEMS), desc="Generating new designs"):
        problem_id = start_id + i
        try:
            density, meta = run_one_problem(problem_id)
            all_densities.append(density)
            all_metadata.append(meta)
        except Exception as e:
            print(f"\n❗ Problem {problem_id} failed: {e}")
            continue

        # Save incrementally
        if (i + 1) % SAVE_EVERY == 0:
            np.savez_compressed(
                OUTPUT_FILE,
                densities=np.array(all_densities),
                metadata=np.array(all_metadata, dtype=object)
            )
            print(f"   Saved {len(all_densities)} total designs so far.")

    # Final save
    np.savez_compressed(
        OUTPUT_FILE,
        densities=np.array(all_densities),
        metadata=np.array(all_metadata, dtype=object)
    )
    print(f"\n✅ Dataset updated! Total designs: {len(all_densities)} in '{OUTPUT_FILE}'.")

if __name__ == "__main__":
    main()