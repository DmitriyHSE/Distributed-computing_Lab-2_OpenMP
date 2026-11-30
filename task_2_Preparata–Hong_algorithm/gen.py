import random, math, sys

def uniform(N, path):
    with open(path, "w") as f:
        f.write(f"{N}\n")
        for _ in range(N):
            f.write(f"{random.random()*100:.6f} {random.random()*100:.6f}\n")

def circle(N, path):
    with open(path, "w") as f:
        f.write(f"{N}\n")
        for _ in range(N):
            th = random.random() * 2 * math.pi
            r = 50 + random.gauss(0, 0.3)
            f.write(f"{50 + r*math.cos(th):.6f} {50 + r*math.sin(th):.6f}\n")

if __name__ == "__main__":
    N = int(sys.argv[1])
    path = sys.argv[2]
    mode = sys.argv[3] if len(sys.argv) > 3 else "uniform"
    if mode == "circle":
        circle(N, path)
    else:
        uniform(N, path)