import breed_b as breed

breed.bounds[:5] = [
    (0.002, 0.014),
    (0.21, 0.48),
    (0.19, 0.38),
    (0.071, 0.135),
    (0.009, 0.055),
]
breed.bounds[10] = (0.08, 0.34)
breed.bounds[12:14] = [(0.4, 1.6), (-2, 2)]
breed.bounds[16] = (0.003, 0.059)
breed.bounds[26] = (-0.075, 0.015)
breed.bounds[28] = (0.05, 0.75)
if __name__ == "__main__":
    breed.farm(18, 32, "b")
