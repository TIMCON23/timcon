import sys

with open("import_test_result.txt", "w") as f:
    try:
        import minisom

        f.write("MiniSom OK\n")
    except ImportError as e:
        f.write(f"MiniSom Error: {e}\n")

    try:
        import networkx

        f.write("NetworkX OK\n")
    except ImportError as e:
        f.write(f"NetworkX Error: {e}\n")

    try:
        import torch

        f.write("Torch OK\n")
    except ImportError as e:
        f.write(f"Torch Error: {e}\n")
