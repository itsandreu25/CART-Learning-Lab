"""Experimento 1: profundidad. Ejecutar como módulo desde la raíz."""
from experimentos.experimentos_cart import ejecutar, guardar_experimento

if __name__ == "__main__":
    guardar_experimento(1, ejecutar(1))
