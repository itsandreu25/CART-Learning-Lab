"""Experimento 4: min samples leaf. Ejecutar como módulo desde la raíz."""
from experimentos.experimentos_cart import ejecutar, guardar_experimento

if __name__ == "__main__":
    guardar_experimento(4, ejecutar(4))
