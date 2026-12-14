"""Experimento 3: ruido etiquetas. Ejecutar como módulo desde la raíz."""
from experimentos.experimentos_cart import ejecutar, guardar_experimento

if __name__ == "__main__":
    guardar_experimento(3, ejecutar(3))
