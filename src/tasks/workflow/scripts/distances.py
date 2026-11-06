import numpy as np 

"""
Utils file that contains distance computation classes and functions.
"""

def normalize_vector_1D(vec):
    vec = np.asarray(vec)
    centered = vec - np.mean(vec)
    norm = np.linalg.norm(centered)
    if norm == 0:
        return centered 
    return centered / norm

def normalize_vector_2D(vec):
    return np.array([normalize_vector_1D(vec[i]) for i in range(vec.shape[0])])

def normalize_vector_flattened(vec):
    vec = np.asarray(vec)
    return normalize_vector_1D(vec.flatten())
def correlation_nn_1d(a, b):
    a = np.ravel(a)
    b = np.ravel(b)
    corr_matrix = np.corrcoef(a, b)
    if (np.isnan(corr_matrix).any() or np.isinf(corr_matrix).any()) or (np.isinf(corr_matrix).any() or np.isnan(corr_matrix).any()):
        return 0
    r = abs(corr_matrix[0, 1])
    if r < 0 or r > 1:
        r = 1
    distance = 1 - r
    return distance

def correlation_distance_nn_avg(p1, p2):
    p1, p2 = normalize_vector_2D(p1), normalize_vector_2D(p2)
    return np.mean([correlation_nn_1d(p1[i], p2[i]) for i in range(N_TIME_STEPS)])

def correlation_distance_nn_flattened(p1, p2):
    return correlation_nn_1d(p1, p2)

# PHYSIBENCH_DISTANCE=perprot: distanza calcolata PROTOCOLLO PER PROTOCOLLO
# (riga i di A contro riga i di B, 1-|r| ciascuna) e mediata sulle 48 righe,
# invece che su un'unica correlazione del vettore concatenato. Motivo,
# misurato su 120 candidati identici: la concatenazione e' dominata dai
# valori grandi (frame iniziale, protocolli con molte cellule) e sui vivi
# collassa a distanza ~0.02; per protocollo ogni riga pesa 1/48 e i vivi
# con dinamica diversa tornano distinguibili (accettati 3 -> 8 con 37
# frame, 3 -> 33 con 6 frame). Righe costanti: entrambe piatte -> 0 (stesso
# comportamento, es. due morti), una sola piatta -> 1 (uno morto e uno no).
# Default (variabile assente): concatenazione, come dichiarato nel paper.
import os as _os

def _corr_1d_safe(a, b):
    a, b = np.ravel(a).astype(float), np.ravel(b).astype(float)
    sa, sb = a.std(), b.std()
    if sa == 0 and sb == 0:
        return 0.0
    if sa == 0 or sb == 0:
        return 1.0
    return 1.0 - abs(np.corrcoef(a, b)[0, 1])

def correlation_distance_per_protocol(p1, p2):
    p1, p2 = np.asarray(p1, dtype=float), np.asarray(p2, dtype=float)
    return float(np.mean([_corr_1d_safe(p1[i], p2[i]) for i in range(p1.shape[0])]))

class CorrelationDistances:
    def __init__(self):
        self.elements = []
        self.per_protocol = _os.environ.get("PHYSIBENCH_DISTANCE", "").lower() == "perprot"

    def add_element(self, element):
        if self.per_protocol:
            self.elements.append(np.asarray(element, dtype=float))
        else:
            self.elements.append(normalize_vector_flattened(element))

    def test_element(self, element):
        distance = 10
        if self.per_protocol:
            element = np.asarray(element, dtype=float)
            for e in self.elements:
                distance = min(distance, correlation_distance_per_protocol(e, element))
            return distance
        element = normalize_vector_flattened(element)
        for e in self.elements:
            d = correlation_distance_nn_flattened(e, element)
            distance = min(distance, d)
        return distance

class CorrelationDistancesAll:
    def __init__(self, elements):
        self.elements = elements
        for i in range(len(self.elements)):
            self.elements[i] = normalize_vector_flattened(self.elements[i])

    def get_max_distances(self):
        distances = []
        for i in range(len(self.elements)):
            max_distance = 0
            for j in range(0, len(self.elements)):
                if i == j:
                    continue
                d = correlation_distance_nn_flattened(self.elements[i], self.elements[j])
                if (d==1):
                    return i, j
                max_distance = max(max_distance, d)
            distances.append(max_distance)
        return distances

    
class EuclideanDistance:
    @staticmethod
    def linear_distance_single_step(p1, p2):
        # p1, p2 are 1D numpy arrays
        return np.linalg.norm(p1 - p2)
    # Compute avg over all time steps
    @staticmethod
    def linear_distance_avg(p1, p2):
        # p1, p2 are 2D numpy arrays
        return np.mean([EuclideanDistance.linear_distance_single_step(p1[i], p2[i]) for i in range(p1.shape[0])])
    # Consider different time steps as different states - distance on unique 1D vector
    @staticmethod
    def linear_distance_flattened(p1, p2):
        # p1, p2 are 2D numpy arrays
        return EuclideanDistance.linear_distance_single_step(p1.flatten(), p2.flatten()) / p1.shape[0]
    @staticmethod
    def test_element(pool, element):
        return [EuclideanDistance.linear_distance_avg(pool[i], element) for i in range(len(pool))]